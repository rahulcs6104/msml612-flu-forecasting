"""Download, clean and window the ILINet age-group data.

Run `python -m src.data` from the repo root to rebuild the processed table
from the committed raw snapshot (add --download to fetch the data again).
Everything else should only call `load_processed()` so all of us work on the
same snapshot.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ilinet_regions.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "ili_age_region.csv"

API_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
REGIONS = ["nat"] + [f"hhs{i}" for i in range(1, 11)]

# Delphi field -> our name. num_age_2 (25-64) is an old band that is empty since 2009.
AGE_FIELDS = {
    "num_age_0": "age0_4",
    "num_age_1": "age5_24",
    "num_age_3": "age25_49",
    "num_age_4": "age50_64",
    "num_age_5": "age65plus",
}
AGE_GROUPS = list(AGE_FIELDS.values())

# First week where all five age bands are reported.
FIRST_EPIWEEK = 200940

# Flu seasons run from MMWR week 40 to week 39 of the next year.
SPLITS = {
    "train": (200940, 201839),
    "val": (201840, 201939),
    "covid": (201940, 202239),
    "test": (202240, 202639),
}

SERIES = [f"{r}_{a}" for r in REGIONS for a in AGE_GROUPS]

# All-ages ILI per region, named "<region>_total". The model gives these the
# extra "all ages" embedding because "total" is not one of the five age groups.
TOTAL_SERIES = [f"{r}_total" for r in REGIONS]

# Series sets for the question 2 and no-age experiments.
YOUNG = ["age0_4", "age5_24"]
VARIANTS = {
    "all": SERIES,  # 55 series, the full model
    "no_young": [s for s in SERIES if s.split("_", 1)[1] not in YOUNG],  # 33
    "age65plus": [s for s in SERIES if s.endswith("_age65plus")],  # 11
    "totals": TOTAL_SERIES,  # 11, no age groups
}


def download_raw(last_epiweek=202652):
    """Download ILINet rows for all regions and save the raw CSV."""
    params = {
        "regions": ",".join(REGIONS),
        "epiweeks": f"{FIRST_EPIWEEK}-{last_epiweek}",
    }
    resp = requests.get(API_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload["result"] != 1:
        raise RuntimeError(f"Delphi API error: {payload['message']}")

    raw = pd.DataFrame(payload["epidata"])
    raw = raw.sort_values(["region", "epiweek"]).reset_index(drop=True)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_PATH, index=False)
    return raw


def build_processed(raw=None):
    """Turn the raw rows into a wide table of age-specific ILI rates (%).

    rate = 100 * ILI visits in the age group / all patient visits in the region.
    Using a rate instead of raw counts corrects for the number of reporting
    providers changing over the years. The five rates add up to unweighted ILI %.
    """
    if raw is None:
        raw = pd.read_csv(RAW_PATH)
    raw = raw[raw["epiweek"] >= FIRST_EPIWEEK]

    missing = raw[list(AGE_FIELDS)].isna().sum().sum()
    if missing:
        raise ValueError(f"{missing} missing age-group values after {FIRST_EPIWEEK}")

    long = []
    for field, age in AGE_FIELDS.items():
        part = raw[["epiweek", "region"]].copy()
        part["rate"] = 100 * raw[field] / raw["num_patients"]
        part["series"] = raw["region"] + "_" + age
        long.append(part)
    long = pd.concat(long)

    wide = long.pivot(index="epiweek", columns="series", values="rate")
    wide = wide[SERIES].sort_index()

    if wide.isna().any().any():
        raise ValueError("Some region-weeks are missing after reshaping")
    check_consecutive(wide.index)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(PROCESSED_PATH)
    return wide


def check_consecutive(epiweeks):
    """Raise if any week is skipped (years have 52 or 53 MMWR weeks)."""
    weeks = list(epiweeks)
    for prev, cur in zip(weeks, weeks[1:]):
        same_year = cur == prev + 1
        new_year = cur // 100 == prev // 100 + 1 and cur % 100 == 1 and prev % 100 in (52, 53)
        if not (same_year or new_year):
            raise ValueError(f"Gap in epiweeks between {prev} and {cur}")


def epiweek_to_date(epiweek):
    """Sunday that starts an MMWR week. Week 1 is the first Sun-Sat week with 4+ days in the year."""
    year, week = divmod(int(epiweek), 100)
    jan4 = pd.Timestamp(year=year, month=1, day=4)
    week1_start = jan4 - pd.Timedelta(days=(jan4.weekday() + 1) % 7)
    return week1_start + pd.Timedelta(weeks=week - 1)


def load_processed():
    """Wide DataFrame: index = epiweek, 55 columns of ILI rates (%)."""
    return pd.read_csv(PROCESSED_PATH, index_col="epiweek")


def load_totals(df=None):
    """Wide DataFrame of the 11 region all-ages ILI rates (%), columns "<region>_total".

    The five age-group rates share the same denominator (all patient visits),
    so they add up to the region's unweighted ILI % (matches Delphi's `ili`
    field to rounding).
    """
    if df is None:
        df = load_processed()
    totals = {f"{r}_total": df[[f"{r}_{a}" for a in AGE_GROUPS]].sum(axis=1) for r in REGIONS}
    return pd.DataFrame(totals, index=df.index)[TOTAL_SERIES]


def select_series(df, variant):
    """Columns for one experiment variant: all, no_young, age65plus or totals.

    `df` is the 55-series table from `load_processed()`. For "totals" the
    region totals are built from it.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, pick one of {list(VARIANTS)}")
    if variant == "totals":
        return load_totals(df)
    return df[VARIANTS[variant]]


def split_series(name):
    """'hhs3_age65plus' -> ('hhs3', 'age65plus')."""
    region, age = name.split("_", 1)
    return region, age


def make_windows(df, split, L=52, H=4, include_covid=False):
    """Build sliding windows whose target weeks all fall inside `split`.

    Returns X (n, L, S), Y (n, H, S) and origins (n,), where origins is the
    epiweek of the last input week. For val/test/covid the input weeks can
    reach back into earlier data, which is fine because it is already observed.
    Training windows keep their input inside the training weeks too.

    include_covid=True (only for split="train") adds windows from the COVID
    seasons to training, for the COVID ablation. Their input weeks must also lie
    inside the COVID period, so no validation-season data (2018-19) gets into
    training. With L=52 that means the added targets start at 2020-40.
    """
    if include_covid and split != "train":
        raise ValueError("include_covid only applies to the train split")

    X, Y, origins = _windows(df, *SPLITS[split], L, H, inputs_inside=(split == "train"))
    if include_covid:
        Xc, Yc, oc = _windows(df, *SPLITS["covid"], L, H, inputs_inside=True)
        X, Y, origins = np.concatenate([X, Xc]), np.concatenate([Y, Yc]), np.concatenate([origins, oc])
    return X, Y, origins


def _windows(df, start, end, L, H, inputs_inside):
    values = df.to_numpy(dtype=np.float32)
    weeks = df.index.to_numpy()

    X, Y, origins = [], [], []
    for t in range(L - 1, len(df) - H):
        first_target, last_target = weeks[t + 1], weeks[t + H]
        if first_target < start or last_target > end:
            continue
        if inputs_inside and weeks[t - L + 1] < start:
            continue
        X.append(values[t - L + 1 : t + 1])
        Y.append(values[t + 1 : t + H + 1])
        origins.append(weeks[t])

    if not X:
        S = df.shape[1]
        return np.zeros((0, L, S), np.float32), np.zeros((0, H, S), np.float32), np.zeros(0, int)
    return np.stack(X), np.stack(Y), np.array(origins)


class Scaler:
    """log1p then z-score per series. Fit on training weeks only."""

    def fit(self, df):
        logged = np.log1p(df.to_numpy(dtype=np.float64))
        self.mean = logged.mean(axis=0)
        self.std = logged.std(axis=0)
        return self

    def transform(self, x):
        return (np.log1p(x) - self.mean) / self.std

    def inverse_transform(self, z):
        return np.expm1(z * self.std + self.mean)


def train_frame(df):
    start, end = SPLITS["train"]
    return df.loc[start:end]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Rebuild the processed table from the committed raw snapshot.")
    p.add_argument("--download", action="store_true",
                   help="download the raw data again first (overwrites the snapshot; recent weeks get "
                        "revised, so results will differ slightly from the report)")
    if p.parse_args().download:
        raw = download_raw()
        print(f"Downloaded {len(raw)} rows to {RAW_PATH.relative_to(ROOT)}")
    else:
        raw = pd.read_csv(RAW_PATH)
        print(f"Using the committed snapshot {RAW_PATH.relative_to(ROOT)} ({len(raw)} rows)")
    wide = build_processed(raw)
    print(
        f"Processed table: {wide.shape[0]} weeks x {wide.shape[1]} series, "
        f"{wide.index.min()} to {wide.index.max()}"
    )
    for name, (start, end) in SPLITS.items():
        X, Y, _ = make_windows(wide, name)
        print(f"  {name:5s} {start}-{end}: {len(X)} windows")
