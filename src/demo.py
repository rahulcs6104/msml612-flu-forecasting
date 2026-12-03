"""Live demo: the trained quantile model forecasting the test seasons.

Run from the repo root:
    python -m src.demo                       # interactive window (the demo)
    python -m src.demo --cli                 # terminal version
    python -m src.demo --snapshot out.png --example 1   # save the window as a picture
    python -m src.demo --cpu                 # force the CPU even if a GPU is present

Start-up prints what it is doing: the device, the checkpoint (size, SHA-256,
parameters per layer, a strict load of every weight, its training settings and
history), the data, and a forecast pass over all 206 test weeks with a
progress bar, followed by a check of every value against the saved test
predictions of the same checkpoint. No training happens here.

The window has buttons for region and age group, a slider for the forecast
week and buttons for three pre-picked examples. Every change re-runs the model
on that week (its time is shown) and the GPU status is refreshed from
nvidia-smi every 2 seconds. ARIMA is not refit (that takes minutes): its line
is the saved baseline run in results/predictions/arima.csv, labelled as such
on screen. Only test-season weeks (2022-23 to 2025-26) can be
chosen, so every forecast is out of sample. Keys: left / right arrow move one
week, 1 / 2 / 3 jump to the examples, f toggles full screen.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import time

import numpy as np

T0 = time.perf_counter()
ROOT_HINT = "run from the repo root: python -m src.demo"

EXAMPLES = {
    "1": ("nat", "age65plus", 202505, "National 65+, 2024-25 peak"),
    "2": ("nat", "age5_24", 202247, "National 5-24, Nov 2022"),
    "3": ("nat", "age65plus", 202553, "Where it struggles: Dec 2025"),
}
AGE_NAMES = {"0-4": "age0_4", "5-24": "age5_24", "25-49": "age25_49", "50-64": "age50_64", "65+": "age65plus"}
AGE_LABEL = {v: k for k, v in AGE_NAMES.items()}
REGION_LABEL = {"nat": "National", **{f"hhs{i}": f"HHS region {i}" for i in range(1, 11)}}

HISTORY_WEEKS = 16
BLUE, ORANGE, INK, MUTED, GRID, PAPER = "#2a78d6", "#eb6834", "#1b2430", "#52514e", "#e4e3df", "#fbfbf8"
GREEN_TEXT, RED_TEXT = "#1d7a3a", "#b4372f"


# ---- console reporting ----------------------------------------------------------
def say(text=""):
    print(text, flush=True)


def step(n, total, text):
    say(f"\n[{n}/{total}] {text}   (t = {time.perf_counter() - T0:.1f} s)")


def progress(done, total, start, label):
    """One-line progress bar with rate and ETA, redrawn in place."""
    elapsed = time.perf_counter() - start
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else 0.0
    width = 32
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    end = "\n" if done == total else ""
    print(f"\r      {label} [{bar}] {done}/{total}  {elapsed:5.2f} s elapsed  "
          f"ETA {eta:5.2f} s  {rate:7.1f} windows/s", end=end, flush=True)


def gpu_status():
    """Live GPU numbers from nvidia-smi, or None if it isn't available."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        util, used, total, temp = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"util": int(util), "used": int(used), "total": int(total), "temp": int(temp)}
    except Exception:
        return None


# ---- model and forecasts -------------------------------------------------------
class Forecasts:
    """Loads the checkpoint, forecasts every test week and checks the result."""

    def __init__(self, force_cpu=False):
        total = 6
        step(1, total, "Device")
        import torch
        self.torch = torch
        if torch.cuda.is_available() and not force_cpu:
            self.device = torch.device("cuda:0")
            prop = torch.cuda.get_device_properties(0)
            self.device_name = prop.name
            g = gpu_status()
            drv = ""
            if shutil.which("nvidia-smi"):
                try:
                    drv = subprocess.run([shutil.which("nvidia-smi"), "--query-gpu=driver_version",
                                          "--format=csv,noheader"], capture_output=True, text=True,
                                         timeout=3).stdout.strip()
                except Exception:
                    pass
            say(f"      GPU: {prop.name}, {prop.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}"
                + (f", driver {drv}" if drv else ""))
            if g:
                say(f"      nvidia-smi now: {g['util']}% utilisation, {g['used']} / {g['total']} MiB, {g['temp']} C")
        else:
            self.device = torch.device("cpu")
            self.device_name = "CPU"
            say("      No GPU in use: running on the CPU (fine, forecasts take milliseconds).")
        say(f"      PyTorch {torch.__version__}")

        step(2, total, "Checkpoint file (the trained weights)")
        from src.data import ROOT
        from src.train import build_model, load_split, to_rates
        self.to_rates = to_rates
        self.root = ROOT
        path = ROOT / "checkpoints" / "transformer_quantile_s0.pt"
        if not path.exists():
            sys.exit(f"Missing {path}. Copy the checkpoint into checkpoints/ ({ROOT_HINT}).")
        raw = path.read_bytes()
        say(f"      File: checkpoints/{path.name}, {len(raw) / 2**20:.2f} MB, "
            f"SHA-256 {hashlib.sha256(raw).hexdigest()[:16]}...")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        import argparse as _ap
        from src.train import CHECKPOINT_DEFAULTS
        self.args = _ap.Namespace(**{**CHECKPOINT_DEFAULTS, **ckpt["args"]})
        a = self.args
        say(f"      Architecture: d_model {a.d_model}, {a.n_blocks} blocks x (temporal + cross-series attention), "
            f"{a.n_heads} heads, feed-forward {a.d_ff}, input {a.L} weeks in {a.L // a.patch_len} patches, "
            f"{a.head} head, quantiles 0.1 / 0.5 / 0.9")
        say(f"      Trained with: AdamW lr {a.lr:g}, weight decay {a.weight_decay}, dropout {a.dropout}, "
            f"batch {a.batch_size}, {a.warmup} warm-up + cosine over {a.epochs} epochs, seed {a.seed}")

        step(3, total, "Data")
        t = time.perf_counter()
        (X, _, woy), self.origins, self.df, self.scaler = load_split(self.args, "test")
        self.series = list(self.df.columns)
        self.weeks = self.df.index.to_numpy()
        say(f"      {len(self.series)} series (11 regions x 5 age groups), {len(self.df)} weeks of ILINet data; "
            f"test seasons 2022-23 to 2025-26: {len(self.origins)} forecast weeks   ({time.perf_counter() - t:.2f} s)")

        step(4, total, "Building the model and loading every weight")
        self.model = build_model(self.args, self.series)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)  # raises if any tensor is missing or extra
        self.model.to(self.device).eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        self.n_params = n_params
        label = {"patch_proj": "patch projection (4 weeks -> 128)", "region_emb": "region embedding (11)",
                 "age_emb": "age-group embedding (5 + all ages)", "pos_emb": "patch position embedding (13)",
                 "season_proj": "week-of-year embedding", "norm": "final layer norm",
                 "head_w": "shared output head (3 quantiles x 4 weeks)", "head_b": "shared output head (3 quantiles x 4 weeks)"}
        order = ["patch_proj", "region_emb", "age_emb", "pos_emb", "season_proj", "blocks", "norm", "head_w", "head_b"]
        groups = {}
        for top in order:
            for name, p in self.model.named_parameters():
                if name.split(".")[0] != top:
                    continue
                if top == "blocks":
                    key = f"block {int(name.split('.')[1]) + 1}: {name.split('.')[2]} attention + feed-forward"
                    key = key.replace("cross attention", "cross-series attention")
                else:
                    key = label[top]
                groups[key] = groups.get(key, 0) + p.numel()
        say("      Weights loaded into the model (strict: every tensor matched):")
        for key, n in groups.items():
            say(f"        {key:<52}{n:>10,}")
        say(f"        {'total':<52}{n_params:>10,}")
        hist_path = ROOT / "results" / "tables" / "transformer_quantile_s0_history.csv"
        if hist_path.exists():
            import pandas as pd
            h = pd.read_csv(hist_path)
            best = h.loc[h["val_mae"].idxmin()]
            say(f"      Training history: {len(h)} epochs run, best validation MAE {best['val_mae']:.4f} "
                f"at epoch {int(best['epoch'])} (2018-19 season); that epoch's weights are this checkpoint")

        step(5, total, f"Forecasting all {len(self.origins)} test weeks x {len(self.series)} series on {self.device_name}")
        self.X, self.woy = X, woy
        batch = 8
        preds, start = [], time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(X), batch):
                out = self.model(X[i : i + batch].to(self.device), woy[i : i + batch].to(self.device))
                preds.append(out.cpu())
                progress(min(i + batch, len(X)), len(X), start, "model")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            say(f"      Peak GPU memory used by the model: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
        self.pred = to_rates(torch.cat(preds).numpy(), self.scaler)  # (weeks, horizon, series, quantile)

        step(6, total, "Checking against our saved test results")
        import pandas as pd
        saved = pd.read_csv(ROOT / "results" / "predictions" / "transformer_quantile_s0.csv")
        self.arima = self._grid(pd.read_csv(ROOT / "results" / "predictions" / "arima.csv"), "y_pred")
        self.max_diff = max(np.nanmax(np.abs(self._grid(saved, col) - np.clip(self.pred[..., q], 0, None)))
                            for q, col in enumerate(["q10", "y_pred", "q90"]))
        n = len(self.origins) * 4 * len(self.series)
        ok = self.max_diff < 1e-4
        say(f"      {n:,} forecasts x 3 quantiles compared with results/predictions/transformer_quantile_s0.csv: "
            + (f"all match (largest difference {self.max_diff:.1e})" if ok else f"MISMATCH (largest difference {self.max_diff:.2e})"))
        self.verified = ok
        say(f"\nReady in {time.perf_counter() - T0:.1f} s. No training was done; these are the saved weights.\n")

    def _grid(self, frame, col):
        """(weeks, horizon, series) array of one column of a predictions file, test split only."""
        import pandas as pd
        f = frame[frame["split"] == "test"]
        out = np.full((len(self.origins), 4, len(self.series)), np.nan)
        oi = pd.Index(self.origins).get_indexer(f["origin_epiweek"])
        si = pd.Index(self.series).get_indexer(f["series"])
        out[oi, f["horizon"].to_numpy() - 1, si] = f[col].to_numpy()
        return out

    def live(self, i, s):
        """Re-run the model on test week i; return series s's quantiles and the time it took (ms)."""
        torch = self.torch
        t = time.perf_counter()
        with torch.no_grad():
            out = self.model(self.X[i : i + 1].to(self.device), self.woy[i : i + 1].to(self.device))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            out = out.cpu().numpy()
        ms = (time.perf_counter() - t) * 1000
        q = np.clip(self.to_rates(out, self.scaler)[0, :, s, :], 0, None)
        return q, ms

    def window(self, region, age, i):
        from src.data import epiweek_to_date
        s = self.series.index(f"{region}_{age}")
        q, ms = self.live(i, s)
        same = bool(np.allclose(q, np.clip(self.pred[i, :, s, :], 0, None), atol=1e-4))
        pos = self.df.index.get_loc(self.origins[i])
        values = self.df.iloc[:, s].to_numpy()
        return {
            "hist_x": [epiweek_to_date(w) for w in self.weeks[pos - HISTORY_WEEKS + 1 : pos + 1]],
            "hist_y": values[pos - HISTORY_WEEKS + 1 : pos + 1],
            "fut_x": [epiweek_to_date(w) for w in self.weeks[pos + 1 : pos + 5]],
            "actual": values[pos + 1 : pos + 5],
            "q10": q[:, 0], "median": q[:, 1], "q90": q[:, 2],
            "arima": self.arima[i, :, s],
            "made": epiweek_to_date(self.origins[i]),
            "ms": ms, "same": same,
        }

    def ylim(self, region, age):
        """Fixed y-range for a series over the test seasons, so the axis doesn't jump while sliding."""
        s = self.series.index(f"{region}_{age}")
        first = self.df.index.get_loc(self.origins[0]) - HISTORY_WEEKS
        vals = self.df.iloc[first:, s].to_numpy()
        top = max(np.nanmax(vals), np.nanmax(self.pred[:, :, s, 2]), np.nanmax(self.arima[:, :, s]))
        return 0, top * 1.12

    def index_of(self, epiweek):
        return int(np.where(self.origins == epiweek)[0][0])


# ---- the window -----------------------------------------------------------------
class App:
    def __init__(self, fc, plt, widgets, start, live_gpu=True):
        from src.data import REGIONS
        self.fc, self.plt = fc, plt
        self.region, self.age = start[0], start[1]
        self.i = fc.index_of(start[2])
        self.fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
        self.fig.canvas.manager.set_window_title("Flu forecast demo: trained model, test seasons")

        self.ax = self.fig.add_axes([0.05, 0.33, 0.64, 0.56], facecolor="white")
        self.title = self.fig.text(0.05, 0.94, "", fontsize=20, color=INK, weight="bold")
        self.subtitle = self.fig.text(0.05, 0.905, "", fontsize=13, color=MUTED)

        # Right-hand panel: the numbers for this forecast.
        self.fig.text(0.735, 0.86, "OVER THESE 4 WEEKS", fontsize=12, color=MUTED, weight="bold")
        self.err_ours = self.fig.text(0.735, 0.765, "", fontsize=34, color=BLUE, weight="bold")
        self.fig.text(0.735, 0.735, "our error (MAE, ILI % points), computed live", fontsize=12, color=MUTED)
        self.err_arima = self.fig.text(0.735, 0.655, "", fontsize=26, color=ORANGE, weight="bold")
        self.fig.text(0.735, 0.627, "ARIMA's error (saved baseline run)", fontsize=12, color=MUTED)
        self.inside = self.fig.text(0.735, 0.555, "", fontsize=16, color=INK)
        self.verdict = self.fig.text(0.735, 0.51, "", fontsize=16, weight="bold")

        # Model panel: what is running, measured live.
        self.fig.text(0.735, 0.445, "MODEL", fontsize=12, color=MUTED, weight="bold")
        self.fig.text(0.735, 0.39, f"transformer_quantile_s0.pt\n{fc.n_params:,} parameters, trained from scratch",
                      fontsize=11, color=INK, linespacing=1.4)
        self.live_text = self.fig.text(0.735, 0.335, "", fontsize=11, color=INK, linespacing=1.4)
        self.gpu_text = self.fig.text(0.735, 0.30, "", fontsize=11, color=MUTED)
        self.fig.text(0.05, 0.005, "Quantile model, seed 0. Trained on 2009-10 to 2017-18; the test seasons on this "
                      "slider were never used for training or for any choice. "
                      + ("All 206 weeks verified against our saved test results." if fc.verified else
                         "WARNING: live output differs from the saved test results."),
                      fontsize=10, color=MUTED if fc.verified else RED_TEXT)

        # Controls: region and age buttons, week slider, example buttons.
        self.fig.text(0.05, 0.255, "REGION", fontsize=11, color=MUTED, weight="bold")
        ax_r1 = self.fig.add_axes([0.05, 0.035, 0.09, 0.21], facecolor=PAPER)
        ax_r2 = self.fig.add_axes([0.14, 0.035, 0.09, 0.21], facecolor=PAPER)
        self.regions = REGIONS
        r_left, r_right = REGIONS[:6], REGIONS[6:]
        names = {r: ("National" if r == "nat" else f"HHS {r[3:]}") for r in REGIONS}
        self.reg_a = widgets.RadioButtons(ax_r1, [names[r] for r in r_left], active=0, activecolor=BLUE,
                                          label_props={"fontsize": [13] * len(r_left)})
        self.reg_b = widgets.RadioButtons(ax_r2, [names[r] for r in r_right], active=0, activecolor=BLUE,
                                          label_props={"fontsize": [13] * len(r_right)})
        self._names = {v: k for k, v in names.items()}
        self.reg_a.on_clicked(self.set_region)
        self.reg_b.on_clicked(self.set_region)

        self.fig.text(0.26, 0.255, "AGE GROUP", fontsize=11, color=MUTED, weight="bold")
        ax_age = self.fig.add_axes([0.26, 0.035, 0.09, 0.21], facecolor=PAPER)
        ages = list(AGE_NAMES)
        self.age_btn = widgets.RadioButtons(ax_age, ages, active=ages.index(AGE_LABEL[self.age]), activecolor=BLUE,
                                            label_props={"fontsize": [13] * len(ages)})
        self.age_btn.on_clicked(self.set_age)
        for a in (ax_r1, ax_r2, ax_age):
            for spine in a.spines.values():
                spine.set_visible(False)
        self._show_region_selection()

        self.fig.text(0.39, 0.255, "FORECAST WEEK  (drag, or use the arrow keys)", fontsize=11, color=MUTED, weight="bold")
        ax_s = self.fig.add_axes([0.39, 0.175, 0.56, 0.04], facecolor=PAPER)
        self.slider = widgets.Slider(ax_s, "", 0, len(fc.origins) - 1, valinit=self.i, valstep=1,
                                     color=BLUE, track_color=GRID, initcolor="none")
        self.slider.valtext.set_visible(False)
        self.week_text = self.fig.text(0.39, 0.125, "", fontsize=14, color=INK, weight="bold")
        self.slider.on_changed(self.set_week)
        for season, start_ew in [("2022-23", 202240), ("2023-24", 202340), ("2024-25", 202440), ("2025-26", 202540)]:
            j = int(np.searchsorted(fc.origins, start_ew))
            self.fig.text(0.39 + 0.56 * j / (len(fc.origins) - 1), 0.225, season, fontsize=10, color=MUTED)

        self.fig.text(0.39, 0.085, "EXAMPLES", fontsize=11, color=MUTED, weight="bold")
        self.ex_buttons = []
        for k, (key, (_r, _a, _ew, label)) in enumerate(EXAMPLES.items()):
            axb = self.fig.add_axes([0.39 + k * 0.19, 0.03, 0.18, 0.045])
            b = widgets.Button(axb, f"{key}.  {label}", color="white", hovercolor="#e6eefa")
            b.label.set_fontsize(11.5)
            b.on_clicked(lambda _event, key=key: self.example(key))
            self.ex_buttons.append(b)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.refresh_gpu()
        if live_gpu and fc.device.type == "cuda":
            self.timer = self.fig.canvas.new_timer(interval=2000)
            self.timer.add_callback(self.refresh_gpu)
            self.timer.start()
        self.draw()

    # ---- state changes -------------------------------------------------
    def _show_region_selection(self):
        """Two radio groups act as one: only the group holding the region shows a selection."""
        for group, members in [(self.reg_a, self.regions[:6]), (self.reg_b, self.regions[6:])]:
            group._buttons.set_facecolor([BLUE if r == self.region else "none" for r in members])

    def set_region(self, label):
        self.region = self._names[label]
        self._show_region_selection()
        self.draw()

    def set_age(self, label):
        self.age = AGE_NAMES[label]
        self.draw()

    def set_week(self, val):
        self.i = int(val)
        self.draw()

    def example(self, key):
        r, a, ew, _ = EXAMPLES[key]
        self.region, self.age, self.i = r, a, self.fc.index_of(ew)
        self._show_region_selection()
        self.age_btn.eventson = False
        self.age_btn.set_active(list(AGE_NAMES).index(AGE_LABEL[a]))
        self.age_btn.eventson = True
        self.slider.eventson = False
        self.slider.set_val(self.i)
        self.slider.eventson = True
        self.draw()

    def on_key(self, event):
        if event.key in ("right", "left"):
            step_ = 1 if event.key == "right" else -1
            self.slider.set_val(min(max(self.i + step_, 0), len(self.fc.origins) - 1))
        elif event.key in EXAMPLES:
            self.example(event.key)

    def refresh_gpu(self):
        if self.fc.device.type != "cuda":
            self.gpu_text.set_text("Running on the CPU")
        else:
            g = gpu_status()
            self.gpu_text.set_text(f"GPU now: {g['util']}% busy, {g['used']:,} / {g['total']:,} MiB, {g['temp']} C"
                                   if g else "GPU status unavailable (nvidia-smi not found)")
        self.fig.canvas.draw_idle()

    # ---- drawing ---------------------------------------------------------
    def draw(self):
        import matplotlib.dates as mdates
        w = self.fc.window(self.region, self.age, self.i)
        ax = self.ax
        ax.clear()
        last_x, last_y = w["hist_x"][-1], w["hist_y"][-1]
        ax.fill_between(w["fut_x"], w["q10"], w["q90"], color=BLUE, alpha=0.18, linewidth=0, label="80% interval (ours)")
        ax.plot(w["hist_x"] + w["fut_x"], list(w["hist_y"]) + list(w["actual"]), color=INK, linewidth=2.6,
                marker="o", markersize=5, label="Actual")
        ax.plot([last_x] + w["fut_x"], [last_y] + list(w["median"]), color=BLUE, linewidth=2.8, marker="o",
                markersize=8, label="Our forecast (computed live)")
        ax.plot([last_x] + w["fut_x"], [last_y] + list(w["arima"]), color=ORANGE, linewidth=2.2, linestyle="--",
                marker="o", markersize=6, label="ARIMA (saved baseline run)")
        ax.axvline(last_x, color=MUTED, linestyle=":", linewidth=1.5)
        ax.set_ylim(*self.fc.ylim(self.region, self.age))
        ax.annotate("forecast made here", (last_x, ax.get_ylim()[1]), xytext=(-8, -18), textcoords="offset points",
                    ha="right", fontsize=12, color=MUTED)
        ax.set_ylabel("ILI visits, % of all patient visits", fontsize=13, color=MUTED)
        ax.grid(axis="y", color=GRID)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=12, colors=MUTED)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
        ax.legend(frameon=False, fontsize=12, loc="upper left")

        made = w["made"].strftime("%d %b %Y")
        self.title.set_text(f"{REGION_LABEL[self.region]}, ages {AGE_LABEL[self.age]}")
        self.subtitle.set_text(f"4-week forecast made with data up to the week of {made}")
        self.week_text.set_text(f"Week of {made}")

        ours = np.mean(np.abs(w["median"] - w["actual"]))
        arima = np.mean(np.abs(w["arima"] - w["actual"]))
        n_in = int(np.sum((w["q10"] <= w["actual"]) & (w["actual"] <= w["q90"])))
        self.err_ours.set_text(f"{ours:.3f}")
        self.err_arima.set_text(f"{arima:.3f}")
        self.inside.set_text(f"{n_in} of 4 weeks inside our 80% band")
        if ours < arima:
            self.verdict.set_text(f"{(1 - ours / arima) * 100:.0f}% lower error than ARIMA")
            self.verdict.set_color(GREEN_TEXT)
        else:
            self.verdict.set_text("ARIMA did better this time")
            self.verdict.set_color(RED_TEXT)
        where = "GPU" if self.fc.device.type == "cuda" else "CPU"
        self.live_text.set_text(f"This forecast: computed live on the {where} in {w['ms']:.1f} ms"
                                + ("" if w["same"] else "  (differs from saved!)"))
        self.fig.canvas.draw_idle()


def run_cli(fc):
    """Terminal version: pick an example."""
    while True:
        say("Examples: " + "   ".join(f"[{k}] {v[3]}" for k, v in EXAMPLES.items()))
        choice = input("Pick an example (q to quit): ").strip().lower()
        if choice == "q":
            return
        if choice not in EXAMPLES:
            continue
        r, a, ew, _ = EXAMPLES[choice]
        w = fc.window(r, a, fc.index_of(ew))
        say(f"\n{REGION_LABEL[r]}, ages {AGE_LABEL[a]} | data up to the week of {w['made']:%d %b %Y} "
            f"| computed live in {w['ms']:.1f} ms")
        say(f"{'Week of':<13}{'actual':>8}{'ours':>8}{'80% interval':>18}{'ARIMA':>8}")
        for k in range(4):
            say(f"{w['fut_x'][k]:%d %b %Y}  {w['actual'][k]:>8.3f}{w['median'][k]:>8.3f}"
                f"   {w['q10'][k]:.3f} to {w['q90'][k]:.3f}{w['arima'][k]:>8.3f}")
        say(f"MAE: ours {np.mean(np.abs(w['median'] - w['actual'])):.3f} (computed live), "
            f"ARIMA {np.mean(np.abs(w['arima'] - w['actual'])):.3f} (saved baseline run)\n")


def main():
    p = argparse.ArgumentParser(description="Forecast the test seasons with the trained model.")
    p.add_argument("--cli", action="store_true", help="terminal version instead of the window")
    p.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    p.add_argument("--example", choices=list(EXAMPLES), default="1", help="example to open on")
    p.add_argument("--snapshot", help="save the window as a picture to this path and exit")
    args = p.parse_args()

    say("Flu forecasting demo: loading the trained transformer (no training happens here)")
    fc = Forecasts(force_cpu=args.cpu)
    if args.cli:
        run_cli(fc)
        return

    import matplotlib
    matplotlib.use("Agg" if args.snapshot else "TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib import widgets

    plt.rcParams["keymap.fullscreen"] = ["f"]
    for key in ("keymap.back", "keymap.forward", "keymap.home"):
        plt.rcParams[key] = []  # arrow keys move the week instead
    app = App(fc, plt, widgets, start=EXAMPLES[args.example][:3], live_gpu=not args.snapshot)
    if args.snapshot:
        app.fig.savefig(args.snapshot, dpi=100, facecolor=PAPER)
        say(f"Saved {args.snapshot}")
        return
    say("Opening the window (left / right arrows move the week, 1 / 2 / 3 jump to the examples, f = full screen).")
    try:
        app.fig.canvas.manager.window.state("zoomed")  # maximise the Tk window
    except Exception:
        pass
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    say("Demo closed.")


if __name__ == "__main__":
    main()
