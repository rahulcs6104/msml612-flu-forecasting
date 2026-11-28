"""Train the flu transformer and write its test / COVID-period predictions.

Run from the repo root, e.g.
    python -m src.train --name transformer_final_s0 --seed 0
The defaults are the final configuration picked on the validation season
(see src/tune.py and results/tuning/). Transformer v1 from the interim report
is reproduced with
    python -m src.train --name transformer_v1 --head series --lr 5e-4 --epochs 200 --warmup 0 --patience 30
Writes results/predictions/<name>.csv (shared format), the per-epoch history
to results/tables/<name>_history.csv and the loss curve to
results/figures/<name>_loss.png. The best checkpoint goes to checkpoints/.

To use a saved checkpoint (e.g. for the attention analysis):
    from src.train import load_model, load_split
    model, args = load_model("checkpoints/transformer_final_s0.pt")
    (X, Y, woy), origins, df, scaler = load_split(args, "test")
    pred, attention = model(X, woy, return_attention=True)
"""
import argparse
import copy
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.baselines import summarize
from src.data import (
    ROOT, VARIANTS, Scaler, load_processed, make_windows, select_series, split_series, train_frame,
)
from src.model import FluTransformer, count_parameters

PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
CKPT_DIR = ROOT / "checkpoints"
TUNE_DIR = ROOT / "results" / "tuning"

EVAL_SPLITS = ["test", "covid"]
QUANTILES = [0.1, 0.5, 0.9]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="transformer_v1")
    p.add_argument("--series", choices=list(VARIANTS), default="all",
                   help="input/output series: all 55, no_young (33), age65plus (11) or region totals (11)")
    p.add_argument("--include_covid", action="store_true",
                   help="add the COVID seasons (2019-20 to 2021-22) to the training windows")
    p.add_argument("--L", type=int, default=52)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--patch_len", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no_cross", action="store_true", help="drop cross-series attention")
    p.add_argument("--head", choices=["shared", "series"], default="shared",
                   help="one output head shared by all series, or one per series (v1)")
    # Older spelling of --head shared, kept so earlier commands still run.
    p.add_argument("--shared_head", dest="head", action="store_const", const="shared", help=argparse.SUPPRESS)
    p.add_argument("--quantiles", action="store_true",
                   help="predict the 0.1 / 0.5 / 0.9 quantiles with pinball loss (writes q10, q90)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=60, help="length of the cosine schedule")
    p.add_argument("--warmup", type=int, default=5, help="linear warm-up epochs")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--tune", action="store_true",
                   help="tuning run: validation only, history to results/tuning/, no test predictions")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(warmup, epochs):
    """Linear warm-up for `warmup` epochs, then cosine decay over the rest of `epochs`.

    The factor is applied per epoch; the last epoch still has a small non-zero lr.
    """
    def f(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))
    return f


def week_of_year(df, origins, L):
    """MMWR week number (1-53) of every input week, shape (n, L)."""
    weeks = df.index.to_numpy()
    pos = df.index.get_indexer(origins)
    idx = pos[:, None] + np.arange(-L + 1, 1)[None, :]
    return weeks[idx] % 100


def build_split(df_scaled, split, L, H, include_covid=False):
    X, Y, origins = make_windows(df_scaled, split, L, H, include_covid=include_covid and split == "train")
    woy = week_of_year(df_scaled, origins, L)
    tensors = [torch.tensor(X), torch.tensor(Y), torch.tensor(woy, dtype=torch.long)]
    return tensors, origins


@torch.no_grad()
def predict(model, tensors, device, batch_size=256):
    model.eval()
    X, _, woy = tensors
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i : i + batch_size].to(device), woy[i : i + batch_size].to(device)).cpu())
    return torch.cat(out).numpy()


def to_rates(z, scaler):
    """(n, H, S) or (n, H, S, Q) scaled values -> rates in %.

    The scaling is monotone, so quantiles on the scaled axis map straight to
    quantiles of the rate.
    """
    if z.ndim == 4:
        return np.stack([to_rates(z[..., i], scaler) for i in range(z.shape[-1])], axis=-1)
    n, H, S = z.shape
    return scaler.inverse_transform(z.reshape(-1, S)).reshape(n, H, S)


def pinball_loss(pred, y, quantiles):
    """Mean pinball (quantile) loss. pred (B, H, S, Q), y (B, H, S)."""
    q = torch.tensor(quantiles, device=pred.device)
    err = y[..., None] - pred
    return torch.maximum(q * err, (q - 1) * err).mean()


def median_of(pred, quantiles):
    """Point forecast: the 0.5 quantile, or the prediction itself."""
    return pred if quantiles is None else pred[..., quantiles.index(0.5)]


def evaluate(model, tensors, scaler, device, quantiles=None):
    """MSE on the scaled axis and MAE on the rate scale, both for the median.

    Quantile models also return the share of true values inside the
    outermost interval (0.1 to 0.9, so 80%); point models return None.
    """
    pred = predict(model, tensors, device)
    y = tensors[1].numpy()
    point = median_of(pred, quantiles)
    mse = float(((point - y) ** 2).mean())
    mae = float(np.abs(to_rates(point, scaler) - to_rates(y, scaler)).mean())
    cover = None
    if quantiles is not None:
        cover = float(((pred[..., 0] <= y) & (y <= pred[..., -1])).mean())
    return mse, mae, cover


def prediction_rows(df, split, origins, pred, H, quantiles=None):
    """Long-format rows matching the shared predictions file.

    For a quantile model `pred` is (n, H, S, Q): y_pred is the median and
    every other quantile gets its own column (q10, q90).
    """
    point = median_of(pred, quantiles)
    weeks = df.index.to_numpy()
    pos = df.index.get_indexer(origins)
    n, S = len(origins), df.shape[1]
    truth = df.to_numpy()

    o = np.repeat(np.arange(n), H * S)
    h = np.tile(np.repeat(np.arange(1, H + 1), S), n)
    s = np.tile(np.arange(S), n * H)
    series = np.array(df.columns)[s]
    regions, ages = zip(*(split_series(c) for c in df.columns))

    return pd.DataFrame({
        "split": split,
        "origin_epiweek": weeks[pos[o]],
        "target_epiweek": weeks[pos[o] + h],
        "series": series,
        "region": np.array(regions)[s],
        "age_group": np.array(ages)[s],
        "horizon": h,
        "y_true": truth[pos[o] + h, s],
        "y_pred": np.clip(point.reshape(-1), 0, None),
        **{
            f"q{round(q * 100)}": np.clip(pred[..., i].reshape(-1), 0, None)
            for i, q in enumerate(quantiles or []) if q != 0.5
        },
    })


def plot_history(history, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    if "train_pinball" in history:
        ax1.plot(history["epoch"], history["train_pinball"], label="train (pinball)")
        ax1.plot(history["epoch"], history["val_mse"], label="validation (MSE of median)")
        ax1.set_ylabel("loss (scaled log1p rate)")
    else:
        ax1.plot(history["epoch"], history["train_mse"], label="train")
        ax1.plot(history["epoch"], history["val_mse"], label="validation")
        ax1.set_ylabel("MSE (scaled log1p rate)")
    ax1.set_xlabel("epoch")
    ax1.set_title("Training loss")
    ax1.legend()

    ax2.plot(history["epoch"], history["val_mae"], color="C1")
    best = history.loc[history["val_mae"].idxmin()]
    ax2.axvline(best["epoch"], color="grey", ls="--", lw=1)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("MAE (ILI rate, % points)")
    ax2.set_title(f"Validation MAE (best {best['val_mae']:.3f} at epoch {int(best['epoch'])})")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Settings that older checkpoints (transformer v1) did not store, and the
# value they implicitly had.
CHECKPOINT_DEFAULTS = {"series": "all", "head": "series", "quantiles": False, "include_covid": False}


def build_model(args, series):
    """FluTransformer for the given settings (argparse Namespace) and series names."""
    return FluTransformer(
        series=list(series), L=args.L, H=args.H, patch_len=args.patch_len,
        d_model=args.d_model, n_heads=args.n_heads, n_blocks=args.n_blocks,
        d_ff=args.d_ff, dropout=args.dropout, cross_series=not args.no_cross,
        shared_head=args.head == "shared", quantiles=QUANTILES if args.quantiles else None,
    )


def scaled_data(series_variant):
    """Rates for one series variant, the training-period scaler and the scaled table.

    The scaler is always fit on the 2009-10 to 2017-18 training weeks, also
    with --include_covid, so every variant is scaled the same way.
    """
    df = select_series(load_processed(), series_variant)
    scaler = Scaler().fit(train_frame(df))
    df_scaled = pd.DataFrame(scaler.transform(df.to_numpy()), index=df.index, columns=df.columns)
    return df, scaler, df_scaled


def load_model(path, device="cpu"):
    """Rebuild a trained model from a checkpoint written by this script.

    Returns the model in eval mode and its settings as an argparse Namespace.
    Works for older checkpoints too (missing settings get CHECKPOINT_DEFAULTS).
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    args = argparse.Namespace(**{**CHECKPOINT_DEFAULTS, **ckpt["args"]})
    df, _, _ = scaled_data(args.series)
    model = build_model(args, df.columns).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, args


def load_split(args, split):
    """Model inputs for one split, for the settings of a loaded checkpoint.

    Returns (X, Y, woy) tensors on the scaled axis, the origin epiweeks, the
    rate table and the scaler (`to_rates(pred, scaler)` converts outputs back
    to rates).
    """
    df, scaler, df_scaled = scaled_data(args.series)
    tensors, origins = build_split(df_scaled, split, args.L, args.H, args.include_covid)
    return tensors, origins, df, scaler


def save_tuning_run(args, history, n_params, seconds):
    """Validation-only run: keep the history and write a one-row summary.

    Each run writes its own file in results/tuning/rows/ so several runs can go
    at once; `src.tune` combines them into results/tuning/runs.csv.
    """
    (TUNE_DIR / "rows").mkdir(parents=True, exist_ok=True)
    history.to_csv(TUNE_DIR / f"{args.name}_history.csv", index=False)
    best = history.loc[history["val_mae"].idxmin()]
    row = {
        **{k: v for k, v in vars(args).items() if k != "tune"},
        "params": n_params,
        "best_val_mae": best["val_mae"],
        "best_epoch": int(best["epoch"]),
        "epochs_run": int(history["epoch"].iloc[-1]),
        "train_loss_at_best": best.get("train_mse", best.get("train_pinball")),
        "val_mse_at_best": best["val_mse"],
        "val_cover80_at_best": best.get("val_cover80"),
        "seconds": round(seconds, 1),
    }
    pd.DataFrame([row]).to_csv(TUNE_DIR / "rows" / f"{args.name}.csv", index=False)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, scaler, df_scaled = scaled_data(args.series)

    splits = ["train", "val"] if args.tune else ["train", "val"] + EVAL_SPLITS
    data = {s: build_split(df_scaled, s, args.L, args.H, args.include_covid) for s in splits}
    train_loader = DataLoader(
        TensorDataset(*data["train"][0]), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = build_model(args, df.columns).to(device)
    print(f"{args.name}: {df.shape[1]} series ({args.series}), {count_parameters(model):,} parameters, device {device}")
    print("windows: " + ", ".join(f"{s} {len(t[0])}" for s, (t, _) in data.items()))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup, args.epochs))
    quantiles = QUANTILES if args.quantiles else None
    if quantiles is None:
        loss_fn, loss_name = torch.nn.MSELoss(), "train_mse"
    else:
        loss_fn, loss_name = (lambda p, y: pinball_loss(p, y, quantiles)), "train_pinball"

    history, best_mae, best_state, bad_epochs = [], float("inf"), None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for X, Y, woy in train_loader:
            X, Y, woy = X.to(device), Y.to(device), woy.to(device)
            loss = loss_fn(model(X, woy), Y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(X)
            count += len(X)
        sched.step()

        val_mse, val_mae, val_cover = evaluate(model, data["val"][0], scaler, device, quantiles)
        record = {"epoch": epoch, loss_name: total / count, "val_mse": val_mse, "val_mae": val_mae}
        if quantiles is not None:
            record["val_cover80"] = val_cover
        history.append(record)

        if val_mae < best_mae:
            best_mae, best_state, bad_epochs = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
        if epoch % 10 == 0 or bad_epochs == 0:
            print(f"  epoch {epoch:3d}  train {total / count:.4f}  val mse {val_mse:.4f}  val mae {val_mae:.4f}")
        if bad_epochs >= args.patience:
            print(f"  early stop at epoch {epoch}")
            break
    seconds = time.time() - start
    print(f"trained in {seconds:.0f}s, best val MAE {best_mae:.4f}")

    history = pd.DataFrame(history)
    if args.tune:
        save_tuning_run(args, history, count_parameters(model), seconds)
        return

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "args": vars(args)}, CKPT_DIR / f"{args.name}.pt")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(TABLE_DIR / f"{args.name}_history.csv", index=False)
    plot_history(history, FIG_DIR / f"{args.name}_loss.png")

    rows = []
    for split in EVAL_SPLITS:
        tensors, origins = data[split]
        pred = to_rates(predict(model, tensors, device), scaler)
        rows.append(prediction_rows(df, split, origins, pred, args.H, quantiles))
    preds = pd.concat(rows, ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PRED_DIR / f"{args.name}.csv", index=False)

    table, by_age = summarize({args.name: preds})
    print(table.xs("all", level="horizon"))
    print(table.xs("test", level="split"))
    print(by_age.xs("test", level="split"))


if __name__ == "__main__":
    main()
