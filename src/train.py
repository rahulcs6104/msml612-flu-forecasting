"""Train the flu transformer and write its test / COVID-period predictions.

Run from the repo root, e.g.
    python -m src.train --name transformer_v1
Writes results/predictions/<name>.csv (shared format), the per-epoch history
to results/tables/<name>_history.csv and the loss curve to
results/figures/<name>_loss.png. The best checkpoint goes to checkpoints/.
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
from src.data import ROOT, Scaler, load_processed, make_windows, split_series, train_frame
from src.model import FluTransformer, count_parameters

PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
CKPT_DIR = ROOT / "checkpoints"

EVAL_SPLITS = ["test", "covid"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="transformer_v1")
    p.add_argument("--L", type=int, default=52)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--patch_len", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no_cross", action="store_true", help="drop cross-series attention")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def week_of_year(df, origins, L):
    """MMWR week number (1-53) of every input week, shape (n, L)."""
    weeks = df.index.to_numpy()
    pos = df.index.get_indexer(origins)
    idx = pos[:, None] + np.arange(-L + 1, 1)[None, :]
    return weeks[idx] % 100


def build_split(df_scaled, split, L, H):
    X, Y, origins = make_windows(df_scaled, split, L, H)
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
    """(n, H, S) scaled values -> rates in %."""
    n, H, S = z.shape
    return scaler.inverse_transform(z.reshape(-1, S)).reshape(n, H, S)


def evaluate(model, tensors, scaler, device):
    """MSE on the scaled axis and MAE on the rate scale."""
    pred = predict(model, tensors, device)
    y = tensors[1].numpy()
    mse = float(((pred - y) ** 2).mean())
    mae = float(np.abs(to_rates(pred, scaler) - to_rates(y, scaler)).mean())
    return mse, mae


def prediction_rows(df, split, origins, pred, H):
    """Long-format rows matching the shared predictions file."""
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
        "y_pred": np.clip(pred.reshape(-1), 0, None),
    })


def plot_history(history, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(history["epoch"], history["train_mse"], label="train")
    ax1.plot(history["epoch"], history["val_mse"], label="validation")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("MSE (scaled log1p rate)")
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


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_processed()
    scaler = Scaler().fit(train_frame(df))
    df_scaled = pd.DataFrame(scaler.transform(df.to_numpy()), index=df.index, columns=df.columns)

    data = {s: build_split(df_scaled, s, args.L, args.H) for s in ["train", "val"] + EVAL_SPLITS}
    train_loader = DataLoader(
        TensorDataset(*data["train"][0]), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = FluTransformer(
        series=list(df.columns), L=args.L, H=args.H, patch_len=args.patch_len,
        d_model=args.d_model, n_heads=args.n_heads, n_blocks=args.n_blocks,
        d_ff=args.d_ff, dropout=args.dropout, cross_series=not args.no_cross,
    ).to(device)
    print(f"{args.name}: {count_parameters(model):,} parameters, device {device}")
    print("windows: " + ", ".join(f"{s} {len(t[0])}" for s, (t, _) in data.items()))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.MSELoss()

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

        val_mse, val_mae = evaluate(model, data["val"][0], scaler, device)
        history.append({"epoch": epoch, "train_mse": total / count, "val_mse": val_mse, "val_mae": val_mae})

        if val_mae < best_mae:
            best_mae, best_state, bad_epochs = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
        if epoch % 10 == 0 or bad_epochs == 0:
            print(f"  epoch {epoch:3d}  train {total / count:.4f}  val mse {val_mse:.4f}  val mae {val_mae:.4f}")
        if bad_epochs >= args.patience:
            print(f"  early stop at epoch {epoch}")
            break
    print(f"trained in {time.time() - start:.0f}s, best val MAE {best_mae:.4f}")

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "args": vars(args)}, CKPT_DIR / f"{args.name}.pt")

    history = pd.DataFrame(history)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(TABLE_DIR / f"{args.name}_history.csv", index=False)
    plot_history(history, FIG_DIR / f"{args.name}_loss.png")

    rows = []
    for split in EVAL_SPLITS:
        tensors, origins = data[split]
        pred = to_rates(predict(model, tensors, device), scaler)
        rows.append(prediction_rows(df, split, origins, pred, args.H))
    preds = pd.concat(rows, ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PRED_DIR / f"{args.name}.csv", index=False)

    table, by_age = summarize({args.name: preds})
    print(table.xs("all", level="horizon"))
    print(table.xs("test", level="split"))
    print(by_age.xs("test", level="split"))


if __name__ == "__main__":
    main()
