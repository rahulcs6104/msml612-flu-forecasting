"""Train channel-independent PatchTST from scratch on the fixed ILINet snapshot.

Implementation: Hugging Face Transformers 4.57.3, PatchTSTForPrediction.
https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/patchtst
Nie et al. (ICLR 2023), https://arxiv.org/abs/2211.14730.
The encoder, patch embedding and forecast head share weights across series;
there is no cross-channel attention and no pretrained checkpoint is loaded.

Install: pip install torch==2.9.1 transformers==4.57.3 matplotlib requests
Run: python -m src.patchtst_baseline --seeds 0 1 2
Settings are fixed before test scoring. Only validation MAE selects epochs.
Outputs: patchtst_s<seed>.csv, histories, run settings, metrics and loss curves.
Checkpoints remain in the ignored checkpoints/ directory. By default, existing
run files are protected; --overwrite explicitly allows rerunning the seeds.
"""
import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import transformers
from transformers import PatchTSTConfig, PatchTSTForPrediction

from src.data import ROOT, PROCESSED_PATH, Scaler, load_processed, make_windows, split_series, train_frame
from src.evaluate import evaluate_files, load_predictions


def make_config(args, n_series):
    """Configure shared, independent channels with 4-week patch tokens."""
    if args.L < args.patch_length or args.patch_length < 1 or args.patch_stride < 1:
        raise ValueError("Require L >= patch_length >= 1 and patch_stride >= 1")
    if (args.L - args.patch_length) % args.patch_stride:
        raise ValueError("Patch stride must cover the complete input window")
    return PatchTSTConfig(
        num_input_channels=n_series, context_length=args.L, prediction_length=4,
        patch_length=args.patch_length, patch_stride=args.patch_stride,
        d_model=args.d_model, num_hidden_layers=args.layers, num_attention_heads=4,
        ffn_dim=args.d_model * 2, channel_attention=False, share_embedding=True,
        share_projection=True, pooling_type=None, norm_type="batchnorm",
        scaling="std", loss="mse", do_mask_input=False,
        attention_dropout=0.0, positional_dropout=args.dropout,
        ff_dropout=args.dropout, path_dropout=args.dropout, head_dropout=args.dropout,
    )


def set_seed(seed):
    """Seed initialization, minibatch shuffling and dropout."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data(df, L):
    """Fit the log1p/z-score scaler only on train; retain all split origins."""
    scaler = Scaler().fit(train_frame(df))
    scaled = pd.DataFrame(scaler.transform(df.to_numpy()), index=df.index, columns=df.columns)
    data = {}
    for split in ["train", "val", "test", "covid"]:
        X, Y, origins = make_windows(scaled, split, L=L, H=4)
        data[split] = (torch.from_numpy(X), torch.from_numpy(Y), origins)
    return scaler, data


@torch.no_grad()
def predict_rates(model, inputs, scaler, device, batch_size):
    """Predict independently per series, invert scaling and clip rates at zero."""
    model.eval()
    predictions = []
    for x in inputs.split(batch_size):
        predictions.append(model(past_values=x.to(device)).prediction_outputs.cpu().numpy())
    scaled = np.concatenate(predictions)
    rates = np.clip(scaler.inverse_transform(scaled), 0, None)
    if not np.isfinite(rates).all():
        raise ValueError("Non-finite inverse-transformed forecasts")
    return rates


def prediction_rows(df, split, origins, predictions):
    """Match each (origin, horizon, series) to the original observed rate."""
    n, horizon, series_count = predictions.shape
    if n != len(origins) or horizon != 4 or series_count != len(df.columns):
        raise ValueError("Prediction shape must be (len(origins), 4, number of series)")
    positions = df.index.get_indexer(origins)
    if np.any(positions < 0) or np.any(positions + horizon >= len(df)):
        raise ValueError("Forecast origins or targets are outside the data")
    target_positions = positions[:, None] + np.arange(1, horizon + 1)[None, :]
    regions, ages = zip(*(split_series(s) for s in df.columns))
    return pd.DataFrame({
        "split": split,
        "origin_epiweek": np.repeat(origins, horizon * series_count),
        "target_epiweek": np.repeat(df.index.to_numpy()[target_positions].reshape(-1), series_count),
        "series": np.tile(df.columns.to_numpy(), n * horizon),
        "region": np.tile(regions, n * horizon),
        "age_group": np.tile(ages, n * horizon),
        "horizon": np.tile(np.repeat(np.arange(1, horizon + 1), series_count), n),
        "y_true": df.to_numpy()[target_positions].reshape(-1),
        "y_pred": predictions.reshape(-1),
    })


def plot_history(history, seed, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(history.epoch, history.train_mse)
    axes[0].set(xlabel="Epoch", ylabel="MSE (scaled log1p rate)", title="Training loss")
    axes[1].plot(history.epoch, history.val_mae)
    best = history.loc[history.val_mae.idxmin()]
    axes[1].axvline(best.epoch, linestyle="--", color="grey")
    axes[1].set(xlabel="Epoch", ylabel="MAE (percentage points)", title="Validation MAE")
    fig.suptitle(f"PatchTST, seed {seed}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_seed(args, config, seed, df, scaler, data, device):
    """Train one random initialization; select weights by validation MAE only."""
    set_seed(seed)
    model = PatchTSTForPrediction(config).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loader = DataLoader(
        TensorDataset(data["train"][0], data["train"][1]), batch_size=args.batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    val_truth = scaler.inverse_transform(data["val"][1].numpy())
    best_mae, best_epoch, best_state, stale = float("inf"), 0, None, 0
    history = []
    start = time.perf_counter()
    print(f"seed {seed}: {parameters:,} parameters; device={device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_loss, count = 0.0, 0
        for X, Y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(past_values=X.to(device), future_values=Y.to(device)).loss
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at seed {seed}, epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            squared_loss += loss.item() * len(X)
            count += len(X)
        rates = predict_rates(model, data["val"][0], scaler, device, args.batch_size)
        mae = float(np.abs(rates - val_truth).mean())
        history.append({"epoch": epoch, "train_mse": squared_loss / count, "val_mae": mae})
        if mae < best_mae:
            best_mae, best_epoch, stale = mae, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= args.patience:
            print(f"seed {seed} epoch {epoch}: train={squared_loss/count:.5f} "
                  f"val={mae:.5f}; best={best_mae:.5f} at {best_epoch}", flush=True)
        if stale >= args.patience:
            break
    duration = time.perf_counter() - start
    model.load_state_dict(best_state)
    name = f"patchtst_s{seed}"
    root = args.output_root
    history = pd.DataFrame(history)
    history.to_csv(root / "results/tables" / f"{name}_history.csv", index=False)
    plot_history(history, seed, root / "results/figures" / f"{name}_loss.png")
    torch.save({
        "state_dict": best_state, "config": config.to_dict(), "seed": seed,
        "scaler_mean": scaler.mean.tolist(), "scaler_std": scaler.std.tolist(),
        "series": list(df.columns), "best_epoch": best_epoch,
    }, root / "checkpoints" / f"{name}.pt")
    rows = []
    for split in ["test", "covid"]:
        rates = predict_rates(model, data[split][0], scaler, device, args.batch_size)
        rows.append(prediction_rows(df, split, data[split][2], rates))
    path = root / "results/predictions" / f"{name}.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    load_predictions(path)
    return {"model": name, "seed": seed, "epochs": len(history), "best_epoch": best_epoch,
            "best_val_mae": best_mae, "training_seconds": duration, "parameters": parameters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--L", type=int, default=52)
    parser.add_argument("--patch-length", type=int, default=4)
    parser.add_argument("--patch-stride", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads, args.layers) < 1:
        parser.error("epochs, patience, batch size, threads and layers must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)
    for folder in ["results/predictions", "results/tables", "results/figures", "checkpoints"]:
        (args.output_root / folder).mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        for seed in args.seeds:
            for path in [args.output_root / "results/predictions" / f"patchtst_s{seed}.csv",
                         args.output_root / "results/tables" / f"patchtst_s{seed}_history.csv",
                         args.output_root / "checkpoints" / f"patchtst_s{seed}.pt"]:
                if path.exists():
                    parser.error(f"Run already exists: {path}; use another output root or --overwrite")
    df = load_processed()
    config = make_config(args, len(df.columns))
    scaler, data = prepare_data(df, args.L)
    settings = {
        "implementation": "transformers.PatchTSTForPrediction", "pretrained": False,
        "reference": "https://arxiv.org/abs/2211.14730",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "config": config.to_dict(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "device": str(device),
        "data_sha256": hashlib.sha256(PROCESSED_PATH.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "series": list(df.columns), "windows": {s: len(t[0]) for s, t in data.items()},
        "scaler_mean": scaler.mean.tolist(), "scaler_std": scaler.std.tolist(),
        "selection": "lowest validation MAE, original rate scale, clipped at zero",
        "seed_spread": "sample standard deviation (ddof=1)",
    }
    (args.output_root / "results/tables/patchtst_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    runs = [train_seed(args, config, seed, df, scaler, data, device) for seed in args.seeds]
    pd.DataFrame(runs).to_csv(args.output_root / "results/tables/patchtst_runs.csv", index=False)
    paths = [args.output_root / "results/predictions" / f"patchtst_s{s}.csv" for s in args.seeds]
    for name, table in evaluate_files(paths).items():
        table.to_csv(args.output_root / "results/tables" / f"patchtst_{name}.csv", index=False)
        if name == "metrics":
            summary = table.groupby(["split", "horizon"], sort=False).agg(
                MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                n_seeds=("model", "nunique"), n_forecasts_per_seed=("n_forecasts", "first"),
            ).reset_index()
            summary.to_csv(args.output_root / "results/tables/patchtst_seed_summary.csv", index=False)
            print(summary[summary.horizon == "all"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
