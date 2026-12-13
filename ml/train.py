#!/usr/bin/env python3
"""Train MiNet heteroscedastic LiDAR degeneracy predictor with bag-level splitting.

usage:
  python3 ml/train.py \
    --dataset ml/data/world1_dataset.npz \
    --activation silu \
    --out ml/weights/minet.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml.features import FeatureScaler
from ml.models import DegeneracyPredictor, MiNet, gaussian_nll_loss


def split_by_bag(
    bag_ids: np.ndarray,
    bag_names: Sequence[str],
    val_bags: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return non-overlapping (train_idx, val_idx) indices split strictly by bag."""
    names = [str(name) for name in bag_names]
    if not names:
        raise ValueError("bag_names must not be empty.")

    if val_bags is None or len(val_bags) == 0:
        val_names = {names[-1]}
    else:
        val_names = {str(name) for name in val_bags}
        unknown = val_names - set(names)
        if unknown:
            raise ValueError(
                f"Unknown validation bag(s): {sorted(unknown)}. Available bags: {names}"
            )

    val_bag_ids = [idx for idx, name in enumerate(names) if name in val_names]
    bag_ids_arr = np.asarray(bag_ids)
    val_mask = np.isin(bag_ids_arr, val_bag_ids)
    train_idx = np.flatnonzero(~val_mask)
    val_idx = np.flatnonzero(val_mask)

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f"Bag split produced an empty partition: train={len(train_idx)}, val={len(val_idx)}."
        )
    return train_idx, val_idx


def constant_baseline_nll(E_train: np.ndarray, E_val: np.ndarray) -> float:
    """Evaluate Gaussian NLL of a constant-variance predictor fit on E_train."""
    e_tr = np.asarray(E_train, dtype=np.float64)
    e_va = np.asarray(E_val, dtype=np.float64)
    var = np.maximum(np.mean(e_tr ** 2, axis=0), 1e-8)
    nll = 0.5 * np.mean(np.log(var) + (e_va ** 2) / var)
    return float(nll)


def train_model(
    X: np.ndarray,
    E: np.ndarray,
    bag_ids: np.ndarray,
    bag_names: Sequence[str],
    out_path: str | Path,
    val_bags: Sequence[str] | None = None,
    activation: str = "silu",
    hidden_dim: int = 64,
    dropout: float = 0.1,
    epochs: int = 200,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 25,
    seed: int = 42,
) -> dict[str, float]:
    """Train MiNet with bag-level split, early stopping, and checkpoint export."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_idx, val_idx = split_by_bag(bag_ids, bag_names, val_bags=val_bags)
    X_tr_raw = np.asarray(X[train_idx], dtype=np.float32)
    E_tr = np.asarray(E[train_idx], dtype=np.float32)
    X_va_raw = np.asarray(X[val_idx], dtype=np.float32)
    E_va = np.asarray(E[val_idx], dtype=np.float32)

    scaler = FeatureScaler.fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiNet(
        in_dim=int(X_tr.shape[1]),
        hidden_dim=hidden_dim,
        dropout=dropout,
        activation=activation,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(E_tr))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    X_va_t = torch.from_numpy(X_va).to(device)
    E_va_t = torch.from_numpy(E_va).to(device)

    best_val_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, eb in train_loader:
            xb = xb.to(device)
            eb = eb.to(device)
            optimizer.zero_grad()
            log_var = model(xb)
            loss = gaussian_nll_loss(log_var, eb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_log_var = model(X_va_t)
            val_nll_epoch = float(gaussian_nll_loss(val_log_var, E_va_t).item())

        if not math.isfinite(val_nll_epoch):
            break

        if val_nll_epoch < best_val_nll - 1e-6:
            best_val_nll = val_nll_epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if epochs > 0 and best_state is None:
        raise RuntimeError("Training diverged: non-finite validation NLL")

    model = model.to("cpu")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_log_var_cpu = model(torch.from_numpy(X_va))
        val_nll = float(gaussian_nll_loss(val_log_var_cpu, torch.from_numpy(E_va)).item())
        val_sigma = np.exp(0.5 * val_log_var_cpu.numpy())

    if not math.isfinite(val_nll):
        raise RuntimeError("Training diverged: non-finite validation NLL")

    const_nll = constant_baseline_nll(E_tr, E_va)
    val_sx = val_sigma[:, 0]
    val_ax = np.abs(E_va[:, 0])
    if float(np.ptp(val_sx)) < 1e-12 or float(np.ptp(val_ax)) < 1e-12:
        spearman_sigma_x = 0.0
    else:
        rho = float(spearmanr(val_sx, val_ax).statistic)
        spearman_sigma_x = rho if math.isfinite(rho) else 0.0
    abs_err = np.abs(E_va)
    coverage_1sigma = float(np.mean(abs_err <= val_sigma))
    coverage_2sigma = float(np.mean(abs_err <= 2.0 * val_sigma))
    train_scans = int(len(train_idx))
    val_scans = int(len(val_idx))

    names_list = [str(name) for name in bag_names]
    bag_ids_arr = np.asarray(bag_ids)
    train_bag_names = [names_list[int(i)] for i in sorted(np.unique(bag_ids_arr[train_idx]))]
    val_bag_names = [names_list[int(i)] for i in sorted(np.unique(bag_ids_arr[val_idx]))]

    metadata = {
        "activation": str(activation).lower(),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "train_scans": train_scans,
        "val_scans": val_scans,
        "train_bags": train_bag_names,
        "val_bags": val_bag_names,
        "val_nll": val_nll,
        "const_baseline_nll": const_nll,
        "spearman_sigma_x": spearman_sigma_x,
        "coverage_1sigma": coverage_1sigma,
        "coverage_2sigma": coverage_2sigma,
    }
    DegeneracyPredictor.save_checkpoint(out_path, model=model, scaler=scaler, metadata=metadata)

    return {
        "val_nll": val_nll,
        "const_baseline_nll": const_nll,
        "spearman_sigma_x": spearman_sigma_x,
        "coverage_1sigma": coverage_1sigma,
        "coverage_2sigma": coverage_2sigma,
        "train_scans": train_scans,
        "val_scans": val_scans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiNet degeneracy variance predictor.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("ml/data/world1_dataset.npz"),
        help="Path to extracted .npz dataset",
    )
    parser.add_argument(
        "--val-bags",
        nargs="*",
        default=None,
        help="Bag name(s) to hold out for validation (defaults to last bag)",
    )
    parser.add_argument(
        "--activation",
        choices=["silu", "relu"],
        default="silu",
        help="Hidden-layer activation function",
    )
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden layer width")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (epochs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/weights/minet.pt"),
        help="Output checkpoint path",
    )
    args = parser.parse_args()

    if not args.dataset.is_file():
        raise SystemExit(f"Dataset file not found: {args.dataset}")

    with np.load(args.dataset) as data:
        X = data["X"]
        E = data["E"]
        bag_ids = data["bag_ids"]
        bag_names = [str(name) for name in data["bag_names"]]

    metrics = train_model(
        X=X,
        E=E,
        bag_ids=bag_ids,
        bag_names=bag_names,
        out_path=args.out,
        val_bags=args.val_bags,
        activation=args.activation,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
    )

    print(f"MiNet ({args.activation}) training complete -> {args.out}")
    print(f"  Scans            : train={metrics['train_scans']}, val={metrics['val_scans']}")
    print(
        f"  Val NLL          : {metrics['val_nll']:.4f} "
        f"(constant baseline: {metrics['const_baseline_nll']:.4f})"
    )
    print(f"  Spearman(sx,|ex|): {metrics['spearman_sigma_x']:.4f}")
    print(
        f"  Coverage         : 1-sigma={metrics['coverage_1sigma'] * 100:.1f}%, "
        f"2-sigma={metrics['coverage_2sigma'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
