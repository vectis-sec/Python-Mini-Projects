import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import cleanQuirks, kFoldSplits, perFoldPreprocessing
from model import HousePriceMLP, init_weights


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )

def train_one_fold(
    train_loader,
    X_va_t: torch.Tensor,
    y_va_t: torch.Tensor,
    hidden_dims: list[int],
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    device: torch.device,
    seed: int = 42,
):
    seed_everything(seed)

    in_features = X_va_t.shape[1]
    model = HousePriceMLP(in_features=in_features, hidden_dims=hidden_dims, dropout=dropout)
    init_weights(model)
    model = model.to(device)

    # Move validation tensors to GPU once instead of every epoch
    X_va_dev = X_va_t.to(device)
    y_va_dev = y_va_t.to(device)

    loss_fn = nn.MSELoss()
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)

    best_val_rmse = float("inf")
    best_state = None
    wait = 0
    train_rmses, val_rmses = [], []

    for epoch in range(1, max_epochs + 1):
        # --- 1. Training pass (Dropout ON) ---
        model.train()
        loss_sum, n_total = 0.0, 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(Xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(yb)
            n_total += len(yb)

        train_rmse = (loss_sum / n_total) ** 0.5
        train_rmses.append(train_rmse)

        # --- 2. Validation pass (Dropout OFF, no gradients) ---
        model.eval()
        with torch.no_grad():
            val_preds = model(X_va_dev)
            val_mse = loss_fn(val_preds, y_va_dev).item()
            val_rmse = val_mse ** 0.5
        val_rmses.append(val_rmse)

        # --- 3. Early stopping check ---
        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Reload the best weights before returning
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_rmse, best_state, train_rmses, val_rmses

def run_cv(
    name: str,
    X,
    y,
    folds,
    num_cols: list[str],
    binary_cols: list[str],
    cat_cols: list[str],
    hidden_dims: list[int],
    dropout: float,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
    batch_size: int = 128,
    max_epochs: int = 150,
    patience: int = 15,
    device: torch.device = torch.device("cpu"),
):
    print(f"\n=== Running 5-Fold CV: {name} | hidden={hidden_dims}, dropout={dropout} ===")
    fold_rmses = []
    fold0_artifacts = None

    for fold in range(len(folds)):
        train_loader, X_va_t, y_va_t, mean_log_y = perFoldPreprocessing(
            X, y, folds, fold, num_cols, binary_cols, cat_cols, batch_size=batch_size
        )

        model, best_rmse, best_state, train_rmses, val_rmses = train_one_fold(
            train_loader=train_loader,
            X_va_t=X_va_t,
            y_va_t=y_va_t,
            hidden_dims=hidden_dims,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            seed=42 + fold,
        )

        fold_rmses.append(best_rmse)
        print(f"  Fold {fold}: best val Log-RMSE = {best_rmse:.4f} (stopped at epoch {len(val_rmses)})")

        # Keep Fold 0's model and curves for plotting, INR spot-checks, and checkpointing
        if fold == 0:
            fold0_artifacts = {
                "model": model,
                "state_dict": best_state,
                "X_va_t": X_va_t,
                "y_va_t": y_va_t,
                "mean_log_y": mean_log_y,
                "train_rmses": train_rmses,
                "val_rmses": val_rmses,
                "val_rmse": best_rmse,
            }

    mean_rmse = float(np.mean(fold_rmses))
    std_rmse = float(np.std(fold_rmses))
    print(f"--> {name} Mean CV Log-RMSE: {mean_rmse:.4f} +/- {std_rmse:.4f}")
    return mean_rmse, std_rmse, fold0_artifacts

def save_learning_curve(train_rmses, val_rmses, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_rmses, label="Train Log-RMSE")
    ax.plot(val_rmses, label="Val Log-RMSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-RMSE")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def inspect_inr_predictions(model, X_va_t, y_va_t, mean_log_y: float, device: torch.device, n: int = 5) -> None:
    model.eval()
    with torch.no_grad():
        pred_log = model(X_va_t[:n].to(device)).cpu().squeeze(1)
    true_log = y_va_t[:n].squeeze(1)

    pred_inr = torch.exp(pred_log + mean_log_y)
    true_inr = torch.exp(true_log + mean_log_y)

    print("\nSample Validation Predictions (Fold 0):")
    for i in range(n):
        t_val, p_val = true_inr[i].item(), pred_inr[i].item()
        pct_err = abs(p_val - t_val) / t_val * 100
        print(f"  House {i+1}: Actual = Rs {t_val:>12,.0f} | Predicted = Rs {p_val:>12,.0f} | Error = {pct_err:5.1f}%")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Load, clean, and create shared 5-fold splits ONCE
    data = pd.read_csv(Path("data") / "merged_files.csv")
    X, y, binary_cols = cleanQuirks(data)
    folds = kFoldSplits(X)
    num_cols = ["Area", "No. of Bedrooms"]
    cat_cols = ["Location", "City"]

    # 2. Run Linear Regression baseline
    lin_mean, lin_std, lin_art = run_cv(
        name="Linear Baseline",
        X=X, y=y, folds=folds,
        num_cols=num_cols, binary_cols=binary_cols, cat_cols=cat_cols,
        hidden_dims=[], dropout=0.0, lr=1e-2, weight_decay=1e-3,
        device=device,
    )

    # 3. Run MLP
    mlp_mean, mlp_std, mlp_art = run_cv(
        name="MLP [128, 64]",
        X=X, y=y, folds=folds,
        num_cols=num_cols, binary_cols=binary_cols, cat_cols=cat_cols,
        hidden_dims=[128, 64], dropout=0.3, lr=5e-4, weight_decay=3e-2,
        device=device,
    )

    # 4. Save diagnostic plots & inspect Rupee predictions
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    save_learning_curve(lin_art["train_rmses"], lin_art["val_rmses"], "Linear Baseline (Fold 0)", out_dir / "linear_curve.png")
    save_learning_curve(mlp_art["train_rmses"], mlp_art["val_rmses"], "MLP [128, 64] (Fold 0)", out_dir / "mlp_curve.png")
    inspect_inr_predictions(mlp_art["model"], mlp_art["X_va_t"], mlp_art["y_va_t"], mlp_art["mean_log_y"], device)

    # 5. Save Fold 0 MLP checkpoint safely (CPU tensors + plain Python primitives)
    ckpt_path = out_dir / "mlp_fold0.pt"
    torch.save(
        {
            "model_state_dict": {k: v.cpu() for k, v in mlp_art["state_dict"].items()},
            "in_features": int(mlp_art["X_va_t"].shape[1]),
            "hidden_dims": [128, 64],
            "dropout": 0.3,
            "mean_log_y": float(mlp_art["mean_log_y"]),
            "val_log_rmse": float(mlp_art["val_rmse"]),
        },
        ckpt_path,
    )
    print(f"\nSaved checkpoint to {ckpt_path}")

