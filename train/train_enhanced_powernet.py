# =========================================================
# TRAIN FUNCTION: Physics-Guided EnhancedPowerNet_v4
# =========================================================
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from config.config_mosdac import *
from data.data_utils import (
    load_power,
    clean_and_engineer,
    add_features,
    preprocess_data,
    scale_features
)
from models.enhanced_powernet_v4 import EnhancedPowerNet_v4
from models.loss_functions import AsymSmoothL1_Physics


def train_enhanced_powernet(
    site_name: str = SITE_NAME,
    save_dir: str = SAVE_DIR,
    train_path: str = TRAIN_PATH,
    val_path: str = VAL_PATH,
    test_path: str = TEST_PATH,
    feature_cols: list = FEATURE_COLS,
    hyperparams: dict = HYPERPARAMS,
):
    """
    Train the Physics-Guided EnhancedPowerNet_v4 model.

    Pipeline:
        1. Load raw CSVs
        2. Clean and feature-engineer data
        3. Normalize bias, GHI, and compute y_rel
        4. Scale input features
        5. Train model with physics-guided loss
        6. Save model, loss curves, and normalization stats
    """

    # === 0. Setup ===
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 Training EnhancedPowerNet_v4 for {site_name} on DEVICE: {DEVICE}")

    # === 1. Load & Clean Data ===
    print("📥 Loading and cleaning data ...")
    df_train, df_val, df_test = map(load_power, [train_path, val_path, test_path])
    df_train, df_val, df_test = map(clean_and_engineer, [df_train, df_val, df_test])

    # === 2. Feature Engineering ===
    print("⚙️ Adding engineered features ...")
    df_train, df_val, df_test = map(add_features, [df_train, df_val, df_test])

    # === 3. Bias Normalization + Target (y_rel) Computation ===
    print("📊 Computing normalized bias & target (y_rel) ...")
    df_train, df_val, df_test = preprocess_data(df_train, df_val, df_test, save_dir)

    # === 4. Feature Scaling ===
    print("📏 Scaling features ...")
    x_train, x_val, _ = scale_features(df_train, df_val, df_test, feature_cols, save_dir)
    y_train, y_val = df_train["y_rel"].values.reshape(-1, 1), df_val["y_rel"].values.reshape(-1, 1)

    # === 5. Torch Tensor Conversion ===
    x_train_t = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
    x_val_t   = torch.tensor(x_val, dtype=torch.float32).to(DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    y_val_t   = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)
    ghi_train = torch.tensor(df_train["ghi"].values, dtype=torch.float32).to(DEVICE)
    ghi_val   = torch.tensor(df_val["ghi"].values, dtype=torch.float32).to(DEVICE)

    # === 6. Model, Loss, Optimizer, Scheduler ===
    print("🧠 Initializing model and optimizer ...")
    model = EnhancedPowerNet_v4(len(feature_cols),
                                hidden=hyperparams["hidden"],
                                drop=hyperparams["dropout"]).to(DEVICE)
    # ---- Parameter Count ----
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"🧮 Model Parameters:")
    print(f"   • Total parameters      : {total_params:,}")
    print(f"   • Trainable parameters  : {trainable_params:,}")

    criterion = AsymSmoothL1_Physics()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparams["lr"],
        weight_decay=hyperparams["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=hyperparams["scheduler_T0"],
        eta_min=hyperparams["scheduler_eta_min"]
    )

    # === 7. Training Loop ===
    print(f"📈 Starting training ({hyperparams['epochs']} epochs, patience={hyperparams['patience']}) ...")
    best_val, wait = float("inf"), 0
    train_losses, val_losses = [], []

    for epoch in range(hyperparams["epochs"]):
        # ---- Training ----
        model.train()
        optimizer.zero_grad()
        pred_train = model(x_train_t)
        loss_train = criterion(pred_train, y_train_t, ghi_train)
        loss_train.backward()
        optimizer.step()

        # ---- Validation ----
        model.eval()
        with torch.no_grad():
            pred_val = model(x_val_t)
            loss_val = criterion(pred_val, y_val_t, ghi_val)

        train_losses.append(loss_train.item())
        val_losses.append(loss_val.item())
        scheduler.step()

        # ---- Best model checkpoint ----
        if loss_val < best_val:
            best_val = loss_val
            torch.save(model.state_dict(), os.path.join(save_dir, "best_ghi_correction.pt"))
            wait = 0
        else:
            wait += 1
            if wait > hyperparams["patience"]:
                print(f"⏹ Early stopping at epoch {epoch+1}")
                break

        # ---- Logging ----
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d} | Train={loss_train.item():.6f} | Val={loss_val.item():.6f}")

    print("✅ Training complete!")

    # === 8. Plot Loss Curve ===
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train", color="royalblue")
    plt.plot(val_losses, label="Validation", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Physics-Guided Loss")
    plt.title(f"EnhancedPowerNet_v4 ({site_name})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_loss.png"), dpi=300)
    plt.close()

    print(f"📊 Model & loss curve saved to: {save_dir}")

    # === 9. Return Results ===
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val,
        "save_dir": save_dir
    }


# =========================================================
# MAIN ENTRY POINT
# =========================================================
if __name__ == "__main__":
    results = train_enhanced_powernet()
    print("\n🏁 Training Summary:")
    print(f"Best Validation Loss: {results['best_val_loss']:.6f}")
    print(f"Results saved in: {results['save_dir']}")
