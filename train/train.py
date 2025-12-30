# =========================================================
# TRAIN FUNCTION: Physics-Guided PowerNet
# =========================================================
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from config.config_mosdac import *
from data.data_utils import (
    load_power,
    clean_and_engineer,
    add_ghi_clear,
    add_features,
    preprocess_data,
    scale_features
)
from models.power_net import PowerNet
from models.loss_functions import AsymSmoothL1_Physics


def train_powernet(
    site_name: str = SITE_NAME,
    save_dir: str = SAVE_DIR,
    train_path: str = TRAIN_PATH,
    val_path: str = VAL_PATH,
    test_path: str = TEST_PATH,
    feature_cols: list = FEATURE_COLS,
    hyperparams: dict = HYPERPARAMS,
):

    # =====================================================
    # 0️⃣ Setup
    # =====================================================
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 Training PowerNet for {site_name} on DEVICE: {DEVICE}")

    # =====================================================
    # 1️⃣ Load & Clean Data
    # =====================================================
    print("📥 Loading and cleaning data ...")
    df_train = load_power(train_path)
    df_val   = load_power(val_path)
    df_test  = load_power(test_path)

    df_train, df_val, df_test = map(
        clean_and_engineer, [df_train, df_val, df_test]
    )

    # =====================================================
    # 2️⃣ Clear-sky GHI (MUST COME FIRST)
    # =====================================================
    print("🌞 Computing clear-sky GHI ...")
    df_train = add_ghi_clear(df_train, site)
    df_val   = add_ghi_clear(df_val, site)
    df_test  = add_ghi_clear(df_test, site)

    # Sanity check
    assert "ghi_clear" in df_train.columns, "ghi_clear missing!"

    # =====================================================
    # 3️⃣ Feature Engineering (uses ghi_clear)
    # =====================================================
    print("⚙️ Adding engineered features ...")
    df_train, df_val, df_test = map(
        add_features, [df_train, df_val, df_test]
    )

    # =====================================================
    # 4️⃣ Target Construction (PHYSICS FIRST)
    # =====================================================
    print("📊 Computing physics-based target (y_norm) ...")
    df_train, df_val, df_test = preprocess_data(
        df_train, df_val, df_test, save_dir
    )

    # =====================================================
    # 5️⃣ Feature Scaling
    # =====================================================
    print("📏 Scaling input features ...")
    x_train, x_val, _ = scale_features(
        df_train, df_val, df_test, feature_cols, save_dir
    )

    y_train = df_train["y_norm"].values.reshape(-1, 1)
    y_val   = df_val["y_norm"].values.reshape(-1, 1)

    # =====================================================
    # 6️⃣ Torch Tensor Conversion
    # =====================================================
    x_train_t = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
    x_val_t   = torch.tensor(x_val, dtype=torch.float32).to(DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    y_val_t   = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)

    # For physics-aware loss (night masking / weighting)
    ghi_train = torch.tensor(df_train["ghi_clear"].values, dtype=torch.float32).to(DEVICE)
    ghi_val   = torch.tensor(df_val["ghi_clear"].values, dtype=torch.float32).to(DEVICE)

    # =====================================================
    # 7️⃣ Model, Loss, Optimizer
    # =====================================================
    print("🧠 Initializing model and optimizer ...")

    model = PowerNet(
        input_dim=len(feature_cols),
        hidden=hyperparams["hidden"],
        drop=hyperparams["dropout"]
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"🧮 Trainable parameters: {total_params:,}")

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

    # =====================================================
    # 8️⃣ Training Loop
    # =====================================================
    print(f"📈 Starting training ({hyperparams['epochs']} epochs) ...")

    best_val = float("inf")
    wait = 0
    train_losses, val_losses = [], []

    for epoch in range(hyperparams["epochs"]):

        # ---- Train ----
        model.train()
        optimizer.zero_grad()

        pred_train = model(x_train_t)
        loss_train = criterion(pred_train, y_train_t, ghi_train)
        loss_train.backward()
        optimizer.step()

        # ---- Validate ----
        model.eval()
        with torch.no_grad():
            pred_val = model(x_val_t)
            loss_val = criterion(pred_val, y_val_t, ghi_val)

        train_losses.append(loss_train.item())
        val_losses.append(loss_val.item())
        scheduler.step()

        # ---- Early stopping ----
        if loss_val < best_val:
            best_val = loss_val
            torch.save(
                model.state_dict(),
                os.path.join(save_dir, "best_powernet.pt")
            )
            wait = 0
        else:
            wait += 1
            if wait > hyperparams["patience"]:
                print(f"⏹ Early stopping at epoch {epoch+1}")
                break

        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch+1:03d} | "
                f"Train={loss_train.item():.5f} | "
                f"Val={loss_val.item():.5f}"
            )

    print("✅ Training complete!")

    # =====================================================
    # 9️⃣ Plot Loss Curve
    # =====================================================
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"PowerNet – {site_name}")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_loss.png"), dpi=300)
    plt.close()

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val,
        "save_dir": save_dir,
    }
