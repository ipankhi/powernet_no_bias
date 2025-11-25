# =========================================================
# CONFIG FILE: MOSDAC Physics-Guided EnhancedPowerNet Setup
# =========================================================

import os
import torch

# === Site Information ===
SITE_NAME = "Arinsun_RUMS"

# === Directory Paths ===
BASE_DIR = "/mnt/DATA1/pankhi/forecast/DATA"
SAVE_PATH = "/mnt/DATA1/pankhi/forecast/enhanced_power_net/results"
SPLIT_DIR = f"{BASE_DIR}/splits_mosdac/{SITE_NAME}"
SAVE_DIR  = f"{SAVE_PATH}/{SITE_NAME}_enhanced_powernet_v4"

os.makedirs(SAVE_DIR, exist_ok=True)

# === File Paths ===
TRAIN_PATH = f"{SPLIT_DIR}/{SITE_NAME}_train.csv"
VAL_PATH   = f"{SPLIT_DIR}/{SITE_NAME}_val.csv"
TEST_PATH  = f"{SPLIT_DIR}/{SITE_NAME}_test.csv"

# === Feature List ===
FEATURE_COLS = [
    "ghi", "log_GHI", "GHI_sq", "GHI_cubed",
    "zenith", "cos_zenith", "GHI_cosZ",
    "hour_sin", "hour_cos", "forecast_bias_z"
]

# === Hyperparameters ===
HYPERPARAMS = {
    "hidden": 512,
    "dropout": 0.18,
    "lr": 1e-6,
    "weight_decay": 5e-5,
    "epochs": 1000,
    "patience": 100,
    "scheduler_T0": 100,
    "scheduler_eta_min": 1e-5
}

DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"