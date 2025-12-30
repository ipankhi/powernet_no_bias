# =========================================================
# CONFIG FILE: MOSDAC Physics-Guided EnhancedPowerNet Setup
# =========================================================

import os
import torch

# === Site Information ===
SITE_NAME = "Arinsun_RUMS"

# === Directory Paths ===
BASE_DIR = "/mnt/DATA1/pankhi/forecast/DATA"
SAVE_PATH = "/mnt/DATA1/pankhi/forecast/power_net_no_bias/results"
SPLIT_DIR = f"{BASE_DIR}/splits_mosdac/{SITE_NAME}"
SAVE_DIR  = f"{SAVE_PATH}/{SITE_NAME}power_net_no_bias"

os.makedirs(SAVE_DIR, exist_ok=True)

# === File Paths ===
TRAIN_PATH = f"{SPLIT_DIR}/{SITE_NAME}_train.csv"
VAL_PATH   = f"{SPLIT_DIR}/{SITE_NAME}_val.csv"
TEST_PATH  = f"{SPLIT_DIR}/{SITE_NAME}_test.csv"

# === Feature List ===
FEATURE_COLS = [
    # --- irradiance & geometry ---
    "ghi",
    "zenith",
    "cos_zenith",

    # --- derived irradiance features ---
    "log_GHI",
    "GHI_sq",
    "GHI_cosZ",

    # --- clear-sky physics ---
    "CSI",          # ghi / ghi_clear  (VERY IMPORTANT)

    # --- time encoding ---
    "hour_sin",
    "hour_cos",

    # --- meteorology (optional but useful) ---
    "t2m"
]


site = {
    "latitude": 19.0760,
    "longitude": 72.8777,
    "timezone": "Asia/Kolkata"
}


# === Hyperparameters ===
HYPERPARAMS = {
    "hidden": 512,
    "dropout": 0.18,
    "lr": 1e-9,
    "weight_decay": 5e-5,
    "epochs": 6000,
    "patience": 1000,
    "scheduler_T0": 100,
    "scheduler_eta_min": 1e-5
}

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"