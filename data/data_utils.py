# =========================================================
# DATA UTILS: Load, Clean, Feature Engineering & Scaling
# =========================================================
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from joblib import dump
import pvlib
from config.config_mosdac import site   # <-- uses your site dict


# =========================================================
# 1️⃣ Load CSV
# =========================================================
def load_power(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    time_col = next((c for c in df.columns if "timestamp" in c or "time" in c), df.columns[0])
    ghi_col = next((c for c in df.columns if "ghi" in c.lower()), None)
    power_col = next((c for c in df.columns if "actual" in c.lower() or "power" in c.lower()), None)
    zenith_col = next((c for c in df.columns if c.lower() == "zenith"), None)
    cos_col = next((c for c in df.columns if c.lower() == "cos_zenith"), None)

    if not all([time_col, ghi_col, power_col, zenith_col, cos_col]):
        raise ValueError(f"❌ Missing required columns in {csv_path}")

    df.rename(
        columns={
            time_col: "Timestamp",
            ghi_col: "ghi",
            power_col: "Actual",
            zenith_col: "zenith",
            cos_col: "cos_zenith",
        },
        inplace=True,
    )
    return df


# =========================================================
# 2️⃣ Clean Raw Inputs
# =========================================================
def clean_and_engineer(df):
    df.loc[df["ghi"] < 0, "ghi"] = 0
    df.loc[df["Actual"] < 0, "Actual"] = 0
    df.interpolate(inplace=True)
    return df


# =========================================================
# 3️⃣ Clear-Sky GHI (pvlib)
# =========================================================
def add_ghi_clear(df, site, time_col="Timestamp"):
    """
    Compute clear-sky GHI using pvlib (pandas >=2.x safe)
    """
    # 🔴 CRITICAL FIX: use DatetimeIndex, not Series
    times = pd.to_datetime(df[time_col].values)

    if times.tz is None:
        times = times.tz_localize(site["timezone"])
    else:
        times = times.tz_convert(site["timezone"])

    location = pvlib.location.Location(
        latitude=site["latitude"],
        longitude=site["longitude"],
        tz=site["timezone"],
    )

    cs = location.get_clearsky(times, model="ineichen")

    df["ghi_clear"] = cs["ghi"].values
    return df



# =========================================================
# 4️⃣ Feature Engineering (USES ghi_clear)
# =========================================================
def add_features(df):
    # Irradiance features
    df["log_GHI"] = np.log1p(df["ghi"])
    df["GHI_sq"] = df["ghi"] ** 2
    df["GHI_cosZ"] = df["ghi"] * df["cos_zenith"]

    # Clear-sky index (KEY FEATURE)
    df["CSI"] = df["ghi"] / (df["ghi_clear"] + 1e-6)
    df["CSI"] = df["CSI"].clip(0.0, 1.2)

    # Time encoding
    ts = pd.to_datetime(df["Timestamp"])
    df["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Temperature (optional)
    if "t2m" in df.columns:
        df["t2m"] = df["t2m"].astype(float)

    return df


# =========================================================
# 5️⃣ Target Construction (PHYSICS-FIRST)
# =========================================================
def preprocess_data(df_train, df_val, df_test, save_dir):

    # --- night masking ---
    for df in [df_train, df_val, df_test]:
        df.loc[df["ghi_clear"] < 50, "ghi_clear"] = 0.0
        df.loc[df["ghi_clear"] < 50, "Actual"] = 0.0

    # --- physics-based target ---
    for df in [df_train, df_val, df_test]:
        df["y"] = df["Actual"] / (df["ghi_clear"] + 1e-6)
        df["y"] = df["y"].clip(0.0, 1.2)

    # --- normalize target ---
    y_mean = df_train["y"].mean()
    y_std = df_train["y"].std()

    for df in [df_train, df_val, df_test]:
        df["y_norm"] = (df["y"] - y_mean) / (y_std + 1e-6)

    np.save(
        os.path.join(save_dir, "target_norm.npy"),
        np.array([y_mean, y_std]),
    )

    print("✅ Target preprocessing complete (clear-sky normalized).")
    return df_train, df_val, df_test


# =========================================================
# 6️⃣ Feature Scaling
# =========================================================
def scale_features(df_train, df_val, df_test, feature_cols, save_dir):
    scaler = RobustScaler()

    x_train = scaler.fit_transform(df_train[feature_cols])
    x_val = scaler.transform(df_val[feature_cols])
    x_test = scaler.transform(df_test[feature_cols])

    dump({"scaler_x": scaler}, os.path.join(save_dir, "scaler_x.pkl"))
    return x_train, x_val, x_test
