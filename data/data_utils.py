# =========================================================
# DATA UTILS: Load, Clean, Feature Engineering & Scaling
# =========================================================
import pandas as pd, numpy as np
from sklearn.preprocessing import RobustScaler
from joblib import dump
import os

# ---------- 1️⃣ Load CSV ----------
def load_power(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    time_col = next((c for c in df.columns if "timestamp" in c or "time" in c), df.columns[0])
    ghi_col = next((c for c in df.columns if "ghi" in c.lower()), None)
    power_col = next((c for c in df.columns if "actual" in c.lower() or "power" in c.lower()), None)
    zenith_col = next((c for c in df.columns if "zenith" == c.lower()), None)
    cos_col = next((c for c in df.columns if "cos_zenith" == c.lower()), None)
    forecast_col = next((c for c in df.columns if "intradayforecast" in c.lower()), None)

    if not all([time_col, ghi_col, power_col, zenith_col, cos_col]):
        raise ValueError(f"❌ Missing key columns in {csv_path}")

    rename_dict = {
        time_col: "Timestamp",
        ghi_col: "ghi",
        power_col: "Actual",
        zenith_col: "zenith",
        cos_col: "cos_zenith"
    }
    if forecast_col:
        rename_dict[forecast_col] = "intradayforecast"

    df.rename(columns=rename_dict, inplace=True)
    return df


# ---------- 2️⃣ Clean Basic Inputs ----------
def clean_and_engineer(df):
    df.loc[df["ghi"] < 50, "ghi"] = 50
    df.loc[df["Actual"] < 0, "Actual"] = 0
    df.interpolate(inplace=True)

    if "intradayforecast" not in df.columns:
        df["intradayforecast"] = df["Actual"].rolling(4, min_periods=1).mean()
    df["forecast_bias"] = df["Actual"] - df["intradayforecast"]
    return df


# ---------- 3️⃣ Feature Engineering ----------
def add_features(df):
    df["log_GHI"] = np.log1p(df["ghi"])
    df["GHI_sq"] = df["ghi"] ** 2
    df["GHI_cubed"] = df["ghi"] ** 3
    df["GHI_cosZ"] = df["ghi"] * df["cos_zenith"]
    ts = pd.to_datetime(df["Timestamp"])
    df["hour"] = ts.dt.hour + ts.dt.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


# ---------- 4️⃣ Feature Scaling ----------
def scale_features(df_train, df_val, df_test, feature_cols, save_dir):
    scaler = RobustScaler()
    x_train = scaler.fit_transform(df_train[feature_cols])
    x_val   = scaler.transform(df_val[feature_cols])
    x_test  = scaler.transform(df_test[feature_cols])
    dump({"scaler_x": scaler}, os.path.join(save_dir, "scaler_x.pkl"))
    return x_train, x_val, x_test


# ---------- 5️⃣ Preprocess Data: Bias Normalization + Target ----------
def preprocess_data(df_train, df_val, df_test, save_dir):
    """
    Compute forecast bias normalization, relative target (y_rel),
    and save normalization constants for inference.
    """

    # === Forecast bias normalization ===
    for df in [df_train, df_val, df_test]:
        if "intradayforecast" not in df.columns:
            df["intradayforecast"] = df["Actual"].rolling(4, min_periods=1).mean()
        df["forecast_bias"] = df["Actual"] - df["intradayforecast"]

    bias_mean, bias_std = df_train["forecast_bias"].mean(), df_train["forecast_bias"].std()
    for df in [df_train, df_val, df_test]:
        df["forecast_bias_z"] = (df["forecast_bias"] - bias_mean) / (bias_std + 1e-6)

    print(f"✅ Forecast bias normalized: mean={bias_mean:.3f}, std={bias_std:.3f}")

    # === Compute normalization constants (from train) ===
    P_mean, P_std = df_train["Actual"].mean(), df_train["Actual"].std()
    GHI_mean, GHI_std = df_train["ghi"].mean(), df_train["ghi"].std()

    # === Compute relative target y_rel ===
    for df in [df_train, df_val, df_test]:
        df["ghi_norm"] = (df["ghi"] - GHI_mean) / (GHI_std + 1e-6)
        df["power_norm"] = (df["Actual"] - P_mean) / (P_std + 1e-6)
        df["y_rel"] = (df["power_norm"] / df["ghi_norm"]) - 1
        df["y_rel"] = df["y_rel"].clip(-0.5, 1.0)

    # === Save normalization constants ===
    np.save(
        os.path.join(save_dir, "power_ghi_mean_std.npy"),
        np.array([P_mean, P_std, GHI_mean, GHI_std, bias_mean, bias_std])
    )

    print(f"📦 Saved normalization constants to: {os.path.join(save_dir, 'power_ghi_mean_std.npy')}")

    return df_train, df_val, df_test
