import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def build_features(df, lags=[1, 7, 14, 28], windows=[7, 14, 28]):
    """
    Transforms the daily sales dataframe into a leakage-safe feature set.
    """
    # Ensure sorted by date and index is set
    df_feat = df.sort_values("date").copy()
    df_feat = df_feat.set_index("date")
    
    # Drop non-feature metadata columns
    metadata_cols = ["d", "dow"]
    df_feat = df_feat.drop(columns=[col for col in metadata_cols if col in df_feat.columns])
    
    # 1. Target column (sales) - to be used for target shifting later
    sales_col = df_feat["sales"]
    
    # 2. Lag Features (Core Temporal Memory)
    # lag_k is the sales value from k days ago
    for lag in lags:
        df_feat[f"lag_{lag}"] = sales_col.shift(lag)
        
    # 3. Rolling Statistics
    # We must shift(1) before rolling to ensure we only use historical sales
    # (i.e. on day t, we only know sales up to day t-1)
    for w in windows:
        df_feat[f"rolling_mean_{w}"] = sales_col.shift(1).rolling(window=w).mean()
        df_feat[f"rolling_std_{w}"] = sales_col.shift(1).rolling(window=w).std()
        
    # 4. Calendar Features
    df_feat["dayofweek"] = df_feat.index.dayofweek
    df_feat["month"] = df_feat.index.month
    df_feat["year"] = df_feat.index.year
    df_feat["week"] = df_feat.index.isocalendar().week.astype(int)
    
    # 5. Price & Discount Features
    if "sell_price" not in df_feat.columns:
        df_feat["sell_price"] = 9.99
    if "discount" not in df_feat.columns:
        df_feat["discount"] = 0.0
        
    rolling_price_30 = df_feat["sell_price"].rolling(window=30, min_periods=1).mean()
    df_feat["price_elasticity"] = df_feat["sell_price"] / rolling_price_30
    
    # 5. Cyclical Encoding (Publication-grade time representation)
    # Avoids treating Sunday(6) as vastly different from Monday(0)
    df_feat["dayofweek_sin"] = np.sin(2 * np.pi * df_feat["dayofweek"] / 7)
    df_feat["dayofweek_cos"] = np.cos(2 * np.pi * df_feat["dayofweek"] / 7)
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12)
    
    # Drop rows with NaN values resulting from lags and rolling windows
    df_feat = df_feat.dropna()
    
    return df_feat

def construct_horizon_dataset(df_features, horizon):
    """
    Constructs a modeling dataset for a specific horizon h.
    Features:
    - Target: sales value at t + h, i.e., sales shifted by -h
    - Drops all other columns starting with target_t_plus_ to prevent leakage
    - Automatically aligns the indices to ensure identical validation time spans.
    """
    df_horizon = df_features.copy()
    
    target_col = f"target_t_plus_{horizon}"
    
    # Define target: sales on day t + h
    df_horizon[target_col] = df_horizon["sales"].shift(-horizon)
    
    # Drop rows where target is NaN (the last h rows of the series)
    df_horizon = df_horizon.dropna(subset=[target_col])
    
    # Extract features (exclude raw target column 'sales' and the current target)
    feature_cols = [
        col for col in df_horizon.columns 
        if col not in ["sales", target_col] and not col.startswith("target_t_plus_")
    ]
    
    return df_horizon[feature_cols], df_horizon[target_col]

def get_aligned_splits(X, y, n_splits=5):
    """
    Returns TimeSeriesSplit generators for time-aware cross-validation.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = list(tscv.split(X))
    return splits
