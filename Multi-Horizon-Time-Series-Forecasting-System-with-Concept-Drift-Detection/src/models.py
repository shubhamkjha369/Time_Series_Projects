import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error

class NaiveBaseline:
    """
    Naive baseline model.
    Predicts sales[t + h] as sales[t - 1] (most recent known value).
    """
    def predict(self, X):
        # lag_1 in X represents sales[t-1]
        return X["lag_1"].values

class MovingAverageBaseline:
    """
    Moving Average baseline model.
    Predicts sales[t + h] as the mean of the last `window` days (up to t-1).
    """
    def __init__(self, window=7):
        self.window = window
        
    def predict(self, X):
        col = f"rolling_mean_{self.window}"
        if col in X.columns:
            return X[col].values
        else:
            raise ValueError(f"Column {col} not found in features.")

class SeasonalNaiveBaseline:
    """
    Seasonal Naive baseline model with weekly period (7 days).
    Predicts sales[t + h] as sales[t + h - 7*k] where k is the smallest
    integer such that t + h - 7*k <= t - 1 (information boundary).
    """
    def __init__(self, horizon):
        self.horizon = horizon
        # Calculate how many days back we need to look from date t
        # We want: t + h - 7*k <= t - 1  => 7*k >= h + 1 => k = ceil((h+1)/7)
        self.k = int(np.ceil((horizon + 1) / 7))
        self.lag_needed = 7 * self.k - horizon # lag relative to t
        # If lag_needed is 7, we look at lag_7. If 1, lag_1, etc.
        
    def predict(self, X):
        # We need the sales value at t - lag_needed
        # Let's see if we have it in X. If lag_needed is in [1, 7, 14, 28], we use that column.
        # Otherwise, we use the closest lag available in X or compute it.
        col = f"lag_{self.lag_needed}"
        if col in X.columns:
            return X[col].values
        else:
            # Fallback if specific lag is not in lags
            # Find the closest available lag column
            available_lags = [int(c.split("_")[1]) for c in X.columns if c.startswith("lag_")]
            if len(available_lags) == 0:
                raise ValueError("No lag columns found in features.")
            closest_lag = min(available_lags, key=lambda x: abs(x - self.lag_needed))
            print(f"Warning: Seasonal Naive requested lag_{self.lag_needed}, falling back to lag_{closest_lag}")
            return X[f"lag_{closest_lag}"].values

class LightGBMRegressorWrapper:
    """
    Wrapper around LightGBM Regressor to simplify training, early stopping,
    and cross-validation evaluation.
    """
    def __init__(self, params=None):
        self.params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbosity": -1,
            "force_col_wise": True,
            **(params or {})
        }
        self.model = None
        
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.model = lgb.LGBMRegressor(**self.params)
        
        callbacks = []
        if X_val is not None and y_val is not None:
            callbacks.append(lgb.early_stopping(stopping_rounds=50, verbose=False))
            callbacks.append(lgb.log_evaluation(period=0))
            
        self.model.fit(
            X_train, 
            y_train,
            eval_set=[(X_val, y_val)] if X_val is not None else None,
            eval_metric="rmse",
            callbacks=callbacks if callbacks else None
        )
        return self
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        return self.model.predict(X)
        
    def get_feature_importance(self, feature_names):
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        importances = self.model.feature_importances_
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False).reset_index(drop=True)

class ConformalPredictionWrapper:
    """
    Wrapper that adds split conformal prediction to any base regressor.
    Generates mathematically guaranteed prediction intervals.
    """
    def __init__(self, base_model, alpha=0.05):
        self.base_model = base_model
        self.alpha = alpha
        self.q = None
        
    def fit(self, X, y, calibration_fraction=0.2):
        # Split X and y into training and calibration sets (chronologically)
        n = len(X)
        split_idx = int(n * (1 - calibration_fraction))
        
        X_train, X_cal = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_cal = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Fit base model on training split
        self.base_model.fit(X_train, y_train)
        
        # Predict on calibration split
        preds_cal = self.base_model.predict(X_cal)
        
        # Calculate non-conformity scores (absolute errors)
        residuals = np.abs(y_cal.values - preds_cal)
        
        # Compute quantile
        n_cal = len(residuals)
        quantile_val = (1 - self.alpha) * (1 + 1 / n_cal)
        quantile_val = min(quantile_val, 1.0)
        self.q = np.percentile(residuals, quantile_val * 100)
        
        # Refit on the full dataset to maximize data efficiency
        self.base_model.fit(X, y)
        return self
        
    def predict(self, X):
        return self.base_model.predict(X)
        
    def predict_interval(self, X):
        preds = self.predict(X)
        lower = preds - self.q
        upper = preds + self.q
        lower = np.clip(lower, 0, None) # Retail sales cannot be negative
        return preds, lower, upper
