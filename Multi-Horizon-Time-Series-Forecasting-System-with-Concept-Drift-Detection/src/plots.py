import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from config.paths import IMAGES_DIR

# Establish a consistent, premium design theme (sleek dark/light hybrid palette)
THEME_COLORS = {
    "primary": "#2D3250",      # Deep Slate Blue
    "secondary": "#424769",    # Steel Blue
    "accent": "#F6B17A",       # Warm Peach/Orange
    "neutral_dark": "#1A1A1A", # Warm Black
    "neutral_light": "#F9F9FB",# Off-white
    "success": "#70AF85",      # Sage Green
    "warning": "#E1A15C",      # Dark Amber
    "danger": "#C84B31"        # Rust Red
}

def apply_premium_style():
    """
    Applies custom styling parameters for publication-grade matplotlib figures.
    """
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = THEME_COLORS["neutral_light"]
    plt.rcParams["axes.edgecolor"] = "#E0E0E0"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#EBEBEB"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Inter", "Roboto", "Helvetica", "Arial"]
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 11

def save_and_close(filename, dpi=150):
    """
    Saves the current figure to the assets/images directory and closes it.
    """
    if IMAGES_DIR:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        path = IMAGES_DIR / filename
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"Saved visualization to {path.resolve()}")
    plt.show()
    plt.close()

def plot_time_series(df, date_col, sales_col, filename="raw_sales.png"):
    """
    Plots the raw time series with a rolling average overlay.
    """
    apply_premium_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    
    df_sorted = df.sort_values(date_col)
    
    ax.plot(
        df_sorted[date_col], 
        df_sorted[sales_col], 
        color=THEME_COLORS["secondary"], 
        alpha=0.3, 
        label="Daily Sales"
    )
    
    # Add rolling 30-day mean for trend visualization
    rolling_30 = df_sorted[sales_col].rolling(window=30, center=True).mean()
    ax.plot(
        df_sorted[date_col], 
        rolling_30, 
        color=THEME_COLORS["accent"], 
        linewidth=2.5, 
        label="30-Day Moving Average"
    )
    
    ax.set_title("Aggregated Daily Sales Volume Over Time", pad=15)
    ax.set_xlabel("Timeline")
    ax.set_ylabel("Units Sold")
    ax.legend(frameon=True, facecolor="white", edgecolor="none")
    
    save_and_close(filename)

def plot_weekly_seasonality(df, date_col, sales_col, filename="weekly_seasonality.png"):
    """
    Boxplot showing sales distribution by day of week.
    """
    apply_premium_style()
    df_copy = df.copy()
    df_copy["Day of Week"] = df_copy[date_col].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=df_copy, 
        x="Day of Week", 
        y=sales_col, 
        order=order, 
        ax=ax,
        palette="Blues_d",
        linewidth=1.2,
        fliersize=3
    )
    
    ax.set_title("Weekly Demand Seasonality Analysis", pad=15)
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Units Sold")
    plt.xticks(rotation=15)
    
    save_and_close(filename)

def plot_decomposition(res, filename="stl_decomposition.png"):
    """
    Plots the components from a statsmodels decomposition result.
    """
    apply_premium_style()
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    components = [
        ("Observed", res.observed),
        ("Trend Component", res.trend),
        ("Seasonal Component (7-Day)", res.seasonal),
        ("Resid Component", res.resid)
    ]
    
    for i, (title, comp) in enumerate(components):
        axes[i].plot(comp.index, comp.values, color=THEME_COLORS["primary"] if i != 2 else THEME_COLORS["accent"], alpha=0.9)
        axes[i].set_ylabel(title, fontsize=11)
        axes[i].axhline(0, color="gray", linestyle="--", linewidth=0.8)
        
    axes[0].set_title("Time Series Decomposition via STL (LOESS)", pad=15)
    axes[3].set_xlabel("Date")
    
    save_and_close(filename)

def plot_forecast_vs_actual(y_true, y_pred, dates, horizon, filename=None):
    """
    Plots forecasts against actual ground truth values for a specific horizon.
    """
    apply_premium_style()
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.plot(dates, y_true, label="Ground Truth Actuals", color=THEME_COLORS["primary"], linewidth=2)
    ax.plot(dates, y_pred, label="Model Forecast", color=THEME_COLORS["accent"], linestyle="--", linewidth=2)
    
    ax.set_title(f"Forecast vs Actual (Horizon t+{horizon})", pad=15)
    ax.set_xlabel("Timeline")
    ax.set_ylabel("Units Sold")
    ax.legend(frameon=True, facecolor="white")
    
    if filename is None:
        filename = f"forecast_vs_actual_h{horizon}.png"
    save_and_close(filename)

def plot_residual_diagnostics(residuals, filename="residual_diagnostics.png"):
    """
    Creates a grid of residual diagnostic plots (histogram + KDE, and ACF).
    """
    apply_premium_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Histogram + KDE
    sns.histplot(residuals, kde=True, ax=axes[0], color=THEME_COLORS["secondary"], bins=30)
    axes[0].set_title("Residuals Error Distribution")
    axes[0].set_xlabel("Forecasting Error")
    
    # 2. ACF Plot
    plot_acf(residuals, ax=axes[1], lags=30, color=THEME_COLORS["primary"], vlines_kwargs={"colors": THEME_COLORS["secondary"]})
    axes[1].set_title("Autocorrelation of Residuals (ACF)")
    axes[1].set_xlabel("Lag Count")
    
    plt.suptitle("Statistical Residual Diagnostics", y=1.02, fontsize=16)
    save_and_close(filename)

def plot_model_comparison(performance_df, filename="model_comparison.png"):
    """
    Plots RMSE across different horizons for LightGBM, PyTorch TFT, and Baselines.
    """
    apply_premium_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    horizons = performance_df["horizon"]
    
    ax.plot(horizons, performance_df["naive_rmse"], marker="o", label="Naive Baseline", color=THEME_COLORS["neutral_dark"], linestyle=":")
    ax.plot(horizons, performance_df["ma_rmse"], marker="^", label="Moving Average", color=THEME_COLORS["secondary"], linestyle="--")
    if "snaive_rmse" in performance_df.columns:
        ax.plot(horizons, performance_df["snaive_rmse"], marker="s", label="Seasonal Naive", color=THEME_COLORS["success"], linestyle="-.")
    ax.plot(horizons, performance_df["mean_rmse"], marker="D", label="LightGBM ML Model", color=THEME_COLORS["accent"], linewidth=2.5)
    if "pytorch_rmse" in performance_df.columns:
        ax.plot(horizons, performance_df["pytorch_rmse"], marker="x", label="PyTorch TFT (XPU)", color=THEME_COLORS["danger"], linewidth=2.5, linestyle="-")
    
    ax.set_title("Forecasting Error (RMSE) Comparison Across Horizons", pad=15)
    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("RMSE (Lower is Better)")
    ax.set_xticks(horizons)
    ax.legend(frameon=True, facecolor="white")
    
    save_and_close(filename)

def plot_drift_monitoring(drift_results, filename="concept_drift_monitor.png"):
    """
    Plots feature PSI and KS p-value over time to visualize drift events.
    """
    apply_premium_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Find PSI columns
    psi_cols = [c for c in drift_results.columns if c.startswith("psi_")]
    
    # Plot PSI
    for col in psi_cols:
        lbl = col.replace("psi_", "")
        ax1.plot(drift_results["date"], drift_results[col], marker="o", label=lbl, alpha=0.8)
        
    ax1.axhline(0.1, color=THEME_COLORS["warning"], linestyle="--", alpha=0.7, label="Moderate Drift Threshold (0.1)")
    ax1.axhline(0.25, color=THEME_COLORS["danger"], linestyle="-.", alpha=0.7, label="Critical Drift Threshold (0.25)")
    ax1.set_title("Input Feature Drift Monitoring (Population Stability Index)", pad=10)
    ax1.set_ylabel("PSI Score")
    ax1.legend(frameon=True, facecolor="white", loc="upper left")
    
    # Plot KS Test p-values for Residuals/Target
    if "ks_p_value" in drift_results.columns:
        ax2.plot(drift_results["date"], drift_results["ks_p_value"], color=THEME_COLORS["primary"], marker="s", label="KS p-value")
        ax2.axhline(0.05, color=THEME_COLORS["danger"], linestyle="--", label="Significance Threshold (0.05)")
        ax2.set_title("Forecasting Residual Drift (KS Test Significance)", pad=10)
        ax2.set_ylabel("p-value")
        ax2.set_yscale("log")
        ax2.invert_yaxis() # Small p-values are at the bottom, so invert to put drift signals at top
        ax2.legend(frameon=True, facecolor="white", loc="lower left")
        
    ax2.set_xlabel("Monitoring Timeline")
    plt.tight_layout()
    save_and_close(filename)

def plot_feature_importance(df_importance, top_n=10, filename="feature_importance.png"):
    """
    Barplot of feature importances.
    """
    apply_premium_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    df_top = df_importance.head(top_n).sort_values("importance", ascending=True)
    
    ax.barh(df_top["feature"], df_top["importance"], color=THEME_COLORS["primary"])
    ax.set_title("Top Feature Importances (LightGBM)", pad=15)
    ax.set_xlabel("Importance Value")
    ax.set_ylabel("Feature Name")
    
    save_and_close(filename)
