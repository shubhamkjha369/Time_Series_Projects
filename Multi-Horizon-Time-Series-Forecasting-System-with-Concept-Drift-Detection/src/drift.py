import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def calculate_psi(expected, actual, num_bins=10, epsilon=1e-4):
    """
    Calculates the Population Stability Index (PSI) between two 1D arrays
    representing the expected (reference/train) and actual (target/test) distributions.
    
    PSI interpretation:
    - PSI < 0.1: No significant change/drift.
    - 0.1 <= PSI < 0.25: Moderate change/drift.
    - PSI >= 0.25: Significant change/drift (action required).
    """
    expected = np.array(expected)
    actual = np.array(actual)
    
    # Remove NaNs
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    
    # Calculate quantiles from expected to define bins
    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(expected, percentiles)
    # Ensure unique bin edges
    bins = np.unique(bins)
    if len(bins) < 2:
        # If all values are identical, add a small offset
        bins = np.array([bins[0] - epsilon, bins[0] + epsilon])
    else:
        # Adjust boundary edges slightly to avoid out-of-bound issues
        bins[0] = bins[0] - epsilon
        bins[-1] = bins[-1] + epsilon
        
    # Categorize expected and actual into bins
    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)
    
    # Calculate percentages
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    
    # Add epsilon to prevent division by zero or log of zero
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)
    
    # Calculate PSI
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return psi_value

def detect_residual_drift(reference_residuals, current_residuals, alpha=0.05):
    """
    Performs a two-sample Kolmogorov-Smirnov (KS) test to determine
    if the distribution of residuals has shifted significantly.
    
    Returns:
    - statistic: The KS statistic
    - p_value: The p-value of the test
    - drift_detected: True if p_value < alpha, False otherwise
    """
    ref = np.array(reference_residuals)
    curr = np.array(current_residuals)
    
    ref = ref[~np.isnan(ref)]
    curr = curr[~np.isnan(curr)]
    
    if len(ref) == 0 or len(curr) == 0:
        return 0.0, 1.0, False
        
    statistic, p_value = ks_2samp(ref, curr)
    drift_detected = p_value < alpha
    
    return statistic, p_value, drift_detected

def monitor_drift_over_time(df_all, reference_end_date, window_size=90, feature_cols=None, target_col=None):
    """
    Simulates a production monitoring pipeline.
    Slides a window over the post-reference period and calculates:
    - Feature drift (PSI) for each feature.
    - Residual drift (KS test p-value) on target or prediction errors.
    """
    # Split into reference and monitoring periods
    ref_df = df_all.loc[df_all.index <= reference_end_date]
    mon_df = df_all.loc[df_all.index > reference_end_date]
    
    if len(mon_df) == 0:
        print("No monitoring data available after the reference end date.")
        return pd.DataFrame()
        
    dates = []
    psi_results = {col: [] for col in (feature_cols or [])}
    ks_p_values = []
    ks_statistics = []
    drift_flags = []
    
    # We slide day-by-day or week-by-week
    # For efficiency and readability, let's evaluate every 7 days
    step = 7
    for start_idx in range(0, len(mon_df) - window_size + 1, step):
        window_df = mon_df.iloc[start_idx : start_idx + window_size]
        end_date = window_df.index.max()
        dates.append(end_date)
        
        # 1. Feature Drift (PSI)
        if feature_cols:
            for col in feature_cols:
                psi = calculate_psi(ref_df[col], window_df[col])
                psi_results[col].append(psi)
                
        # 2. Target Distribution Drift (KS Test)
        if target_col:
            stat, p_val, is_drift = detect_residual_drift(ref_df[target_col], window_df[target_col])
            ks_statistics.append(stat)
            ks_p_values.append(p_val)
            drift_flags.append(is_drift)
            
    results = pd.DataFrame({"date": dates})
    if feature_cols:
        for col in feature_cols:
            results[f"psi_{col}"] = psi_results[col]
    if target_col:
        results["ks_stat"] = ks_statistics
        results["ks_p_value"] = ks_p_values
        results["drift_detected"] = drift_flags
        
    return results
