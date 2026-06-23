import pandas as pd
import numpy as np
from pathlib import Path
from config.paths import RAW_DATA_DIR, BASE_DIR

def load_or_generate_data(raw_dir=None, save_processed=True, processed_dir=None):
    """
    Attempts to load and aggregate the real M5 competition data.
    If the real files are not found, generates a realistic daily sales series
    with weekly/yearly seasonality, trends, holidays, and simulated concept drift.
    """
    if raw_dir is None:
        raw_dir = RAW_DATA_DIR
    else:
        raw_dir = Path(raw_dir)
        
    if processed_dir is None:
        from config.paths import DATA_DIR
        processed_dir = DATA_DIR
    else:
        processed_dir = Path(processed_dir)

    # List of candidate paths to check for real M5 files
    search_paths = [raw_dir, BASE_DIR, Path.cwd()]
    
    calendar_file = None
    sales_file = None
    
    for path in search_paths:
        cal_cand = path / "calendar.csv"
        sales_cand = path / "sales_train_validation.csv"
        if cal_cand.exists() and sales_cand.exists():
            calendar_file = cal_cand
            sales_file = sales_cand
            break

    if calendar_file and sales_file:
        print(f"Found real M5 dataset files:\n- {calendar_file}\n- {sales_file}")
        print("Loading and aggregating real M5 data...")
        calendar = pd.read_csv(calendar_file)
        sales = pd.read_csv(sales_file)
        
        # Melt and aggregate sales to global daily level
        sales_long = sales.melt(
            id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
            var_name="d",
            value_name="sales"
        )
        sales_long = sales_long.merge(calendar[["d", "date", "wday", "month", "year"]], on="d")
        sales_long["date"] = pd.to_datetime(sales_long["date"])
        
        daily_sales = (
            sales_long
            .groupby("date")["sales"]
            .sum()
            .reset_index()
            .sort_values("date")
            .reset_index(drop=True)
        )
        
        if save_processed:
            daily_sales.to_parquet(processed_dir / "daily_sales.parquet", index=False)
            print(f"Saved aggregated daily sales to {processed_dir / 'daily_sales.parquet'}")
        return daily_sales
    
    else:
        print("Real M5 files not found. Generating publication-ready synthetic time series...")
        return generate_synthetic_data(save_processed, processed_dir)

def generate_synthetic_data(save_processed=True, processed_dir=None):
    """
    Generates a realistic daily sales series mimicking the aggregated M5 dataset.
    Features:
    - 1913 days (starting 2011-01-29)
    - Weekly seasonality (high weekend sales)
    - Yearly seasonality (sine/cosine curves)
    - Structural trend + Event shocks (e.g. Thanksgiving/Christmas drops)
    - Regime shift (concept drift) starting around day 1500 (May 2015)
    """
    np.random.seed(42)
    n_days = 1913
    date_range = pd.date_range(start="2011-01-29", periods=n_days, freq="D")
    
    # 1. Trend
    # Baseline demand starts around 30,000 units and grows slowly over time
    t = np.arange(n_days)
    trend = 30000 + 10 * t
    
    # 2. Seasonality
    # Weekly seasonality: wday=1 (Saturday), wday=2 (Sunday) are high.
    # We'll map day of week: Monday=0, Sunday=6
    day_of_week = date_range.dayofweek
    weekly_pattern = np.array([0.85, 0.82, 0.88, 0.90, 0.95, 1.25, 1.30]) # Mon-Sun multipliers
    weekly_seasonality = weekly_pattern[day_of_week]
    
    # Yearly seasonality: peak in summer (July-Aug), dip in winter (Jan)
    day_of_year = date_range.dayofyear
    yearly_seasonality = 1.0 + 0.15 * np.sin(2 * np.pi * day_of_year / 365.25 - np.pi / 2)
    
    # 3. Calendar Events (Holidays)
    # Simulate Thanksgiving (late November) and Christmas (Dec 25) demand drops
    # Christmas in M5 has literally zero sales (stores closed)
    holiday_multiplier = np.ones(n_days)
    for i, date in enumerate(date_range):
        # Christmas Day
        if date.month == 12 and date.day == 25:
            holiday_multiplier[i] = 0.02 # Closed stores
        # Thanksgiving (approximate: fourth Thursday of Nov, date range 22-28)
        elif date.month == 11 and date.dayofweek == 3 and (22 <= date.day <= 28):
            holiday_multiplier[i] = 0.40 # Large drop
        # Super Bowl (early Feb Sunday)
        elif date.month == 2 and date.dayofweek == 6 and (1 <= date.day <= 7):
            holiday_multiplier[i] = 1.15 # Bump in snacks/hobbies
            
    # 4. Simulated Concept Drift (Regime Shift starting at day 1500)
    # The shift changes the weekly seasonality (weekends become less pronounced) and increases trend variance
    drift_start = 1500
    regime_weekly = weekly_seasonality.copy()
    
    # Post-drift: weekly pattern flattens (less weekend spikes, more midweek sales)
    weekly_pattern_drift = np.array([0.95, 0.92, 0.95, 0.98, 1.05, 1.12, 1.15])
    regime_weekly[drift_start:] = weekly_pattern_drift[day_of_week[drift_start:]]
    
    # Post-drift trend shift (slowly decay trend growth or change baseline offset)
    trend_drift = trend.copy()
    trend_drift[drift_start:] = trend[drift_start:] - 2.5 * (t[drift_start:] - drift_start)
    
    # 5. Combine components and add noise
    # Multiplicative seasonality
    sales = trend_drift * regime_weekly * yearly_seasonality * holiday_multiplier
    
    # Add autoregressive noise (AR(1) process to mimic real correlation)
    noise = np.zeros(n_days)
    ar_coef = 0.5
    for i in range(1, n_days):
        noise[i] = ar_coef * noise[i-1] + np.random.normal(0, 1000)
        
    sales = sales + noise
    sales = np.clip(sales, 100, None) # No negative sales
    
    daily_sales = pd.DataFrame({
        "date": date_range,
        "sales": sales.astype(int)
    })
    
    # Generate mock sell price with random walk trend
    sell_price = 9.99 + np.cumsum(np.random.normal(0, 0.05, n_days))
    sell_price = np.clip(sell_price, 5.00, 15.00)
    
    # Generate mock discount (Weekend promotions or Pre-Christmas clearance)
    discount = np.zeros(n_days)
    for idx, date in enumerate(date_range):
        if date.dayofweek in [4, 5, 6] and np.random.rand() < 0.15:
            discount[idx] = np.random.choice([0.10, 0.15, 0.20])
        elif date.month == 12 and 20 <= date.day <= 24:
            discount[idx] = 0.25
            
    daily_sales["sell_price"] = sell_price.round(2)
    daily_sales["discount"] = discount.round(2)
    
    # Add date properties to mimic calendar
    daily_sales["wday"] = daily_sales["date"].dt.dayofweek + 1 # 1-indexed to match M5 (Monday=1... Sunday=7)
    daily_sales["month"] = daily_sales["date"].dt.month
    daily_sales["year"] = daily_sales["date"].dt.year
    daily_sales["d"] = [f"d_{i+1}" for i in range(n_days)]
    
    if save_processed and processed_dir:
        processed_dir.mkdir(parents=True, exist_ok=True)
        daily_sales.to_parquet(processed_dir / "daily_sales.parquet", index=False)
        print(f"Saved synthetic daily sales to {processed_dir / 'daily_sales.parquet'}")
        
    return daily_sales
