import pandas as pd
import numpy as np

class DataValidator:
    """
    Data quality validation suite mimicking Great Expectations assertions.
    Ensures structural integrity and statistical bounds before feature engineering and modeling.
    """
    def __init__(self):
        self.validation_results = {}
        
    def validate_dataset(self, df):
        print("Starting data validation checks...")
        
        # 1. Expect column names to match
        expected_cols = ["date", "sales", "wday", "month", "year", "sell_price", "discount"]
        missing_cols = [c for c in expected_cols if c not in df.columns]
        self.validation_results["columns_check"] = {
            "success": len(missing_cols) == 0,
            "details": f"Missing columns: {missing_cols}" if missing_cols else "All expected columns present."
        }
        
        # 2. Expect specific column types
        dtypes_correct = True
        details = []
        if "date" in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                dtypes_correct = False
                details.append("date is not datetime64")
        if "sales" in df.columns:
            if not pd.api.types.is_integer_dtype(df["sales"]) and not pd.api.types.is_float_dtype(df["sales"]):
                dtypes_correct = False
                details.append("sales is not numeric")
        self.validation_results["dtypes_check"] = {
            "success": dtypes_correct,
            "details": "; ".join(details) if details else "All column datatypes are correct."
        }
        
        # 3. Expect sales to be non-negative
        if "sales" in df.columns:
            negative_sales = (df["sales"] < 0).sum()
            self.validation_results["sales_non_negative"] = {
                "success": negative_sales == 0,
                "details": f"Found {negative_sales} negative sales observations." if negative_sales > 0 else "All sales are non-negative."
            }
            
        # 4. Expect sell_price to be strictly positive
        if "sell_price" in df.columns:
            invalid_prices = (df["sell_price"] <= 0).sum()
            self.validation_results["prices_positive"] = {
                "success": invalid_prices == 0,
                "details": f"Found {invalid_prices} prices <= 0." if invalid_prices > 0 else "All sell prices are strictly positive."
            }
            
        # 5. Expect date sequence to be complete (no missing days) and monotonic
        if "date" in df.columns:
            df_sorted = df.sort_values("date")
            is_monotonic = df_sorted["date"].is_monotonic_increasing
            
            # Check completeness
            min_date = df_sorted["date"].min()
            max_date = df_sorted["date"].max()
            expected_days = (max_date - min_date).days + 1
            actual_days = len(df_sorted)
            is_complete = expected_days == actual_days
            
            self.validation_results["date_integrity"] = {
                "success": is_monotonic and is_complete,
                "details": f"Monotonic: {is_monotonic}, Complete (Expected days: {expected_days}, Actual: {actual_days})"
            }
            
        # Print summary
        all_passed = True
        print("\n=== Validation Report ===")
        for expectation, res in self.validation_results.items():
            status = "PASS" if res["success"] else "FAIL"
            if not res["success"]:
                all_passed = False
            print(f"[{status}] {expectation}: {res['details']}")
        print("=========================")
        
        return all_passed
