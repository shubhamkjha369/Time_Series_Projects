from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import pandas as pd
import numpy as np
import sys
import os

# Ensure the parent directory is in sys.path to resolve src package imports
sys.path.append("/opt/airflow")

def validate_ingested_data():
    """
    Validation task using our Great Expectations validation suite.
    """
    from src.data_generator import load_or_generate_data
    from src.validation import DataValidator
    
    print("Loading sales data...")
    df = load_or_generate_data(save_processed=False)
    
    validator = DataValidator()
    passed = validator.validate_dataset(df)
    if not passed:
        raise ValueError("Data validation failed! Check reports.")
    print("Data validation PASS.")

def check_concept_drift(**context):
    """
    Monitoring task. Checks for input and output drift.
    If residual drift p-value < 0.05, signals trigger to retrain models.
    """
    from src.data_generator import load_or_generate_data
    from src.features import build_features
    from src.drift import detect_residual_drift
    
    df = load_or_generate_data(save_processed=False)
    df_feat = build_features(df)
    
    # Split reference and current (e.g. up to day 1500 and after)
    ref_sales = df_feat.iloc[:1500]["sales"]
    curr_sales = df_feat.iloc[1500:]["sales"]
    
    _, p_val, drift_detected = detect_residual_drift(ref_sales, curr_sales)
    print(f"KS-Test p-value: {p_val:.4e}")
    
    if drift_detected:
        print("⚠️ Concept drift detected! Setting trigger flag for model retraining.")
        context['ti'].xcom_push(key='trigger_retrain', value=True)
    else:
        print("✅ No significant drift detected. Model retraining not required.")
        context['ti'].xcom_push(key='trigger_retrain', value=False)

def execute_retraining_pipeline(**context):
    """
    Retraining task. Trains LightGBM models and PyTorch TFT models.
    Logs run parameters and metrics to MLflow.
    """
    trigger = context['ti'].xcom_pull(key='trigger_retrain', task_ids='check_concept_drift')
    if not trigger:
        print("Retraining skipped as no concept drift was flagged.")
        return
        
    import mlflow
    from src.data_generator import load_or_generate_data
    from src.features import build_features, construct_horizon_dataset, get_aligned_splits
    from src.models import LightGBMRegressorWrapper
    from src.deep_models import PyTorchTFTRegressor
    
    df = load_or_generate_data(save_processed=True)
    df_feat = build_features(df)
    
    # Enable local MLflow logging
    mlflow.set_tracking_uri("sqlite:////opt/airflow/data/mlflow.db")
    mlflow.set_experiment("M5_Multi_Horizon_Forecasting_System")
    
    HORIZONS = [1, 7, 14, 28]
    
    with mlflow.start_run(run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        mlflow.log_param("retrain_trigger", "concept_drift_breach")
        
        for h in HORIZONS:
            print(f"Retraining model for Horizon t+{h}")
            X, y = construct_horizon_dataset(df_feat, h)
            
            # Split train and validation
            splits = get_aligned_splits(X, y, n_splits=5)
            train_idx, val_idx = splits[-1] # Train on final split
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # 1. Train LightGBM model
            model = LightGBMRegressorWrapper()
            model.fit(X_train, y_train, X_val, y_val)
            preds_lgb = model.predict(X_val)
            rmse_lgb = np.sqrt(np.mean((y_val.values - preds_lgb)**2))
            
            mlflow.log_metric(f"lgb_rmse_h{h}", rmse_lgb)
            
            # 2. Train PyTorch attention regressor
            pt_model = PyTorchTFTRegressor(epochs=5) # few epochs for speed
            pt_model.fit(X_train, y_train, X_val, y_val)
            preds_pt = pt_model.predict(X_val)
            rmse_pt = np.sqrt(np.mean((y_val.values - preds_pt)**2))
            
            mlflow.log_metric(f"pytorch_rmse_h{h}", rmse_pt)
            
        print("MLflow logging complete. Retraining pipeline execution finished.")

# DAG Definition
default_args = {
    'owner': 'shubham_jha',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'forecasting_retraining_pipeline',
    default_args=default_args,
    description='Drift-aware model validation and retraining scheduler',
    schedule_interval='@weekly',
    catchup=False,
) as dag:

    task_validate = PythonOperator(
        task_id='validate_data',
        python_callable=validate_ingested_data,
    )

    task_drift = PythonOperator(
        task_id='check_concept_drift',
        python_callable=check_concept_drift,
        provide_context=True,
    )

    task_retrain = PythonOperator(
        task_id='execute_retraining',
        python_callable=execute_retraining_pipeline,
        provide_context=True,
    )

    task_validate >> task_drift >> task_retrain
