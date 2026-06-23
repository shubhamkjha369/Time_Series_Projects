# 📊 Production-Grade Multi-Horizon Time Series Forecasting System with Concept Drift Detection & Monitoring

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0.0-orange.svg)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Apache Airflow](https://img.shields.io/badge/Airflow-2.7-teal.svg)](https://airflow.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade demand forecasting system that delivers multi-horizon predictions with conformal intervals, deep learning acceleration, hierarchical reconciliation, data validations, and Dockerized Apache Airflow orchestration.

---

## 🎯 Project Overview & Motivation

In real-world retail and supply chain operations, forecasting demand is not a static problem. Traditional time series models deployed in production decay over time due to changing consumer habits, seasonality shifts, promotions, and macroeconomic shocks.

This project establishes a **monitorable, robust, and leakage-safe forecasting system** designed to solve high-impact industrial demand forecasting problems. It tackles key operational challenges:
* **Multi-Horizon Uncertainty**: Forecasting is treated as a multi-horizon problem (predicting $t+1$, $t+7$, $t+14$, and $t+28$ days ahead) to align with different business cycles (inventory vs. shipping vs. production).
* **Deep Learning on Hardware (NPU/XPU)**: Integrates a custom PyTorch Temporal Attention network with auto-detection for Intel XPU hardware acceleration (leveraging the NPU via the `python-xpu` env), Nvidia CUDA, or CPU.
* **Mathematically Coherent Reconciliation**: Reconciles incoherent state-level forecasts (CA, TX, WI) bottom-up and via optimal OLS projection matrix models.
* **Rigorous Prediction Intervals**: Uses Split Conformal Prediction to wrap forecasts with mathematically guaranteed distribution-free 95% coverage bands.
* **Leakage-Safe Feature Engineering**: Strict timeline boundaries ensure that no future target information contaminates feature generation (shifted lags, shifted rolling statistics, pricing elasticities, and cyclical week/month sin-cos coordinates).
* **Data Quality & Drift Dashboards**: Uses Great Expectations assertions to validate incoming data schemas and Evidently AI metrics to generate visual HTML concept drift reports.
* **MLOps Experimentation & Orchestration**: Logs hyperparameters, evaluation metrics, and assets to a local SQLite-backed MLflow tracking instance, orchestrated by Apache Airflow inside Docker containers.

---

## 📂 Repository Structure

* [config/paths.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/config/paths.py): Dynamic project root & folder configurations.
* [src/data_generator.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/data_generator.py): Real M5 loader & premium synthetic drift-generator (with pricing and promotions).
* [src/features.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/features.py): Leakage-safe feature extraction (cyclical sin/cos calendar encodings, price elasticities).
* [src/models.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/models.py): Naive, Seasonal Naive, MA baselines & LightGBM Regressor with Split Conformal wrappers.
* [src/deep_models.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/deep_models.py): PyTorch Temporal Attention model wrapper with Intel XPU/CUDA hardware fallback.
* [src/hierarchical.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/hierarchical.py): Hierarchical demand aggregation and OLS reconciliation matrices.
* [src/validation.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/validation.py): Great Expectations data validation suite.
* [src/monitoring.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/monitoring.py): Evidently AI drift monitoring dashboard compiler.
* [src/drift.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/drift.py): KS-test and PSI drift metrics.
* [src/plots.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/src/plots.py): Publication-grade premium styling and plot exports.
* [Notebooks/master_forecasting_system.ipynb](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/Notebooks/master_forecasting_system.ipynb): Main executable research & evaluation notebook.
* [Dockerfile](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/Dockerfile) & [docker-compose.yml](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/docker-compose.yml): Apache Airflow DAG containers with PostgreSQL metadata DB.
* [dags/forecasting_retraining_dag.py](file:///C:/Users/SAM/Documents/GitHub/Time_Series_Projects/Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection/dags/forecasting_retraining_dag.py): Airflow automated data check, drift check, and retraining pipeline.

---

## 🧱 Methodology & System Design

The system follows a strict sequential data flow to validate, feature-engineer, forecast, reconcile, and monitor sales demand:

```mermaid
graph TD
    A[Raw/Synthetic Data] --> B[Great Expectations Validation]
    B --> C[Evidently AI Drift Dashboard]
    C --> D[Features + Cyclical Calendar + Pricing]
    D --> E[Walk-Forward splits]
    E --> F[Models: Baselines, LightGBM, PyTorch TFT]
    F --> G[Split Conformal prediction intervals]
    G --> H[Hierarchical Reconciliation State/Store/Dept]
    H --> I[MLflow SQLite Runs Logging]
    I --> J[Dockerized Airflow Retraining Trigger]
```

### 1. Data Validation & EDA
We check for sequence gaps, duplicated timestamps, and missing values. To understand seasonality and trend strength, we execute STL decomposition:

![STL Decomposition](assets/images/stl_decomposition.png)

### 2. Stationarity Testing
To guide temporal feature representation, we run the **Augmented Dickey-Fuller (ADF)** and **Kwiatkowski-Phillips-Schmidt-Shin (KPSS)** tests to evaluate stationarity.

### 3. Leakage-Safe Feature Engineering
* **Temporal Memory**: Lags ($t-1$, $t-7$, $t-14$, $t-28$) capture recent demand.
* **Rolling Statistics**: Rolling mean and standard deviation ($7$, $14$, $28$ days) are computed on *shifted* sales (`sales.shift(1)`) to ensure no target leakage at prediction time.
* **Cyclical Time Encoding**: Days of the week and months are converted to sine and cosine coordinates, representing continuous temporal distance:
  $$\text{Feature}_{\sin} = \sin\left(\frac{2 \pi \cdot \text{value}}{\text{period}}\right), \quad \text{Feature}_{\cos} = \cos\left(\frac{2 \pi \cdot \text{value}}{\text{period}}\right)$$

---

## 📈 Experimental Setup & Results

### Model Performance Comparison

The models were evaluated using Root Mean Squared Error (RMSE) across 5 walk-forward validation folds on identical validation windows:

| Horizon | Naive Baseline | Moving Average (7d) | Seasonal Naive (7d) | LightGBM ML Model | PyTorch TFT (XPU/CPU) | ML vs. Best Baseline |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **H1** | 11219.8 | 6995.4 | 8049.1 | **3447.7** | 4283.5 | **-50.7%** |
| **H7** | 8054.8 | 7055.6 | 3388.2 | **3120.7** | 3793.7 | **-7.9%** |
| **H14** | 8144.6 | 7172.3 | 3654.4 | **3252.4** | 3859.1 | **-11.0%** |
| **H28** | 8297.5 | 7473.1 | 4309.8 | **3351.9** | 3849.1 | **-22.2%** |

![Model Comparison](assets/images/model_comparison.png)

### Key Insights
* **Short-Term Horizon ($H1$)**: The gap between LightGBM and baselines is wide. PyTorch TFT performs competitively but LightGBM achieves the best score.
* **Medium-to-Long Horizons ($H7$ to $H28$)**: SNaive baseline remains highly competitive due to weekly retail cycles, but LightGBM consistently outperforms it by capturing interaction effects between prices, calendars, and rolling trends.

---

## 🔮 Forecast Visualizations & Conformal Intervals

Below are predictions from the final validation fold compared to the actual daily sales, displaying the 95% conformal prediction intervals:

````carousel
![H1 Forecast](assets/images/forecast_vs_actual_h1.png)
<!-- slide -->
![H7 Forecast](assets/images/forecast_vs_actual_h7.png)
<!-- slide -->
![H14 Forecast](assets/images/forecast_vs_actual_h14.png)
<!-- slide -->
![H28 Forecast](assets/images/forecast_vs_actual_h28.png)
````

---

## 🔍 Diagnostics & Model Explainability

### Residual Diagnostics
To confirm our model has captured all systematic temporal signal, we analyze the validation residuals:

![Residual Diagnostics](assets/images/residual_diagnostics.png)

* The residual error distribution is approximately zero-centered and normally distributed.
* The Autocorrelation Function (ACF) plot shows no significant residual lags exceeding the confidence bands, confirming that the remaining error behaves like white noise.

### Feature Importance
The top signals contributing to the LightGBM models are extracted below:

![Feature Importance](assets/images/feature_importance.png)

* The most recent known sales (`lag_1`) and the weekly seasonal anchor (`lag_7`) are the top contributors, followed by cyclical week/month sin-cos coordinates.

---

## ⚖️ Hierarchical Forecast Reconciliation

In retail settings (like Walmart M5), forecasts are required at multiple levels of aggregation (e.g. Country, State, Store, Department). Standard independent model forecasts at these levels are almost always incoherent (i.e. State forecasts do not sum to the Country forecast).

We split total sales into state-level sales nodes (CA, TX, WI) and implement two reconciliation algorithms:
1. **Bottom-Up Reconciliation**: Aggregates the state-level base forecasts to form the total coherent country forecast.
2. **Optimal OLS Projection Reconciliation**: Uses a projection matrix $P = S(S^T S)^{-1}S^T$ to map base forecasts at all levels into a coherent space that satisfies the structural constraints:
   $$\tilde{y} = S (S^T S)^{-1} S^T \hat{y}$$
   This projection guarantees thatCA + TX + WI = Total exactly.

---

## 🚨 Concept Drift Monitoring Layer

The system includes active concept drift monitors:
1. **Feature Drift**: Monitors the **Population Stability Index (PSI)** on numerical features like `rolling_mean_7` in sliding 90-day windows.
2. **Residual Drift**: Performs a two-sample **Kolmogorov-Smirnov (KS) test** comparing the distribution of errors in the deployment window against the training baseline residuals.

### Simulated Regime Shift Scenario
We simulated a concept drift event starting at day 1500 (May 2015) where trend scaling changed and weekly seasonality weekend peaks flattened:

![Concept Drift Monitor](assets/images/concept_drift_monitor.png)

* **PSI Alert**: The monitoring system catches the distribution shift in `rolling_mean_7`, with the PSI score breaching the moderate threshold (0.10) and rising towards the critical threshold (0.25).
* **KS Test Alert**: The p-value for the Kolmogorov-Smirnov test drops precipitously below the 0.05 significance threshold immediately following the regime shift, flagging statistical decay in forecasting performance.

---

## 🚀 Installation & Reproducibility Guide

### Prerequisites
* Python 3.11+
* Docker & Docker Compose (for Apache Airflow orchestration)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/shubhamkjha369/Time_Series_Projects.git
   cd Multi-Horizon-Time-Series-Forecasting-System-with-Concept-Drift-Detection
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running Locally
1. Run the master notebook:
   ```bash
   jupyter notebook Notebooks/master_forecasting_system.ipynb
   ```
2. Execute all cells from top to bottom. If raw files are missing, the notebook automatically switches to the synthetic generator to run the pipeline seamlessly.

### Running with Docker & Apache Airflow
To build and spin up the orchestrated data check, drift check, and retraining pipeline:
1. Start the container stack:
   ```bash
   docker-compose up -d
   ```
2. Open your browser and navigate to `http://localhost:8080` (Airflow webserver UI). Log in using `airflow`/`airflow`.
3. Trigger the `forecasting_retraining_pipeline` DAG manually or wait for the weekly scheduled run.

---

## 👤 Author
**Shubham Jha**
* B.Tech CSE | Data Science & Machine Learning
* Open to Data Scientist & ML Engineer Roles.
