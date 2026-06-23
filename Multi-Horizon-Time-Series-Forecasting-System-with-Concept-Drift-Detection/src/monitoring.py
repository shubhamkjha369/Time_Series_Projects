import os
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.drift import calculate_psi, detect_residual_drift
from config.paths import BASE_DIR

def generate_drift_report(reference_df, current_df, feature_cols, target_col, output_filename="drift_report.html"):
    """
    Attempts to generate an Evidently AI Drift Report.
    If Evidently is not installed, falls back to generating a custom, highly professional
    HTML monitoring dashboard displaying calculated PSI and KS-test statistics.
    """
    out_dir = BASE_DIR / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_filename
    
    try:
        # 1. Attempt Evidently AI Report
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, TargetSummaryPreset
        
        print("Evidently AI detected. Generating standard Evidently Drift Report...")
        
        report = Report(metrics=[
            DataDriftPreset(columns=feature_cols),
            TargetSummaryPreset()
        ])
        
        # Prepare reference and current dataframes with required columns
        ref_subset = reference_df[feature_cols + [target_col]].copy()
        curr_subset = current_df[feature_cols + [target_col]].copy()
        
        report.run(reference_data=ref_subset, current_data=curr_subset)
        report.save_html(str(out_path))
        print(f"Evidently report saved successfully to {out_path.resolve()}")
        return True
        
    except ImportError:
        # 2. Fallback to custom HTML dashboard
        print("Evidently AI not installed. Compiling custom time series drift monitoring dashboard...")
        
        # Calculate feature drift (PSI)
        feature_drift = []
        for col in feature_cols:
            psi = calculate_psi(reference_df[col], current_df[col])
            status = "STABLE"
            status_color = "#70AF85" # success color
            if psi >= 0.25:
                status = "CRITICAL DRIFT"
                status_color = "#C84B31" # danger
            elif psi >= 0.10:
                status = "MODERATE DRIFT"
                status_color = "#E1A15C" # warning
            
            feature_drift.append({
                "feature": col,
                "psi": round(psi, 4),
                "status": status,
                "color": status_color
            })
            
        # Calculate residual / target drift (KS test)
        ks_stat, p_val, target_drift_detected = detect_residual_drift(
            reference_df[target_col], 
            current_df[target_col]
        )
        target_status = "STABLE"
        target_color = "#70AF85"
        if target_drift_detected:
            target_status = "REGIME SHIFT DETECTED"
            target_color = "#C84B31"
            
        # Build the HTML template
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <title>Concept Drift Monitoring Dashboard</title>
            <style>
                body {{
                    font-family: 'Inter', 'Roboto', 'Segoe UI', Arial, sans-serif;
                    background-color: #F9F9FB;
                    color: #1A1A1A;
                    margin: 0;
                    padding: 40px;
                }}
                .container {{
                    max-width: 1000px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 30px;
                    border-radius: 12px;
                    box-shadow: 0 4px 20px rgba(0,0,0,0.05);
                }}
                h1 {{
                    color: #2D3250;
                    border-bottom: 2px solid #EBEBEB;
                    padding-bottom: 15px;
                    margin-top: 0;
                }}
                .summary-card {{
                    background-color: #F1F2F6;
                    border-left: 5px solid #2D3250;
                    padding: 15px;
                    margin-bottom: 25px;
                    border-radius: 4px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-bottom: 30px;
                }}
                th, td {{
                    padding: 12px 15px;
                    text-align: left;
                    border-bottom: 1px solid #EBEBEB;
                }}
                th {{
                    background-color: #2D3250;
                    color: white;
                    text-transform: uppercase;
                    font-size: 11px;
                    letter-spacing: 1px;
                }}
                .status-badge {{
                    display: inline-block;
                    padding: 5px 10px;
                    border-radius: 20px;
                    color: white;
                    font-weight: bold;
                    font-size: 11px;
                    text-align: center;
                }}
                .metrics-grid {{
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 20px;
                    margin-bottom: 20px;
                }}
                .metric-card {{
                    background-color: white;
                    border: 1px solid #EBEBEB;
                    padding: 20px;
                    border-radius: 8px;
                }}
                .metric-value {{
                    font-size: 32px;
                    font-weight: bold;
                    color: #2D3250;
                    margin: 10px 0;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Time Series Concept Drift Monitoring Dashboard</h1>
                <div class="summary-card">
                    <strong>Reference Period:</strong> Train History (up to Day 1500)<br>
                    <strong>Deployment / Current Window:</strong> Sliding Window (post Day 1500)
                </div>
                
                <h2>1. Input Feature Distribution Drift (PSI)</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Feature Name</th>
                            <th>PSI Metric Value</th>
                            <th>Drift Status</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        for fd in feature_drift:
            html_content += f"""
                        <tr>
                            <td><strong>{fd['feature']}</strong></td>
                            <td>{fd['psi']}</td>
                            <td><span class="status-badge" style="background-color: {fd['color']};">{fd['status']}</span></td>
                        </tr>
            """
            
        html_content += f"""
                    </tbody>
                </table>
                
                <h2>2. Target / Residual Distribution Shift (Two-Sample KS-Test)</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <h3>KS Test Statistic</h3>
                        <div class="metric-value">{round(ks_stat, 4)}</div>
                        <p style="color: #666; font-size: 12px;">Represents maximum vertical distance between cumulative empirical distributions.</p>
                    </div>
                    <div class="metric-card">
                        <h3>KS Test p-value</h3>
                        <div class="metric-value" style="color: {target_color};">{p_val:.4e}</div>
                        <p style="color: #666; font-size: 12px;">Probability of observing the discrepancy if distributions are identical.</p>
                        <span class="status-badge" style="background-color: {target_color};">{target_status}</span>
                    </div>
                </div>
                <p style="color: #888; font-size: 11px; text-align: center; margin-top: 40px;">Report compiled automatically by forecasting system monitor.</p>
            </div>
        </body>
        </html>
        """
        
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Custom drift report dashboard saved successfully to {out_path.resolve()}")
        return False
