import numpy as np
import pandas as pd

def simulate_hierarchical_sales(df_all):
    """
    Simulates a 2-level hierarchy:
    Level 0: Total Sales (Parent)
    Level 1: state sales CA, TX, WI (Bottom/Child nodes)
    
    Ensures that CA + TX + WI = Total exactly.
    """
    df_h = df_all.copy()
    
    np.random.seed(42)
    total_sales = df_h["sales"]
    
    # Split total sales with random proportions matching Walmart's real state sales proportions
    # Proportions: CA ~ 45%, TX ~ 30%, WI ~ 25%
    prop_CA = 0.45 + np.random.normal(0, 0.02, len(df_h))
    prop_TX = 0.30 + np.random.normal(0, 0.02, len(df_h))
    
    # Clip proportions to remain valid
    prop_CA = np.clip(prop_CA, 0.35, 0.55)
    prop_TX = np.clip(prop_TX, 0.20, 0.40)
    prop_WI = 1.0 - prop_CA - prop_TX
    
    df_h["sales_CA"] = (total_sales * prop_CA).astype(int)
    df_h["sales_TX"] = (total_sales * prop_TX).astype(int)
    df_h["sales_WI"] = (total_sales - df_h["sales_CA"] - df_h["sales_TX"])
    
    return df_h

def bottom_up_reconciliation(preds_CA, preds_TX, preds_WI):
    """
    Performs Bottom-Up reconciliation.
    reconciled_total = CA + TX + WI
    """
    return preds_CA + preds_TX + preds_WI

def ols_reconciliation(parent_pred, preds_CA, preds_TX, preds_WI):
    """
    Performs OLS (Ordinary Least Squares) hierarchical reconciliation.
    OLS projects incoherent base forecasts onto a coherent subspace.
    
    Formula:
    y_coherent = S * (S^T * S)^-1 * S^T * y_base
    
    Where S is the Summing Matrix:
    S = [
      [1, 1, 1], # Parent
      [1, 0, 0], # CA
      [0, 1, 0], # TX
      [0, 0, 1]  # WI
    ]
    """
    # Base forecasts vector: shape (4,)
    # y_base = [parent, CA, TX, WI]
    y_base = np.column_stack([parent_pred, preds_CA, preds_TX, preds_WI]) # shape: (N, 4)
    
    # Summing matrix S (shape: 4 x 3)
    S = np.array([
        [1, 1, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ])
    
    # Calculate projection matrix P = (S^T * S)^-1 * S^T
    # S^T * S is a 3x3 matrix
    STS = S.T @ S
    STS_inv = np.linalg.inv(STS)
    P = STS_inv @ S.T # shape: 3 x 4
    
    # Projection to bottom level: bottom_coherent = P * y_base
    # shape: (N, 3)
    bottom_coherent = (P @ y_base.T).T
    
    # Reconstruct coherent hierarchy: y_coherent = S * bottom_coherent
    # shape: (N, 4)
    y_coherent = (S @ bottom_coherent.T).T
    
    # Extract coherent predictions
    parent_co = y_coherent[:, 0]
    ca_co = y_coherent[:, 1]
    tx_co = y_coherent[:, 2]
    wi_co = y_coherent[:, 3]
    
    return parent_co, ca_co, tx_co, wi_co
