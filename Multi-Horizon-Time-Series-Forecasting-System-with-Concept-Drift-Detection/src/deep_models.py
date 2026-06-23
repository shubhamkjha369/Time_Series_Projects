import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd

# Dynamic hardware detection (Intel XPU, CUDA, or CPU fallback)
def get_torch_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu")
        print("Hardware Acceleration: Using Intel XPU (python-xpu environment)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Hardware Acceleration: Using Nvidia CUDA")
    else:
        device = torch.device("cpu")
        print("Hardware Acceleration: Using CPU (No hardware acceleration detected)")
    return device

class TemporalAttentionForecaster(nn.Module):
    """
    Custom Deep Temporal Attention Network mimicking Temporal Fusion Transformer principles.
    Processes input features through projection, self-attention, and gated residual layers.
    """
    def __init__(self, input_dim, hidden_dim=64, num_heads=2, dropout=0.1):
        super().__init__()
        
        # 1. Feature Projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 2. Self-Attention Layer to capture temporal patterns
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )
        
        # 3. Gated Residual Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 4. Final Output Head
        self.output_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (batch_size, input_dim) -> add sequence dim: (batch_size, 1, input_dim)
        x_seq = x.unsqueeze(1)
        
        # Feature projection
        proj = self.input_proj(x_seq)
        
        # Self-Attention + Residual
        attn_out, _ = self.attention(proj, proj, proj)
        norm_attn = self.norm1(proj + attn_out)
        
        # FFN + Residual
        ffn_out = self.ffn(norm_attn)
        norm_ffn = self.norm2(norm_attn + ffn_out)
        
        # Output prediction
        out = self.output_head(norm_ffn.squeeze(1)) # shape: (batch_size, 1)
        return out.squeeze(-1) # shape: (batch_size,)

class PyTorchTFTRegressor:
    """
    Scikit-learn compatible wrapper around TemporalAttentionForecaster model.
    """
    def __init__(self, hidden_dim=64, epochs=30, batch_size=32, lr=0.001, weight_decay=1e-5):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = get_torch_device()
        self.model = None
        
        # Internal scalers to ensure stable training of Deep Learning model
        from sklearn.preprocessing import StandardScaler
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
    def fit(self, X, y, X_val=None, y_val=None):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(np.array(y, dtype=np.float32).reshape(-1, 1)).flatten()
        
        X_np = np.array(X_scaled, dtype=np.float32)
        y_np = np.array(y_scaled, dtype=np.float32)
        
        input_dim = X_np.shape[1]
        self.model = TemporalAttentionForecaster(input_dim, self.hidden_dim).to(self.device)
        
        # Datasets
        train_ds = TensorDataset(torch.tensor(X_np), torch.tensor(y_np))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=self.lr, 
            weight_decay=self.weight_decay
        )
        criterion = nn.MSELoss()
        
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                preds = self.model(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item() * len(batch_x)
                
            # Log epoch validation RMSE if requested
            if epoch % 10 == 0 and X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    X_v_scaled = self.scaler_X.transform(X_val)
                    y_v_scaled = self.scaler_y.transform(np.array(y_val, dtype=np.float32).reshape(-1, 1)).flatten()
                    X_v_t = torch.tensor(np.array(X_v_scaled, dtype=np.float32)).to(self.device)
                    y_v_t = torch.tensor(np.array(y_v_scaled, dtype=np.float32)).to(self.device)
                    val_preds = self.model(X_v_t)
                    val_rmse = torch.sqrt(criterion(val_preds, y_v_t)).item()
                self.model.train()
                
        return self
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        self.model.eval()
        X_scaled = self.scaler_X.transform(X)
        X_np = np.array(X_scaled, dtype=np.float32)
        
        with torch.no_grad():
            X_t = torch.tensor(X_np).to(self.device)
            preds_scaled = self.model(X_t).cpu().numpy()
            
        # Inverse transform the target to original scale
        preds = self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
        return preds
