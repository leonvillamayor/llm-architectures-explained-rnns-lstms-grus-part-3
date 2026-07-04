"""
Mitigación de vanishing/exploding gradients en RNNs.
Demuestra cuatro palancas: inicialización, activación, BatchNorm y clipping.
"""
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ---------- 1. Dataset: seno con dependencia de largo plazo ----------
def make_long_horizon_dataset(n_samples: int = 2000, seq_len: int = 60, pred_horizon: int = 1):
    """Predice el siguiente valor de un seno. La señal 'limpia' del
    gradiente depende de poder mantener memoria de los últimos seq_len pasos."""
    t = torch.linspace(0, 200, n_samples + seq_len + pred_horizon)
    x = torch.sin(t) + 0.1 * torch.randn_like(t)
    X, y = [], []
    for i in range(n_samples):
        X.append(x[i:i + seq_len])
        y.append(x[i + seq_len:i + seq_len + pred_horizon])
    return torch.stack(X).unsqueeze(-1), torch.stack(y).squeeze(-1)

# ---------- 2. Modelo con inicialización consciente y soporte para BatchNorm ----------
class StableLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64,
                 num_layers: int = 2, use_bn: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_bn = use_bn

        # BatchNorm sobre la última dimensión (features) -> funciona con (seq, batch, features)
        self.input_bn = nn.BatchNorm1d(input_size) if use_bn else nn.Identity()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

        self._init_weights()

    def _init_weights(self):
        """Inicialización recomendada para RNN: orthogonal en recurrentes,
        xavier en input->hidden, constantes en bias de forget gate = 1."""
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)   # clave para evitar vanishing en recurrencia
            elif "bias" in name:
                nn.init.zeros_(p)
                # forget gate bias = 1 (truco clásico de Jozefowicz)
                hidden = p.shape[0]
                p.data[hidden // 4:hidden // 2] = 1.0
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, features)
        if self.use_bn:
            b, s, f = x.shape
            x = self.input_bn(x.reshape(b * s, f)).reshape(b, s, f)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])

# ---------- 3. Entrenamiento con clipping y scheduler ----------
def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
          epochs: int = 15, lr: float = 1e-3, clip: float = 1.0):
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    loss_fn = nn.MSELoss()
    history = {"train": [], "val": []}

    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            # --- 4ª palanca: gradient clipping ---
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            opt.step()
            train_loss += loss.item() * xb.size(0)

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = sum(loss_fn(model(xb), yb).item() * xb.size(0)
                           for xb, yb in val_loader) / len(val_loader.dataset)

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"epoch {ep:02d} | train {train_loss:.4f} | val {val_loss:.4f}")
    return history

# ---------- 4. Comparación rápida: sin vs con mitigaciones ----------
def main():
    torch.manual_seed(42)
    X, y = make_long_horizon_dataset()
    split = int(0.8 * len(X))
    train_loader = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=64)

    print("=== Modelo mitigado (init correcta + BN + clipping) ===")
    model = StableLSTM(use_bn=True)
    history = train(model, train_loader, val_loader)
    final_val = history["val"][-1]
    print(f"Val MSE final: {final_val:.4f}")
    assert math.isfinite(final_val), "Loss divergió a NaN/Inf"

if __name__ == "__main__":
    main()