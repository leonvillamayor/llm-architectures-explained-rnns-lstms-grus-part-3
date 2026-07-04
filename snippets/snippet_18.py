"""Anatomía de una celda recurrente: RNN vanilla, LSTM y GRU desde cero (NumPy).

Este script ilustra el forward pass de las tres arquitecturas recurrentes
canónicas sin depender de frameworks de deep learning. Sirve como modelo
mental para depurar LSTM/GRU en PyTorch, entender el flujo del hidden state
y diseñar variantes productizadas.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Utilidades de inicialización (Glorot/Xavier simplificado para cells recurrentes)
# ---------------------------------------------------------------------------
def glorot_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Inicialización Xavier/Glorot uniforme para matrices de pesos."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


# ---------------------------------------------------------------------------
# 1) Vanilla RNN: h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
# ---------------------------------------------------------------------------
class VanillaRNNCell:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(seed=42)
        self.hidden_dim = hidden_dim
        self.W_xh = glorot_uniform(input_dim, hidden_dim, rng)
        self.W_hh = glorot_uniform(hidden_dim, hidden_dim, rng)
        self.b_h = np.zeros(hidden_dim)

    def step(self, x_t: NDArray[np.float64], h_prev: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.tanh(x_t @ self.W_xh + h_prev @ self.W_hh + self.b_h)

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """X: (batch, time_steps, input_dim) -> H: (batch, time_steps, hidden_dim)."""
        batch, _, _ = X.shape
        h = np.zeros((batch, self.hidden_dim))
        H: list[NDArray[np.float64]] = []
        for t in range(X.shape[1]):
            h = self.step(X[:, t, :], h)
            H.append(h)
        return np.stack(H, axis=1)


# ---------------------------------------------------------------------------
# 2) LSTM: forget, input, output gates + cell state (Hochreiter & Schmidhuber, 1997)
# ---------------------------------------------------------------------------
class LSTMCell:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(seed=42)
        self.hidden_dim = hidden_dim

        # 4 gates apiladas (i, f, g, o) para una sola multiplicación matricial.
        self.W_xh = glorot_uniform(input_dim, 4 * hidden_dim, rng)
        self.W_hh = glorot_uniform(hidden_dim, 4 * hidden_dim, rng)
        self.b = np.zeros(4 * hidden_dim)
        # Olvida por defecto; muchos frameworks inicializan f_bias a 1.
        self.b[hidden_dim:2 * hidden_dim] = 1.0

    def step(
        self,
        x_t: NDArray[np.float64],
        h_prev: NDArray[np.float64],
        c_prev: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        z = x_t @ self.W_xh + h_prev @ self.W_hh + self.b
        i, f, g, o = np.split(z, 4, axis=-1)
        i = 1.0 / (1.0 + np.exp(-i))   # sigmoid
        f = 1.0 / (1.0 + np.exp(-f))   # sigmoid
        g = np.tanh(g)
        o = 1.0 / (1.0 + np.exp(-o))   # sigmoid

        c_t = f * c_prev + i * g       # Hadamard products (pointwise)
        h_t = o * np.tanh(c_t)
        return h_t, c_t

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        batch = X.shape[0]
        h = np.zeros((batch, self.hidden_dim))
        c = np.zeros((batch, self.hidden_dim))
        H: list[NDArray[np.float64]] = []
        for t in range(X.shape[1]):
            h, c = self.step(X[:, t, :], h, c)
            H.append(h)
        return np.stack(H, axis=1)


# ---------------------------------------------------------------------------
# 3) GRU: reset y update gates (Cho et al., 2014)
# ---------------------------------------------------------------------------
class GRUCell:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(seed=42)
        self.hidden_dim = hidden_dim

        # Puertas reset (r) y update (z).
        self.W_xz = glorot_uniform(input_dim, 2 * hidden_dim, rng)
        self.W_hz = glorot_uniform(hidden_dim, 2 * hidden_dim, rng)

        # Candidato n.
        self.W_xn = glorot_uniform(input_dim, hidden_dim, rng)
        self.W_hn = glorot_uniform(hidden_dim, hidden_dim, rng)

    def step(self, x_t: NDArray[np.float64], h_prev: NDArray[np.float64]) -> NDArray[np.float64]:
        gates = x_t @ self.W_xz + h_prev @ self.W_hz
        z, r = np.split(gates, 2, axis=-1)
        z = 1.0 / (1.0 + np.exp(-z))   # update
        r = 1.0 / (1.0 + np.exp(-r))   # reset
        n = np.tanh(x_t @ self.W_xn + (r * h_prev) @ self.W_hn)
        return (1.0 - z) * h_prev + z * n

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        batch = X.shape[0]
        h = np.zeros((batch, self.hidden_dim))
        H: list[NDArray[np.float64]] = []
        for t in range(X.shape[1]):
            h = self.step(X[:, t, :], h)
            H.append(h)
        return np.stack(H, axis=1)


# ---------------------------------------------------------------------------
# Demo rápida: comparamos dimensionalidad y memoria.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)
    batch, time_steps, input_dim, hidden_dim = 4, 12, 8, 16

    X = rng.standard_normal((batch, time_steps, input_dim))

    rnn = VanillaRNNCell(input_dim, hidden_dim)
    lstm = LSTMCell(input_dim, hidden_dim)
    gru = GRUCell(input_dim, hidden_dim)

    out_rnn = rnn.forward(X)
    out_lstm = lstm.forward(X)
    out_gru = gru.forward(X)

    for name, out in [("Vanilla RNN", out_rnn), ("LSTM", out_lstm), ("GRU", out_gru)]:
        print(f"{name}: X {X.shape} -> H {out.shape}  (params={sum(p.size for p in (
            getattr(out_rnn, 'W_xh', lstm.W_xh if name=='LSTM' else gru.W_xz),
            getattr(out_rnn, 'W_hh', lstm.W_hh if name=='LSTM' else gru.W_hz),
        ))})")