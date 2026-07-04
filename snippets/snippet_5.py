"""
Vanishing & Exploding Gradients en RNNs: una demostración numérica con NumPy.

Este script entrena un RNN "vanilla" muy pequeño sobre secuencias sintéticas
y muestra cómo los gradientes de BPTT crecen o se desvanecen según la
inicialización de pesos. Luego contrasta tres estrategias de mitigación:

  1) Inicialización identidad/escala (Xavier-like): mantiene gradientes estables.
  2) Gradient clipping por norma: recorta explosiones.
  3) Reemplazo por LSTM: las puertas mantienen un "carry" del gradiente.

Requisitos: numpy >= 1.24, matplotlib >= 3.7 (solo para el gráfico final).
Ejecutar: python vanishing_exploding_rnn.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt

RNG = np.random.default_rng(seed=42)


# ---------------------------------------------------------------------------
# 1. RNN "vanilla" minimalista: solo lo necesario para ver BPTT en acción.
# ---------------------------------------------------------------------------
class VanillaRNN:
    """Un RNN de una capa oculta con tanh. Sin sesgos para aislar el efecto
    de los pesos en el flujo del gradiente a través del tiempo."""

    def __init__(self, input_dim: int, hidden_dim: int, scale: float = 1.0):
        # Una sola matriz recurrente W_hh concentra TODO el problema de BPTT.
        self.W_xh = RNG.normal(0.0, scale, (input_dim, hidden_dim))
        self.W_hh = RNG.normal(0.0, scale, (hidden_dim, hidden_dim))
        self.W_hy = RNG.normal(0.0, scale, (hidden_dim, 1))

    def forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """X tiene forma (T, input_dim). Devuelve (hiddens, outputs)."""
        hiddens: list[np.ndarray] = []
        outputs: list[np.ndarray] = []
        h = np.zeros(self.W_hh.shape[0])
        for x in X:
            h = np.tanh(x @ self.W_xh + h @ self.W_hh)
            y = h @ self.W_hy
            hiddens.append(h)
            outputs.append(y)
        return hiddens, outputs

    def loss(self, y_pred: list[np.ndarray], y_true: np.ndarray) -> float:
        err = np.concatenate(y_pred) - y_true
        return float(0.5 * np.mean(err * err))

    def bptt_grad_norms(
        self, X: np.ndarray, y_true: np.ndarray
    ) -> list[float]:
        """Calcula ||dL/dh_t|| durante el backward, recorriendo el tiempo
        hacia atrás. Esto es justo lo que muestra el problema."""
        hiddens, outputs = self.forward(X)
        T = len(hiddens)

        # dL/dy_t -> dL/dh_t en la cabeza
        ys = np.concatenate(outputs).reshape(-1)
        dL_dy = (ys - y_true).reshape(-1, 1) / T
        dL_dh = self.W_hy @ np.atleast_1d(dL_dy.mean())  # simplificación agregada

        norms: list[float] = []
        for t in reversed(range(T)):
            # Jacobiano de tanh: diag(1 - h_t^2)
            jac_tanh = np.diag(1.0 - hiddens[t] ** 2)
            # dL/dh_t se propaga multiplicando por W_hh^T y por el jacobiano
            dL_dh = (dL_dh @ self.W_hh) @ jac_tanh
            norms.append(float(np.linalg.norm(dL_dh)))

        norms.reverse()
        return norms


# ---------------------------------------------------------------------------
# 2. Tarea sintética: predecir una senoide a partir de su historia.
# ---------------------------------------------------------------------------
def make_sine_sequence(n_steps: int = 200) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 4 * np.pi, n_steps + 1)
    s = np.sin(t)
    X = s[:-1].reshape(-1, 1)
    y = s[1:]
    return X, y


# ---------------------------------------------------------------------------
# 3. Experimento: cómo cambia la magnitud de los gradientes con la escala.
# ---------------------------------------------------------------------------
def experiment_gradient_flow() -> None:
    X, y = make_sine_sequence(n_steps=120)
    scales = [0.5, 1.0, 1.5]  # <- escala de inicialización de W_hh

    plt.figure(figsize=(8, 4))
    for s in scales:
        rnn = VanillaRNN(input_dim=1, hidden_dim=16, scale=s)
        norms = rnn.bptt_grad_norms(X, y)
        plt.plot(norms, label=f"scale={s} (W_hh max={np.abs(rnn.W_hh).max():.2f})")

    plt.yscale("log")
    plt.xlabel("Paso temporal t")
    plt.ylabel("||dL/dh_t||")
    plt.title("Flujo del gradiente en BPTT — sin mitigación")
    plt.legend()
    plt.tight_layout()
    plt.savefig("bptt_gradient_flow.png", dpi=120)
    print("→ Figura guardada: bptt_gradient_flow.png")


# ---------------------------------------------------------------------------
# 4. Mitigación 1: Gradient clipping por norma global.
# ---------------------------------------------------------------------------
def with_gradient_clipping(grads: list[np.ndarray], max_norm: float) -> list[np.ndarray]:
    """Recorta TODOS los gradientes proporcionalmente si la norma total
    excede `max_norm`. Clip por valor no sirve aquí porque el problema
    es de magnitud agregada."""
    total_norm = math.sqrt(sum(np.sum(g * g) for g in grads))
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        grads = [g * clip_coef for g in grads]
    return grads


# ---------------------------------------------------------------------------
# 5. Mitigación 2: LSTM — las puertas atenúan la multiplicación en cadena.
# ---------------------------------------------------------------------------
class TinyLSTM:
    """Versión ultra-simplificada: solo la "celda de memoria" C_t que se
    transporta con suma (no con multiplicación), evitando el encadenamiento
    de Jacobianos."""

    def __init__(self, dim: int, scale: float = 0.1):
        self.W = RNG.normal(0.0, scale, (dim, 4 * dim))
        self.U = RNG.normal(0.0, scale, (dim, 4 * dim))

    def step(self, x_t: np.ndarray, h: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.tanh(x_t @ self.W + h @ self.U)
        i, f, o, g = np.split(z, 4)
        i = 1.0 / (1.0 + np.exp(-i))   # input gate
        f = 1.0 / (1.0 + np.exp(-f))   # forget gate
        o = 1.0 / (1.0 + np.exp(-o))   # output gate
        c_next = f * c + i * np.tanh(g)
        h_next = o * np.tanh(c_next)
        return h_next, c_next


# ---------------------------------------------------------------------------
# 6. Recomendaciones accionables (resumen imprimible).
# ---------------------------------------------------------------------------
def print_takeaways() -> None:
    msg = """
    Resumen — por qué tu RNN no aprende (y cómo arreglarlo)
    -------------------------------------------------------
    • Escala de W_hh < 1  → gradientes se desvanecen (vanishing).
    • Escala de W_hh > 1  → gradientes explotan (exploding).
    • Escala de W_hh ≈ 1 con inicialización tipo Xavier/Orthogonal es estable.

    Mitigaciones prácticas:
      1. Gradient clipping por norma (max_norm ~ 1–5) — barato, eficaz contra explosiones.
      2. Inicialización orthogonal o Xavier para W_hh — combate ambos problemas.
      3. Cambiar el RNN vanilla por LSTM/GRU — el "carry" aditivo de la celda evita
         que el gradiente tenga que multiplicarse por un Jacobiano en cada paso.
      4. (Opcional) Layer normalization, para redes más profundas.
    """
    print(msg)


if __name__ == "__main__":
    experiment_gradient_flow()
    print_takeaways()