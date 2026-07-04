import numpy as np

def forget_gate(x_t, h_prev, W_f, b_f):
    concat = np.concatenate([h_prev, x_t], axis=0)
    return 1.0 / (1.0 + np.exp(-(W_f @ concat + b_f)))