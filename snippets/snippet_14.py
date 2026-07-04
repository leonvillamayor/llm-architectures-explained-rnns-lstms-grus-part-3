# Pseudocódigo NumPy de un timestep del GRU
z_t = sigmoid(W_z @ [h_{t-1}, x_t] + b_z)   # update gate
r_t = sigmoid(W_r @ [h_{t-1}, x_t] + b_r)   # reset gate
h_tilde = tanh(W_h @ [r_t * h_{t-1}, x_t] + b_h)  # candidate
h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde   # mezcla