dW_xh += x_t.T @ dh_t
dW_hh += h_{t-1}.T @ dh_t
# luego: W_xh -= lr * dW_xh  (o paso de Adam)