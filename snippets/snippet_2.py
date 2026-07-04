h = np.zeros((batch, hidden_size))
for t in range(T):
    h = np.tanh(X[:, t] @ W_xh + h @ W_hh + b_h)
    Y_pred[:, t] = h @ W_ho + b_o