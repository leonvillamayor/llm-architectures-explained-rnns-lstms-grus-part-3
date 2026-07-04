class LSTMCell:
    def __init__(self, input_size, hidden_size):
        self.W = np.random.randn(input_size, 4*hidden_size) * 0.01
        self.U = np.random.randn(hidden_size, 4*hidden_size) * 0.01
        self.b = np.zeros(4*hidden_size)
        self.h, self.c = np.zeros(hidden_size), np.zeros(hidden_size)

    def forward(self, x_t):
        z = x_t @ self.W + self.h @ self.U + self.b
        i, f, o, g = np.split(z, 4, axis=-1)
        i, f, o = sigmoid(i), sigmoid(f), sigmoid(o)
        g = np.tanh(g)
        self.c = f * self.c + i * g
        self.h = o * np.tanh(self.c)
        return self.h