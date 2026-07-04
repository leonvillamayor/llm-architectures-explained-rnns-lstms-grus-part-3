class RNNTrainer:
    def __init__(self, model, lr=1e-2, patience=10, clip=5.0):
        self.model, self.lr = model, lr
        self.patience, self.clip = patience, clip
        self.best_loss, self.wait = np.inf, 0
        self.log = []

    def fit(self, X_train, y_train, X_val, y_val, epochs=200):
        for epoch in range(epochs):
            train_loss = self._train_epoch(X_train, y_train)
            val_loss = self._eval(X_val, y_val)
            self.log.append((epoch, train_loss, val_loss))
            if val_loss < self.best_loss:
                self.best_loss, self.wait = val_loss, 0
                self._save_checkpoint()
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    print(f"Early stop en epoch {epoch}")
                    break