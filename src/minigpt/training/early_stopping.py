class EarlyStopping:
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.reset()

    def reset(self):
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, loss: float):
        improved = loss < self.best_loss - self.min_delta

        if improved:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return improved