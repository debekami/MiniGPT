import numpy as np

from minigpt.nn.losses import mse, mse_derivative

class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        
    def train_step(self, inputs, target):
        prediction = self.model.forward(inputs)
        
        loss = mse(prediction, target)
        
        loss_gradient = mse_derivative(prediction, target)
        
        self.model.backward(loss_gradient)
        
        self.optimizer.step_model(self.model)
        
        return loss
    
    def fit(self, X, y, epochs=100, batch_size=1, shuffle=True):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0")
        if epochs <= 0:
            raise ValueError("Epochs size must be greater than 0")
        if X is None or y is None:
            raise ValueError("X and y cannot be None")
        if len(X) == 0:
            raise ValueError("X cannot be empty")
        if len(X) != len(y):
            raise ValueError("X and y must be same length")
        
        history = []

        for epoch in range(epochs):
            total_loss = 0.0
            total_samples = 0
            
            if shuffle:
                indices = np.random.permutation(len(X))
                X_epoch = X[indices]
                y_epoch = y[indices]
            else:
                X_epoch = X
                y_epoch = y

            for i in range(0, len(X), batch_size):
                batch_X = X_epoch[i:i + batch_size]

                batch_y = y_epoch[i:i + batch_size]

                loss = self.train_step(batch_X, batch_y)

                total_loss += loss * len(batch_X)

                total_samples += len(batch_X)

            epoch_loss = total_loss / total_samples
            history.append(epoch_loss)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch: {epoch + 1} | Loss: {epoch_loss:.6e}")

        return history