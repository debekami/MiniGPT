from minigpt.autograd.losses import mse


class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def train_step(self, X, y):
        predictions = []
        
        for x in X:
            prediction = self.model.forward(x)[0]
            predictions.append(prediction)
            
        loss = mse(predictions, y)
        
        loss.backward()
        
        self.optimizer.step()
        
        return loss.data
    
    def fit(self, X, y, epochs=1000, verbose=True):
        history = []
        
        for epoch in range(epochs):
            loss = self.train_step(X, y)
            history.append(loss)
            
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch: {epoch + 1} | Loss: {loss:.6e}")
                
        return history