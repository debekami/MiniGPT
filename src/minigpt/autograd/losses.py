from minigpt.autograd.value import Value


def mse(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same length")
    if len(predictions) == 0:
        raise ValueError("Predictions and targets cannot be empty")

    total_loss = Value(0.0)
    
    for prediction, target in zip(predictions, targets):
        total_loss += (prediction - target) ** 2
        
    return total_loss / len(predictions)
