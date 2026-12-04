from minigpt.autograd.value import Value


def mse(predictions, targets):
    total_loss = Value(0.0)
    
    for prediction, target in zip(predictions, targets):
        total_loss += (prediction - target) ** 2
        
    return total_loss / len(predictions)