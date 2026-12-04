import numpy as np

from minigpt.autograd.tensor import Tensor


def generate(
    model,
    start_token: int,
    vocab_size: int,
    max_new_tokens: int = 10
):
    generated = [start_token]

    for _ in range(max_new_tokens):
        last_token = generated[-1]
        one_hot = np.eye(vocab_size)[last_token]
        
        inputs = Tensor(one_hot.reshape(1, vocab_size))
        
        logits = model(inputs)
        
        probabilities = logits.softmax()
        
        next_token = int(np.argmax(probabilities.data))
        
        generated.append(next_token)

    return generated