import numpy as np


def sample_token(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None
) -> int:
    if temperature < 0:
        raise ValueError("Temperature cannot be negative")
        
    if top_k is not None:
        if not 1 <= top_k <= len(logits):
            raise ValueError("Invalid top_k value")    
    
    if temperature == 0:
        return int(np.argmax(logits))
    
    logits = logits / temperature
    
    top_indices = np.argsort(logits)[-top_k:]
    
    filtered_logits = np.full_like(logits, -np.inf)
    
    filtered_logits[top_indices] = logits[top_indices]
    
    logits = filtered_logits
        
    shifted = logits - np.max(logits)
    
    exps = np.exp(shifted)
    
    probabilities = exps / exps.sum()
    
    return int(np.random.choice(
        len(probabilities),
        p=probabilities
    ))