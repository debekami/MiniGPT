import numpy as np
from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.generation.sampling import sample_token
from minigpt.autograd.grad_mode import no_grad


def generate(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.0,
    top_k: int | None = None
):
    generated = tokenizer.encode(prompt)
    
    if not generated:
        raise ValueError("Prompt cannot be empty")
    
    # Dropout should be disabled while generating tokens.
    model.set_training(False)
    xp = get_xp()

    with no_grad():
        for _ in range(max_new_tokens):
            context = generated[-model.context_length:]
            
            inputs = np.array([context], dtype=np.int64)
            
            logits = model(inputs)
            
            next_logits = logits.data[0, -1, :]
            if hasattr(xp, "asnumpy"):
                next_logits = xp.asnumpy(next_logits)
            
            next_token = sample_token(
                next_logits,
                temperature=temperature,
                top_k=top_k
            )
            
            generated.append(next_token)
        
    return tokenizer.decode(generated)
