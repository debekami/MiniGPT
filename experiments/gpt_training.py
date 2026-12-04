import numpy as np

from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.data.dataset import TextDataset
from minigpt.data.dataloader import DataLoader
from minigpt.autograd.tensor_optim import AdamW
from minigpt.training.gpt_trainer import GPTTrainer
from minigpt.generation.generator import generate

np.random.seed(42)

text = "kot pije mleko " * 20

tokenizer = Tokenizer()
tokenizer.fit(text)

tokens = tokenizer.encode(text)

dataset = TextDataset(
    tokens,
    context_length=8
)

dataloader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

model = GPT(
    vocab_size=tokenizer.vocab_size,
    context_length=8,
    embedding_dim=16,
    num_heads=4,
    num_layers=2
)

optimizer = AdamW(
    model.parameters(),
    learning_rate=0.003,
    weight_decay=0.01
)

trainer = GPTTrainer(model, optimizer)

print("Vocabulary size:", tokenizer.vocab_size)
print("Total tokens:", len(tokens))
print("Dataset size:", len(dataset))
print("Batches per epoch:", len(dataloader))

print("Total parameters:", sum(
    p.data.size for p in model.parameters()
))

print("\nTraining started:\n")

history = trainer.fit(
    dataloader,
    epochs=30
)

print("\nInitial loss:", history["loss"][0])
print("Final loss:", history["loss"][-1])

print("Final accuracy:", history["accuracy"][-1])

# Test modelu po treningu

prompt = "kot pije"

indices = np.array([
    tokenizer.encode(prompt)
])

logits = model(indices)

next_token = int(np.argmax(
    logits.data[0, -1, :]
))

print("\nPrompt:", repr(prompt))
print("Predicted next token:", repr(
    tokenizer.decode([next_token])
))

print("\nText generation:\n")

prompts = [
    "kot pije",
    "kot",
    "mleko",
    "pije"
]

for prompt in prompts:
    result = generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=50
    )

    print("Prompt:", repr(prompt))
    print("Generated:", repr(result))
    print()
    
from minigpt.serialization.checkpoint import (
    save_checkpoint,
    load_checkpoint
)

path = "checkpoints/minigpt-v1"

save_checkpoint(model, tokenizer, path)

loaded_model, loaded_tokenizer = load_checkpoint(path)

print("\nCheckpoint test:")

original_parameters = model.parameters()
loaded_parameters = loaded_model.parameters()

same_weights = (
    len(original_parameters) == len(loaded_parameters)
    and all(
        np.array_equal(a.data, b.data)
        for a, b in zip(
            original_parameters,
            loaded_parameters
        )
    )
)

print("Weights identical:", same_weights)

print(
    "Tokenizer identical:",
    tokenizer.char_to_id == loaded_tokenizer.char_to_id
)

prompt = "kot pije"

original_text = generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    temperature=0.0
)

loaded_text = generate(
    loaded_model,
    loaded_tokenizer,
    prompt,
    max_new_tokens=50,
    temperature=0.0
)

print("Original:", repr(original_text))
print("Loaded:", repr(loaded_text))

print("Generation identical:", original_text == loaded_text)