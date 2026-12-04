from minigpt.tokenizer.character import Tokenizer
from minigpt.data.dataset import TextDataset

text = "kot pije mleko"

tokenizer = Tokenizer()
tokenizer.fit(text)

tokens = tokenizer.encode(text)

dataset = TextDataset(
    tokens,
    context_length=4
)

print("Total tokens:", len(tokens))
print("Dataset size:", len(dataset))

for i in range(len(dataset)):
    x, y = dataset[i]

    print(f"\nExample {i}:")
    print("Input IDs:", x)
    print("Target IDs:", y)

    print("Input text:", repr(tokenizer.decode(x)))
    print("Target text:", repr(tokenizer.decode(y)))