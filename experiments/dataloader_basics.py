from minigpt.tokenizer.character import Tokenizer
from minigpt.data.dataset import TextDataset
from minigpt.data.dataloader import DataLoader

text = "kot pije mleko"

tokenizer = Tokenizer()
tokenizer.fit(text)

tokens = tokenizer.encode(text)

dataset = TextDataset(
    tokens,
    context_length=4
)

dataloader = DataLoader(
    dataset,
    batch_size=3,
    shuffle=False
)

print("Dataset size:", len(dataset))
print("Number of batches:", len(dataloader))

for i, (x, y) in enumerate(dataloader):
    print(f"\nBatch {i + 1}:")

    print("Input:")
    print(x)

    print("Targets:")
    print(y)

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)