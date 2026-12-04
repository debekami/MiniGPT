from minigpt.tokenizer.bpe import (
    get_pair_stats,
    merge_pair,
    BPETokenizer
)

tokens = [1, 2, 1, 2, 3, 1, 2]

stats = get_pair_stats(tokens)

print("Original tokens:", tokens)
print("Pair statistics:", stats)

best_pair = max(stats, key=stats.get)

print("Best pair:", best_pair)
print("Occurrences:", stats[best_pair])

merged = merge_pair(tokens, best_pair, 4)

print("Merged tokens:", merged)

print("\nCorrect statistics:", stats == {
    (1, 2): 3,
    (2, 1): 1,
    (2, 3): 1,
    (3, 1): 1
})

print("Correct merge:", merged == [4, 4, 3, 4])

# Edge cases

print("Empty input:", merge_pair([], (1, 2), 4))

print("Single token:", merge_pair([1], (1, 2), 4))

print("Overlapping pairs:",
    merge_pair([1, 1, 1], (1, 1), 4)
)

# Initial vocabulary
vocab = {
    0: "a",
    1: "b",
    2: "c"
}

# Training sequence
tokens = [0, 1, 0, 1, 2, 0, 1]

# Initialize tokenizer
tokenizer = BPETokenizer(vocab)

# Train tokenizer
result = tokenizer.train(tokens, vocab_size=6)

# Display results
print("Original tokens:", tokens)
print("Merged tokens:", result)
print("Final vocabulary:", tokenizer.vocab)
print("Learned merges:", tokenizer.merges)

# Validation
print("\nValidation:")
print("Correct vocabulary size:", len(tokenizer.vocab) == 6)
print("Correct number of merges:", len(tokenizer.merges) == 3)
print("Correct output:", result == [5, 3])