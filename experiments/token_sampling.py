import numpy as np

from minigpt.generation.sampling import sample_token

np.random.seed(42)

logits = np.array([4.0, 3.0, 2.0, 1.0, 0.0])

configurations = [
    (0.0, None),
    (0.5, None),
    (1.0, None),
    (2.0, None),
    (1.0, 2),
    (1.0, 1)
]

for temperature, top_k in configurations:
    samples = [
        sample_token(
            logits,
            temperature=temperature,
            top_k=top_k
        )
        for _ in range(10000)
    ]

    counts = np.bincount(
        samples,
        minlength=len(logits)
    )

    frequencies = counts / len(samples)

    print(f"Temperature: {temperature}")
    print(f"Top-K: {top_k}")
    print("Counts:", counts)
    print("Frequencies:", frequencies)
    print()