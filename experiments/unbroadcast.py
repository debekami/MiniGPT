import numpy as np

from minigpt.autograd.utils import unbroadcast

gradient = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
])

shapes = [
    (3,),
    (2, 1),
    (1, 3),
    (),
    (2, 3)
]

for shape in shapes:
    result = unbroadcast(gradient, shape)

    print("Target shape:", shape)
    print("Result:", result)
    print("Result shape:", result.shape)
    print()