import numpy as np

from minigpt.nn.layers import Dense
from minigpt.nn.activations import relu, relu_derivative
from minigpt.nn.losses import mse, mse_derivative
from minigpt.optim.sgd import SGD
from minigpt.nn.initializers import he_normal

np.random.seed(42)

layer1 = Dense(input_size=1, output_size=4)
layer2 = Dense(input_size=4, output_size=1)

layer1.weights = he_normal(1, 4)

optimizer = SGD(learning_rate=0.01)

X = np.array([
    [-2.0],
    [-1.0],
    [0.0],
    [1.0],
    [2.0]
])

y = np.array([
    [4.0],
    [1.0],
    [0.0],
    [1.0],
    [4.0]
])

epochs = 1000

for epoch in range(epochs):
    losses = []

    for inputs, target in zip(X, y):
        # Forward
        
        hidden = layer1.forward(inputs)
        activated = relu(hidden)
        output = layer2.forward(activated)


        # Loss i loss gradient
        loss = mse(output, target)
        loss_gradient = mse_derivative(output, target)


        # Backward
        da = layer2.backward(loss_gradient)

        dz = da * relu_derivative(hidden)

        dx = layer1.backward(dz)

        # Aktualizacja parametrów
        
        layer1.weights = optimizer.step(
            layer1.weights, layer1.weight_gradients
        )
        layer1.bias = optimizer.step(
            layer1.bias, layer1.bias_gradients
        )

        layer2.weights = optimizer.step(
            layer2.weights, layer2.weight_gradients
        )
        layer2.bias = optimizer.step(
            layer2.bias, layer2.bias_gradients
        )
        
        losses.append(loss)


    epoch_loss = np.mean(losses)

    if (epoch + 1) % 100 == 0:
        print(f"Epoch: {epoch + 1} | Loss: {epoch_loss:.6e}")
        
        
for inputs, target in zip(X, y):
    hidden = layer1.forward(inputs)
    activated = relu(hidden)
    output = layer2.forward(activated)

    print(f"Input: {inputs} | Target: {target} | Prediction: {output}")
    
print("Layer 1 weights:", layer1.weights)
print("Layer 1 bias:", layer1.bias)

print("Layer 2 weights:", layer2.weights)
print("Layer 2 bias:", layer2.bias)