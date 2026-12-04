import numpy as np

from minigpt.nn.neuron import Neuron
from minigpt.optim.sgd import SGD
from minigpt.nn.losses import mse, mse_derivative

neuron = Neuron(input_size=1)
neuron.weights = np.array([1.4])

inputs = np.array([5])
target = 10.0

epochs = 20

optimizer = SGD(learning_rate=0.01)

for epoch in range(epochs):
    prediction = neuron.forward(inputs)

    loss_gradient = mse_derivative(prediction, target)
    weight_gradients, bias_gradient = neuron.backward(loss_gradient)
    
    neuron.weights = optimizer.step(
        neuron.weights, weight_gradients
    )
    
prediction = neuron.forward(inputs)

loss = mse(prediction, target)
    

print("Weight: ", neuron.weights)
print("Prediction: ", prediction)
print("Loss: ", loss)