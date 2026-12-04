import numpy as np

from minigpt.nn.losses import mse, mse_derivative
from minigpt.nn.neuron import Neuron
from minigpt.optim.sgd import SGD
from minigpt.training.trainer import Trainer

neuron = Neuron(input_size=1)

optimizer = SGD(learning_rate=0.01)

trainer = Trainer(neuron, optimizer)

print(trainer.model is neuron)
print(trainer.optimizer is optimizer)

X = np.array([
    [0],
    [1],
    [2],
    [3],
    [4],
    [5]
])

y = np.array([5, 8, 11, 14, 17, 20])

for inputs, target in zip(X, y):
    print(inputs, target)
    
epochs = 500
    
# for epoch in range(epochs):
#     losses = []
#     for inputs, target in zip(X, y):
#         prediction = neuron.forward(inputs)
        
#         loss = mse(prediction, target)
#         losses.append(loss)

#         loss_gradient = mse_derivative(prediction, target)

#         weight_gradients, bias_gradient = neuron.backward(loss_gradient)

#         neuron.weights = optimizer.step(
#             neuron.weights, weight_gradients
#         )

#         neuron.bias = optimizer.step(
#             neuron.bias, bias_gradient
#         )
        
#     epoch_loss = np.mean(losses)

#     # print(f"Epoch: {epoch + 1} | Loss: {epoch_loss:.10f}")

history = trainer.fit(X, y, epochs=500)

print("Weights:", neuron.weights)
print("Bias:", neuron.bias)
print("Prediction:", neuron.forward(np.array([10])))

print("First loss:", history[0])
print("Last loss:", history[-1])
print("History length:", len(history))
        
# print("Weights:", neuron.weights)
# print("Bias:", neuron.bias)

# print("Prediction:", neuron.forward(np.array([10])))