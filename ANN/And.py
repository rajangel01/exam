
import numpy as np

# AND gate input and target
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([0, 0, 0, 1])

# Initialize weights and bias
weights = np.zeros(2)
bias = 0
learning_rate = 0.1
epochs = 20

# Step activation function
def activation(net):
    return 1 if net >= 0 else 0

# Perceptron training
for epoch in range(epochs):
    for i in range(len(X)):
        net = np.dot(X[i], weights) + bias
        output = activation(net)

        error = Y[i] - output

        weights = weights + learning_rate * error * X[i]
        bias = bias + learning_rate * error

# Testing
print("AND Gate Output")
for i in range(len(X)):
    net = np.dot(X[i], weights) + bias
    output = activation(net)
    print(X[i], "=", output)

print("Final Weights:", weights)
print("Final Bias:", bias)
