
import numpy as np

X = np.array([[0], [1]])
Y = np.array([1, 0])

weight = 0.0
bias = 0.0
learning_rate = 0.1
epochs = 20

def activation(net):
    return 1 if net >= 0 else 0

for epoch in range(epochs):
    for i in range(len(X)):
        net = X[i][0] * weight + bias
        output = activation(net)

        error = Y[i] - output

        weight += learning_rate * error * X[i][0]
        bias += learning_rate * error

print("NOT Gate Output")

for i in range(len(X)):
    net = X[i][0] * weight + bias
    output = activation(net)
    print(X[i][0], "=", output)

print("Weight:", weight)
print("Bias:", bias)
