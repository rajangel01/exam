
import numpy as np
import matplotlib.pyplot as plt

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

np.random.seed(42)

W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 10000
loss_history = []

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

for epoch in range(epochs):

    # Forward propagation
    hidden = sigmoid(np.dot(X, W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)

    # Calculate mean squared error
    error = Y - output
    loss = np.mean(error ** 2)
    loss_history.append(loss)

    # Backward propagation
    output_delta = error * sigmoid_derivative(output)

    hidden_error = np.dot(output_delta, W2.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden)

    # Update weights and biases
    W2 += learning_rate * np.dot(hidden.T, output_delta)
    b2 += learning_rate * np.sum(output_delta, axis=0, keepdims=True)

    W1 += learning_rate * np.dot(X.T, hidden_delta)
    b1 += learning_rate * np.sum(hidden_delta, axis=0, keepdims=True)

# Final output
print("Final Predictions:")

for i in range(len(X)):
    hidden = sigmoid(np.dot(X[i:i+1], W1) + b1)
    result = sigmoid(np.dot(hidden, W2) + b2)

    print(X[i], "=", result[0, 0],
          "Class:", int(result[0, 0] >= 0.5))

print("Final Weights:")
print(W1)
print(W2)

# Learning curve
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.title("Backpropagation Learning Curve")
plt.show()
