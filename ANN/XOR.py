
import numpy as np
import matplotlib.pyplot as plt

# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

Y = np.array([[0], [1], [1], [0]], dtype=float)

# Initialize Network
np.random.seed(1)

W1 = np.random.uniform(-1, 1, (2, 4))
b1 = np.zeros((1, 4))

W2 = np.random.uniform(-1, 1, (4, 1))
b2 = np.zeros((1, 1))

learning_rate = 1.0
epochs = 10000

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

loss_history = []

# Training
for epoch in range(epochs):

    # Forward Propagation
    hidden = sigmoid(np.dot(X, W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)

    # Backpropagation
    error = output - Y

    dW2 = np.dot(hidden.T, error) / len(X)
    db2 = np.mean(error, axis=0, keepdims=True)

    hidden_error = np.dot(error, W2.T)
    hidden_delta = hidden_error * hidden * (1-hidden)

    dW1 = np.dot(X.T, hidden_delta) / len(X)
    db1 = np.mean(hidden_delta, axis=0, keepdims=True)

    # Update weights
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Calculate loss
    h = sigmoid(np.dot(X, W1) + b1)
    out = sigmoid(np.dot(h, W2) + b2)

    loss = np.mean((Y-out)**2)
    loss_history.append(loss)

    if (epoch+1) % 1000 == 0:
        print("Epoch:", epoch+1, "Loss:", round(loss, 6))

# Testing
print("\nXOR GATE RESULTS")

hidden = sigmoid(np.dot(X, W1) + b1)
output = sigmoid(np.dot(hidden, W2) + b2)

for i in range(len(X)):
    print(X[i], "=", int(output[i][0] >= 0.5),
          "Probability:", round(output[i][0], 4))

print("\nInput to Hidden Weights:")
print(W1)

print("\nHidden to Output Weights:")
print(W2)

# Learning Curve
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.title("XOR Learning Curve")
plt.grid()
plt.show()
