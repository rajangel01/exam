
import numpy as np
import matplotlib.pyplot as plt

# XOR Training Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

Y = np.array([[0], [1], [1], [0]], dtype=float)

# Network Parameters
np.random.seed(1)
input_neurons = 2
hidden_neurons = 4
output_neurons = 1

learning_rate = 1.0
epochs = 500

# Initialize weights and biases
W1 = np.random.uniform(-1, 1, (2, 4))
b1 = np.random.uniform(-1, 1, (1, 4))

W2 = np.random.uniform(-1, 1, (4, 1))
b2 = np.random.uniform(-1, 1, (1, 1))

# Sigmoid Activation Function
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

# Store learning curve
loss_history = []

# Training
for epoch in range(1, epochs + 1):

    # Forward Propagation
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    predicted_output = sigmoid(final_input)

    # Binary Cross Entropy Backpropagation
    output_error = predicted_output - Y

    dW2 = np.dot(hidden_output.T, output_error) / len(X)
    db2 = np.mean(output_error, axis=0, keepdims=True)

    hidden_error = np.dot(output_error, W2.T)
    hidden_delta = hidden_error * hidden_output * (1-hidden_output)

    dW1 = np.dot(X.T, hidden_delta) / len(X)
    db1 = np.mean(hidden_delta, axis=0, keepdims=True)

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Calculate loss after updating weights
    h = sigmoid(np.dot(X, W1) + b1)
    out = sigmoid(np.dot(h, W2) + b2)

    loss = -np.mean(
        Y * np.log(out + 1e-12) +
        (1-Y) * np.log(1-out + 1e-12)
    )

    loss_history.append(loss)

    # Display results after every 100 epochs
    if epoch % 100 == 0:

        print("\nEpoch:", epoch)

        print("Predicted Output:")
        print(np.round(out, 4))

        print("Classification:")
        print((out >= 0.5).astype(int))

        print("Loss:", round(loss, 6))

        print("\nInput-Hidden Weights:")
        print(np.round(W1, 4))

        print("\nHidden Layer Bias:")
        print(np.round(b1, 4))

        print("\nHidden-Output Weights:")
        print(np.round(W2, 4))

        print("\nOutput Bias:")
        print(np.round(b2, 4))

# Final Testing
print("\nFINAL TEST RESULTS")

h = sigmoid(np.dot(X, W1) + b1)
final_output = sigmoid(np.dot(h, W2) + b2)

print("Actual Output:")
print(Y)

print("Predicted Output:")
print(np.round(final_output, 4))

print("Binary Output:")
print((final_output >= 0.5).astype(int))

accuracy = np.mean(
    (final_output >= 0.5).astype(int) == Y
) * 100

print("Accuracy:", accuracy, "%")

# Draw Learning Curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs+1), loss_history)

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.title("Learning Curve for XOR using ANN")

plt.grid(True)
plt.show()
