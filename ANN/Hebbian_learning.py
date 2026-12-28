
import numpy as np

# Input patterns
X = np.array([
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

# Target output
Y = np.array([1, -1, -1, 1])

# Initialize weights
weights = np.zeros(2)
bias = 0

learning_rate = 1

# Hebbian learning
for i in range(len(X)):

    for j in range(len(weights)):
        weights[j] += learning_rate * X[i][j] * Y[i]

    bias += learning_rate * Y[i]

print("Final Weights:", weights)
print("Final Bias:", bias)

# Testing
print("\nHebbian Learning Output")

for i in range(len(X)):
    net = np.dot(X[i], weights) + bias
    output = 1 if net >= 0 else -1

    print(X[i], "=", output)
