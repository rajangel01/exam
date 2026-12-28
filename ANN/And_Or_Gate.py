
import numpy as np

# AND Gate Training Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

AND_Y = np.array([0, 0, 0, 1])

# OR Gate Training Dataset
OR_Y = np.array([0, 1, 1, 1])

# Perceptron Training Function
def train_perceptron(X, Y, learning_rate=0.1, epochs=20):

    weights = np.zeros(2)
    bias = 0

    for epoch in range(epochs):
        for i in range(len(X)):

            net = np.dot(X[i], weights) + bias
            output = 1 if net > 0 else 0

            error = Y[i] - output

            weights += learning_rate * error * X[i]
            bias += learning_rate * error

    return weights, bias

# Prediction Function
def predict(X, weights, bias):
    result = []

    for x in X:
        net = np.dot(x, weights) + bias
        output = 1 if net > 0 else 0
        result.append(output)

    return result

# Train AND Gate
and_weights, and_bias = train_perceptron(X, AND_Y)

# Train OR Gate
or_weights, or_bias = train_perceptron(X, OR_Y)

# Display AND Gate Results
print("AND GATE")
print("Weights:", and_weights)
print("Bias:", and_bias)

for i in range(len(X)):
    print(X[i], "=", predict(
        [X[i]], and_weights, and_bias
    )[0])

# Display OR Gate Results
print("\nOR GATE")
print("Weights:", or_weights)
print("Bias:", or_bias)

for i in range(len(X)):
    print(X[i], "=", predict(
        [X[i]], or_weights, or_bias
    )[0])
