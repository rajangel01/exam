
import numpy as np

# Define two patterns using bipolar values
pattern1 = np.array([1, 1, -1, -1])
pattern2 = np.array([1, -1, 1, -1])

# Combine patterns
patterns = np.array([pattern1, pattern2])

# Number of neurons
N = 4

# Initialize weight matrix
W = np.zeros((N, N))

# Hebbian Learning
for pattern in patterns:
    W += np.outer(pattern, pattern) / N

# Remove self-connections
np.fill_diagonal(W, 0)

print("Weight Matrix:")
print(W)

# Activation Function
def activation(x):
    return 1 if x >= 0 else -1

# Recall Function
def recall(input_pattern, W, iterations=10):

    state = input_pattern.copy()

    for iteration in range(iterations):

        for i in range(len(state)):

            net = np.dot(W[i], state)
            state[i] = activation(net)

        print("Iteration", iteration+1, ":", state)

    return state

# Noisy Input Pattern
noisy_pattern = np.array([-1, 1, -1, -1])

print("\nNoisy Input Pattern:")
print(noisy_pattern)

# Recall stored pattern
recalled_pattern = recall(noisy_pattern, W)

print("\nRecalled Pattern:")
print(recalled_pattern)

# Display stored patterns
print("\nStored Pattern 1:")
print(pattern1)

print("\nStored Pattern 2:")
print(pattern2)
