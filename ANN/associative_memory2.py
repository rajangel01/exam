
import numpy as np

# Stored patterns (-1 and +1)
patterns = np.array([
    [1, 1, -1, -1],
    [1, -1, 1, -1]
])

# Hebbian learning: calculate weight matrix
n = patterns.shape[1]
weights = np.zeros((n, n))

for pattern in patterns:
    weights += np.outer(pattern, pattern)

# No self-connections
np.fill_diagonal(weights, 0)

weights = weights / n

print("Weight Matrix:")
print(weights)

# Recall function
def recall(input_pattern, weights, steps=10):
    state = input_pattern.copy()

    for _ in range(steps):
        for i in range(len(state)):
            net = np.dot(weights[i], state)
            state[i] = 1 if net >= 0 else -1

    return state

# Noisy input
noisy_pattern = np.array([-1, 1, -1, -1])

print("\nNoisy Input:")
print(noisy_pattern)

recalled = recall(noisy_pattern, weights)

print("\nRecalled Pattern:")
print(recalled)
