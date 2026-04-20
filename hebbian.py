import numpy as np

# Input patterns (bipolar form: -1, 1)
X = np.array([
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

# Target output (example: AND logic in bipolar form)
Y = np.array([1, -1, -1, -1])

# Initialize weights
w = np.zeros(X.shape[1])

# Training using Hebbian rule
for i in range(len(X)):
    w = w + X[i] * Y[i]

print("Final Weights:", w)

# Testing
def predict(x):
    return 1 if np.dot(w, x) >= 0 else -1

print("\nTesting:")
for i in range(len(X)):
    print(X[i], "->", predict(X[i]))
    