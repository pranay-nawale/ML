import numpy as np

# Step 1: Input (AND gate)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Step 2: Target output
y = np.array([0, 0, 0, 1])

# Step 3: Initialize weights & bias
w = np.zeros(2)
b = 0
learning_rate = 0.1

# Step 4: Activation function
def activation(z):
    return 1 if z >= 0 else 0

# Step 5: Training
for epoch in range(10):
    for i in range(len(X)):
        z = np.dot(w, X[i]) + b
        y_pred = activation(z)
        
        # Update rule
        w = w + learning_rate * (y[i] - y_pred) * X[i]
        b = b + learning_rate * (y[i] - y_pred)

# Step 6: Output
print("Final Weights:", w)
print("Final Bias:", b)

print("\nPredictions:")
for i in range(len(X)):
    z = np.dot(w, X[i]) + b
    print(X[i], "->", activation(z))