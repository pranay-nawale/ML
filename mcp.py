import numpy as np

# Step 1: Inputs
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Step 2: Weights
w = np.array([1, 1])

# Step 3: Threshold
threshold = 2

# Step 4: MCP Function
def mcp_neuron(x):
    summation = np.dot(x, w)
    if summation >= threshold:
        return 1
    else:
        return 0

# Step 5: Output
print("MCP Model (AND Gate):\n")
for i in X:
    print(i, "->", mcp_neuron(i))