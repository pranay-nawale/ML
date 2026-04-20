import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.svm import SVC

# 1. Load dataset
data = datasets.load_iris()
X = data.data[:, :2]
y = data.target

# 👉 Only 2 classes ghetoy (0 and 1)
X = X[y != 2]
y = y[y != 2]

# 2. Train model
model = SVC(kernel='linear')
model.fit(X, y)

# 3. Plot points
plt.scatter(X[:, 0], X[:, 1], c=y)

# 4. Mesh grid
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

xx = np.linspace(xlim[0], xlim[1], 30)
yy = np.linspace(ylim[0], ylim[1], 30)
YY, XX = np.meshgrid(yy, xx)

xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z = model.decision_function(xy)

# ✅ Now reshape works
Z = Z.reshape(XX.shape)

# 5. Plot boundary
ax.contour(XX, YY, Z)

# 6. Support vectors
ax.scatter(model.support_vectors_[:, 0],
           model.support_vectors_[:, 1],
           s=100, facecolors='none')

plt.title("SVM Visualization (2 Classes)")
plt.show()