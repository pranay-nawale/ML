import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Load CSV file
data = pd.read_csv("linear_regression_data.csv")

# 2. Select features and target
X = data[['feature']]
y = data['target']

# 3. Create model
model = LinearRegression()

# 4. Train model
model.fit(X, y)

# 5. Predict
y_pred = model.predict(X)

# 6. Print results
print("Slope (m):", model.coef_[0])
print("Intercept (c):", model.intercept_)

# 7. Plot graph
plt.scatter(X, y)        # actual points
plt.plot(X, y_pred)      # regression line
plt.xlabel("Feature")
plt.ylabel("Target")
plt.title("Linear Regression using CSV")
plt.show()