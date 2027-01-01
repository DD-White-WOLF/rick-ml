import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("housing.csv").dropna()

X = data.drop(columns=["median_house_value", "ocean_proximity"])
y = data["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")
print("R2 Score:", round(model.score(X_test, y_test), 4))

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(
    n_estimators=50,
    random_state=42
)

forest.fit(X_train, y_train)

predictions = forest.predict(X_test)

print("\nRandom Forest Results:")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 4))

import matplotlib.pyplot as plt

plt.scatter(y_test, predictions, alpha=0.3)

low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())

plt.plot([low, high], [low, high], "r--")

plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Random Forest: Actual vs Predicted")
plt.tight_layout()
plt.savefig("predictions.png")
import joblib

joblib.dump(forest, "housing_model.joblib")

print("Model saved successfully!")
plt.show()

