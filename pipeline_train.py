import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("housing.csv")
data = data.dropna(subset=["median_house_value"])

X = data.drop(columns=["median_house_value"])
y = data["median_house_value"]

numeric = X.select_dtypes(include="number").columns

preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric),
    ("category", OneHotEncoder(handle_unknown="ignore"),
     ["ocean_proximity"])
])

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=50,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

print("R2 Score:", pipeline.score(X_test, y_test))

joblib.dump(pipeline, "housing_pipeline.joblib")

print("Pipeline saved successfully!")