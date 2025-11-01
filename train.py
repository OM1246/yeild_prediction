# train.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

DATA_PATH = os.path.join("data", "sample_crops.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model_pipeline.pkl")


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def build_and_train(df):
    # Features and target
    target = "yield_tons_per_hectare"
    X = df.drop(columns=[target])
    y = df[target]

    # Define numeric and categorical columns
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Preprocessing
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])

    categorical_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Pipeline containing preprocessor and estimator
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Optionally grid-search (kept small for speed)
    param_grid = {
        "regressor__n_estimators": [100, 200],
        "regressor__max_depth": [None, 10, 20],
    }

    gs = GridSearchCV(
        pipeline, param_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=-1
    )
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    y_pred = best.predict(X_test)

    print("Best params:", gs.best_params_)
    print("Test RMSE:", mean_squared_error(y_test, y_pred, squared=False))
    print("Test R2:", r2_score(y_test, y_pred))

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    print(f"Saved model pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    df = load_data()
    build_and_train(df)
