import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from xgboost import XGBRegressor

from data_preprocessing import load_and_clean_data


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Pune house data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def train():

    print("Loading dataset...")

    df = load_and_clean_data(DATA_PATH)

    X = df.drop("price", axis=1)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
    }

    best_model = None
    best_score = -1
    best_name = ""

    print("\nTraining models...\n")

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        score = r2_score(y_test, predictions)

        print(f"{name} Accuracy: {round(score,4)}")

        if score > best_score:

            best_score = score
            best_model = model
            best_name = name

    print("\nBest Model:", best_name)
    print("Best Accuracy:", best_score)

    os.makedirs(MODEL_DIR, exist_ok=True)

    pickle.dump(
        best_model,
        open(os.path.join(MODEL_DIR, "pune_house_model.pkl"), "wb")
    )

    pickle.dump(
        X.columns,
        open(os.path.join(MODEL_DIR, "model_columns.pkl"), "wb")
    )

    print("\nModel saved successfully!")


if __name__ == "__main__":
    train()