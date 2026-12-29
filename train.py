from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]


def main():
    data = pd.read_csv(ROOT / "notebook/data/insurance.csv").dropna().drop_duplicates()
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data["expenses"], test_size=0.2, random_state=42)
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), ["age", "bmi", "children"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["sex", "smoker", "region"]),
    ], sparse_threshold=0)
    pipeline = Pipeline([("preprocess", transform), ("model", LinearRegression())])
    candidates = [
        {"model": [LinearRegression()]},
        {"model": [RandomForestRegressor(n_estimators=100, random_state=42)], "model__max_depth": [4, 8]},
        {"model": [GradientBoostingRegressor(random_state=42)], "model__max_depth": [2, 3]},
    ]
    search = GridSearchCV(pipeline, candidates, cv=5, scoring="neg_root_mean_squared_error", n_jobs=1)
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)
    metrics = {"model": type(search.best_estimator_.named_steps["model"]).__name__, "train_rows": len(X_train), "test_rows": len(X_test), "cv_rmse": float(-search.best_score_), "test_mae": float(mean_absolute_error(y_test, predictions)), "test_rmse": float(mean_squared_error(y_test, predictions) ** 0.5), "test_r2": float(r2_score(y_test, predictions))}
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, output / "expense_pipeline.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
