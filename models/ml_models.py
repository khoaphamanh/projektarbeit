"""Classic ML baselines trained on the same train/test split as the LLM."""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from data.preprocessing import DataConfig, DataPreprocessing


def baseline_models() -> dict:
    """Create the baseline classifiers.

    ``random_state=42`` is kept fixed to reproduce the reported results.

    Returns:
        Mapping from model name to an unfitted classifier.
    """
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }


def compare_ml_models(data: DataPreprocessing, data_cfg: DataConfig) -> pd.DataFrame:
    """Fit every baseline and measure train and test accuracy.

    Args:
        data: Loader of the dataset.
        data_cfg: Data options; use the same sampling as the LLM for a fair comparison.

    Returns:
        One row per model with the columns ``Dataset``, ``Model``,
        ``Train Accuracy`` and ``Test Accuracy``.
    """
    train, test = data.load_data(data_cfg, convert_to_text=False)
    X_train, y_train = train["X_train"], train["y_train"]
    X_test, y_test = test["X_test"], test["y_test"]

    results = []
    for name, model in baseline_models().items():
        model.fit(X_train, y_train)
        results.append(
            {
                "Dataset": data.name_data,
                "Model": name,
                "Train Accuracy": accuracy_score(y_train, model.predict(X_train)),
                "Test Accuracy": accuracy_score(y_test, model.predict(X_test)),
            }
        )
    return pd.DataFrame(results)
