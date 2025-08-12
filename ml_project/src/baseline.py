import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class IrisData:
    X: np.ndarray
    y: np.ndarray
    target_names: np.ndarray
    feature_names: list


def load_data(
    test_size: float = 0.2, random_state: int = 42
) -> Tuple[IrisData, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return (
        IrisData(
            X=X,
            y=y,
            target_names=iris.target_names,
            feature_names=iris.feature_names
        ),
        (X_train, X_test, y_train, y_test),
    )


def make_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def main():
    iris_data, (X_train, X_test, y_train, y_test) = load_data()
    pipe = make_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}\n")
    print("Classification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris_data.target_names,
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix (LogReg)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(iris_data.target_names)), iris_data.target_names)
    ax.set_yticks(range(len(iris_data.target_names)), iris_data.target_names)

    # Annotate cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
