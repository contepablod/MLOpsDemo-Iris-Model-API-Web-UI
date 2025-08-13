from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_project.src.train import load_iris_as_df


def test_loader_shapes():
    X, y, feature_names, target_names = load_iris_as_df()
    assert X.shape[1] == 4
    assert len(feature_names) == 4
    assert len(target_names) == 3
    assert len(X) == len(y)


def test_pipeline_fit_predict():
    X, y, *_ = load_iris_as_df()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(probability=True)),
        ]
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape[0] == X.shape[0]
