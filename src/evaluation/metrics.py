import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from configs import config


def majority_baseline(y_train, y_test) -> dict:
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit([[0]] * len(y_train), y_train)
    y_pred = clf.predict([[0]] * len(y_test))
    return _row("majority_baseline", y_test, y_pred, None, None, None)


def cross_validate(model, X, y, cv: int = config.CV_FOLDS):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_SEED)
    return cross_val_score(model, X, y, cv=skf, scoring="f1", n_jobs=-1)


def _row(name, y_test, y_pred, train_time, predict_time, cv_scores) -> dict:
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "cv_f1_mean": cv_scores.mean() if cv_scores is not None else None,
        "cv_f1_std": cv_scores.std() if cv_scores is not None else None,
    }


def evaluate(name, y_test, y_pred, train_time, predict_time, cv_scores=None) -> dict:
    return _row(name, y_test, y_pred, train_time, predict_time, cv_scores)


def results_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def save_results(df: pd.DataFrame, filename: str = "baseline_results.csv"):
    path = config.RESULTS_DIR / filename
    df.to_csv(path, index=False)
    return path
