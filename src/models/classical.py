import time

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from configs import config

try:
    import xgboost as xgb

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


def tune_multinomial_nb(X_train, y_train, cv: int = config.CV_FOLDS):
    """Grid-search MultinomialNB's alpha over a sane range.

    The original added_MNB.ipynb only ever searched alpha in
    range(1_500_000, 2_000_000, 10_000) — smoothing that large drowns out the
    actual word counts, so the "tuned" model was barely better than predicting
    priors. Search realistic values instead.
    """
    param_grid = {
        "alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "fit_prior": [True, False],
    }
    search = GridSearchCV(MultinomialNB(), param_grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def build_models() -> dict:
    """Classical models for Stage 1 (existing coverage) + Stage 2 (SVM/boosting).

    Full-kernel SVC (RBF) is intentionally excluded — it's O(n^2)-O(n^3) and too
    slow at 60k-200k rows. LinearSVC and hinge-loss SGDClassifier are the
    practical stand-ins for "SVM" at this data size.
    """
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED),
        "decision_tree": DecisionTreeClassifier(
            criterion="entropy",
            min_samples_split=6000,
            max_depth=8,
            max_features=12,
            random_state=config.RANDOM_SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=20,
            criterion="gini",
            max_depth=8,
            min_samples_split=5300,
            max_features=32,
            random_state=config.RANDOM_SEED,
        ),
        "linear_svm": LinearSVC(random_state=config.RANDOM_SEED),
        "sgd_svm": SGDClassifier(loss="hinge", random_state=config.RANDOM_SEED),
    }

    if HAS_XGBOOST:
        models["xgboost"] = xgb.XGBClassifier(
            eval_metric="logloss", random_state=config.RANDOM_SEED
        )
    else:
        print("xgboost not installed, skipping (`pip install xgboost`).")

    if HAS_LIGHTGBM:
        models["lightgbm"] = lgb.LGBMClassifier(random_state=config.RANDOM_SEED, verbose=-1)
    else:
        print("lightgbm not installed, skipping (`pip install lightgbm`).")

    return models


def train_and_time(model, X_train, y_train, X_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - start

    return model, y_pred, train_time, predict_time
