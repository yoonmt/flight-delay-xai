"""Original candidate grid and model selection for the 24-hour buffer."""
import itertools

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATS = ["airline", "destination", "scheduled_weekday"]
SCHEDULE = CATS + ["scheduled_minute"]
WEATHER = ["wind_direction_deg", "wind_speed_kt", "visibility_m", "cloud_cover_oktas",
           "temperature_c", "dew_point_c", "station_pressure_hpa"]
TARGET = "delay_15min"
SEED = 42
ARMS = list(itertools.product(["Logistic Regression", "LightGBM"], ["A", "B"]))


def grid(algorithm):
    if algorithm == "Logistic Regression":
        return [{"C": c} for c in (0.1, 1, 10)]
    return [{"n_estimators": n, "num_leaves": leaves}
            for n, leaves in itertools.product((300, 600), (15, 31))]


def fitted(algorithm, arm, params, train):
    features = SCHEDULE + (WEATHER if arm == "B" else [])
    steps = [SimpleImputer(strategy="median")]
    if algorithm == "Logistic Regression":
        steps.append(StandardScaler())
    prep = ColumnTransformer([
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), CATS),
        ("numeric", make_pipeline(*steps), [f for f in features if f not in CATS]),
    ])
    matrix = prep.fit_transform(train[features])
    if algorithm == "Logistic Regression":
        model = LogisticRegression(**params, solver="lbfgs", max_iter=3000, random_state=SEED)
    else:
        model = LGBMClassifier(**params, objective="binary", learning_rate=0.05, min_child_samples=40,
                               reg_lambda=1, random_state=SEED, n_jobs=4, deterministic=True,
                               force_col_wise=True, verbosity=-1)
    model.fit(matrix, train[TARGET])
    if algorithm == "Logistic Regression" and model.n_iter_.max() >= 3000:
        raise RuntimeError("Logistic regression did not converge.")
    return {"model": model, "prep": prep, "features": features, "algorithm": algorithm, "arm": arm}


def predict(bundle, frame):
    x = bundle["prep"].transform(frame[bundle["features"]])
    model = bundle["model"]
    p = (model.booster_.predict(x, num_threads=4) if bundle["algorithm"] == "LightGBM"
         else model.predict_proba(x)[:, 1])
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p


def threshold(y, p):
    precision, recall, ts = precision_recall_curve(y, p)
    score = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], np.finfo(float).eps)
    i = len(score) - 1 - np.argmax(score[::-1])
    return float(ts[i]), float(score[i])


def select(train, validation):
    """Keep the first AP maximum per algorithm and arm, just as in the study."""
    selected, scores = {}, []
    for algorithm, arm in ARMS:
        best_ap = -np.inf
        for params in grid(algorithm):
            bundle = fitted(algorithm, arm, params, train)
            p = predict(bundle, validation)
            ap = average_precision_score(validation[TARGET], p)
            t, f1 = threshold(validation[TARGET], p)
            scores.append(dict(algorithm=algorithm, arm=arm, params=str(params),
                               validation_ap=ap, validation_f1=f1, threshold=t))
            if ap > best_ap:
                best_ap = ap
                bundle["threshold"] = t
                selected[algorithm, arm] = bundle
    return selected, scores
