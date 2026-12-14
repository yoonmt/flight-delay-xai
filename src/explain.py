"""Grouped raw TreeSHAP and original-column permutation importance."""
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score

from model import predict, TARGET

REPEATS = 20
SEED = 42


def score(y, p, threshold):
    return np.array([f1_score(y, p >= threshold, zero_division=0), average_precision_score(y, p)])


def rank(values):
    return values.rank(ascending=False, method="min").astype(int)


def explain(bundle, x, probability):
    prep, model = bundle["prep"], bundle["model"]
    encoded = prep.transform(x)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    booster = model.booster_
    raw = booster.predict(encoded, raw_score=True, num_threads=4)
    explainer = shap.TreeExplainer(booster, model_output="raw", feature_perturbation="tree_path_dependent")
    phi = explainer.shap_values(encoded, tree_limit=booster.num_trees())
    base = float(np.asarray(explainer.expected_value).item())
    assert isinstance(phi, np.ndarray) and phi.shape == encoded.shape
    assert model.classes_.tolist() == [0, 1]
    np.testing.assert_allclose(expit(raw), probability, atol=1e-12, rtol=0)
    np.testing.assert_allclose(base + phi.sum(axis=1), raw, atol=1e-9, rtol=0)
    cats = prep.transformers_[0][2]
    numerics = prep.transformers_[1][2]
    widths = [len(v) for v in prep.named_transformers_["category"][-1].categories_]
    widths += [1] * len(numerics)
    features = [*cats, *numerics]
    assert features == list(x) and sum(widths) == phi.shape[1]
    starts = np.r_[0, np.cumsum(widths)[:-1]]
    grouped = np.add.reduceat(phi, starts, axis=1)
    np.testing.assert_allclose(base+grouped.sum(axis=1), raw, atol=1e-9, rtol=0)
    alternative = np.add.reduceat(np.abs(phi), starts, axis=1).mean(axis=0)
    assert (alternative + 1e-12 >= np.abs(grouped).mean(axis=0)).all()
    checks = {"base_log_odds":base,"shape":list(phi.shape),"classes":model.classes_.tolist(),
              "trees":booster.num_trees(),"encoded_group_widths":dict(zip(features,widths)),
              "raw_max_error_encoded":float(np.max(np.abs(base+phi.sum(axis=1)-raw))),
              "raw_max_error_grouped":float(np.max(np.abs(base+grouped.sum(axis=1)-raw))),
              "probability_max_error_vs_prediction":float(np.max(np.abs(expit(base+grouped.sum(axis=1))-probability)))}
    return grouped, base, alternative, checks


def individual_pfi(x, y, prob, threshold, predict, bundle, arm, segment):
    base = score(y, prob, threshold)
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(x)) for _ in range(REPEATS)]
    for f in x:
        altered = x.copy()
        for i, order in enumerate(orders, 1):
            altered[f] = x[f].to_numpy()[order]
            delta = base-score(y,predict(bundle,altered),threshold)
            yield {"model":arm,"segment":segment,"feature":f,"repeat":i,
                   "f1_drop":delta[0],"ap_drop":delta[1]}


def importance(bundle, frame, period):
    x = frame[bundle["features"]]
    p = predict(bundle, x)
    phi, _, _, _ = explain(bundle, x, p)
    result = pd.DataFrame({"shap_mean_abs": np.abs(phi).mean(axis=0)}, index=x.columns)
    result["shap_rank"] = rank(result.shap_mean_abs)
    draws = pd.DataFrame(individual_pfi(
        x, frame[TARGET].to_numpy(), p, bundle["threshold"], predict,
        bundle, bundle["arm"], period))
    for metric in ("ap", "f1"):
        values = draws.groupby("feature")[metric + "_drop"].mean()
        result[metric + "_mean"] = values
        result[metric + "_rank"] = rank(values)
    return result.rename_axis("feature").reset_index().assign(arm=bundle["arm"], period=period)


def dewpoint_check(bundle, frame):
    """Replay identical permutations and measure leaf and raw-score changes."""
    x = frame[bundle["features"]].copy()
    prep = bundle["prep"]
    booster = bundle["model"].booster_
    feature = "dew_point_c"
    # Numeric columns follow the entire one-hot block.
    idx = booster.num_feature() - len(prep.transformers_[1][2]) + prep.transformers_[1][2].index(feature)
    thresholds = []

    def visit(node):
        if "split_feature" in node:
            if node["split_feature"] == idx:
                thresholds.append(float(node["threshold"]))
            visit(node["left_child"])
            visit(node["right_child"])

    for tree in booster.dump_model()["tree_info"]:
        visit(tree["tree_structure"])
    matrix = prep.transform(x)
    leaves = booster.predict(matrix, pred_leaf=True, num_threads=4)
    raw = booster.predict(matrix, raw_score=True, num_threads=4)
    rng = np.random.default_rng(SEED)
    changed, maximum = 0, 0.0
    values = x[feature].to_numpy(copy=True)
    for _ in range(REPEATS):
        x[feature] = values[rng.permutation(len(x))]
        altered = prep.transform(x)
        next_leaves = booster.predict(altered, pred_leaf=True, num_threads=4)
        changed += int((next_leaves != leaves).any(axis=1).sum())
        next_raw = booster.predict(altered, raw_score=True, num_threads=4)
        maximum = max(maximum, float(np.abs(next_raw - raw).max()))
    return dict(n=len(x), minimum=values.min(), maximum=values.max(),
                threshold_max=max(thresholds, default=np.nan), native_repeats=REPEATS,
                changed_leaf_rows_sum=changed, maximum_raw_delta=maximum)
