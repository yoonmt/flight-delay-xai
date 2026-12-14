"""Run the main study on authorized local inputs. No remote requests."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from uncertainty import paired_intervals
from prepare import prepare
from model import TARGET, predict, select
from explain import importance, dewpoint_check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/main"))
    args = parser.parse_args()
    output = args.output
    if output.exists():
        parser.error("Use a new output directory to preserve previous results")
    df = prepare(args.input)
    output.mkdir(parents=True)
    train, val, march = [df[df.month == m] for m in ("2025-01", "2025-02", "2025-03")]
    future = df[df.month >= "2025-04"]
    models, candidates = select(train, val)
    pd.DataFrame(candidates).to_csv(output / "candidates.csv", index=False)
    metrics, ranks, probes = [], [], []
    probabilities, thresholds = {}, {}
    for arm in ("A", "B"):
        model = models["LightGBM", arm]
        for period, sample in [("2025-03", march), ("2025-04..06", future)]:
            y = sample[TARGET]
            p = predict(model, sample)
            if period == "2025-04..06":
                probabilities[arm] = p
                thresholds[arm] = model["threshold"]
            metrics.append(dict(period=period, arm=arm, n=len(y),
                                AP=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                                F1=f1_score(y, p >= model["threshold"], zero_division=0),
                                Brier=brier_score_loss(y, p)))
        ranks.append(importance(model, val, "2025-02"))
        ranks.append(importance(model, future, "all"))
        for month, group in future.groupby("month"):
            local = importance(model, group, month)
            ranks.append(local)
            if arm == "B" and month in ("2025-05", "2025-06"):
                item = dewpoint_check(model, group)
                item["monthly_mean_abs_shap"] = local.loc[
                    local.feature == "dew_point_c", "shap_mean_abs"].item()
                probes.append(dict(month=month, **item))
    intervals = paired_intervals(future, probabilities, thresholds)
    intervals.to_csv(output / "intervals.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "performance.csv", index=False)
    pd.concat(ranks).to_csv(output / "importance.csv", index=False)
    pd.DataFrame(probes).to_csv(output / "dewpoint.csv", index=False)


if __name__ == "__main__":
    main()
