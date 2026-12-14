"""Month-stratified paired resampling of dates for the frozen models."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

SEED = 551
REPEATS = 2000


class WeightedMetrics:
    def __init__(self,y,p,t,day):
        order=np.argsort(-p,kind="stable")
        self.day=day[order]
        self.y=y[order]
        self.start=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
        self.p=p[order]
        self.error=(self.p-self.y)**2
        self.pred=self.p>=t
        self.pos=self.y==1
        self.neg=~self.pos

    def score(self,counts):
        w=counts[self.day]
        positives=np.add.reduceat(w*self.pos,self.start)
        negatives=np.add.reduceat(w*self.neg,self.start)
        cpos=np.cumsum(positives)
        cneg=np.cumsum(negatives)
        assert cpos[-1]>0 and cneg[-1]>0
        denom=cpos+cneg
        precision=np.divide(cpos,denom,out=np.zeros_like(denom,dtype=float),where=denom>0)
        ap=np.dot(positives,precision)/cpos[-1]
        auc=np.dot(positives,cneg[-1]-cneg+negatives/2)/(cpos[-1]*cneg[-1])
        tp=w[self.pred&self.pos].sum()
        f1=2*tp/(w[self.pred].sum()+cpos[-1])
        return np.array([ap,f1,auc,np.dot(w,self.error)/w.sum()])


def day_samples(rng,days,method):
    blocks=[]
    for month in np.unique(days.astype("datetime64[M]")):
        ix=np.flatnonzero(days.astype("datetime64[M]")==month)
        n=len(ix)
        if method=="date":
            blocks.append(rng.choice(ix,size=n,replace=True))
        else:
            # Circular blocks preserve month sample sizes and equal inclusion at month edges.
            starts=rng.integers(0,n,size=(n+2)//3)
            blocks.append(ix[((starts[:,None]+np.arange(3))%n).ravel()[:n]])
    return np.bincount(np.concatenate(blocks),minlength=len(days))



def paired_intervals(frame, probabilities, thresholds):
    """Use the same dates, including repetitions, for the two model arms."""
    days, index = np.unique(frame.scheduled.to_numpy(dtype="datetime64[D]"), return_inverse=True)
    y = frame.delay_15min.to_numpy()
    models = {a: WeightedMetrics(y, probabilities[a], thresholds[a], index) for a in "AB"}
    ones = np.ones(len(days), dtype=int)
    point = models["B"].score(ones) - models["A"].score(ones)
    rng = np.random.default_rng(SEED)

    # As in the original audit, the first draw checks the weighted implementation.
    weights = day_samples(rng, days, "date")
    expanded = np.repeat(np.arange(len(frame)), weights[index])
    for arm, model in models.items():
        actual = y[expanded]
        p = probabilities[arm][expanded]
        check = [average_precision_score(actual, p), f1_score(actual, p >= thresholds[arm]),
                 roc_auc_score(actual, p), brier_score_loss(actual, p)]
        np.testing.assert_allclose(check, model.score(weights), rtol=0, atol=1e-12)

    deltas = np.empty((REPEATS, 4))
    for i in range(REPEATS):
        weights = day_samples(rng, days, "date")
        deltas[i] = models["B"].score(weights) - models["A"].score(weights)
    lo, hi = np.quantile(deltas, [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(metric=["AP", "F1", "ROC_AUC", "Brier"],
                             point_B_minus_A=point, low=lo, high=hi))
