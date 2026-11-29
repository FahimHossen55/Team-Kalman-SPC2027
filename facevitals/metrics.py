"""MAE, RMSE, Pearson r and Bland-Altman limits (the competition metrics)."""
import numpy as np
from scipy import stats


def hr_metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    keys = ["bias", "std", "MAE", "RMSE", "r", "LoA_lo", "LoA_hi", "within5_pct", "N"]
    if len(gt) == 0:
        return {k: np.nan for k in keys}
    e = pred - gt
    r = stats.pearsonr(pred, gt)[0] if len(gt) > 2 and np.std(pred) > 1e-6 and np.std(gt) > 1e-6 else np.nan
    vals = [e.mean(), e.std(), np.abs(e).mean(), np.sqrt((e ** 2).mean()), r, e.mean() - 1.96 * e.std(),
            e.mean() + 1.96 * e.std(), 100 * np.mean(np.abs(e) <= 5), len(gt)]
    return {k: float(v) for k, v in zip(keys, vals)}


def video_hr(pred, conf, mask=None):
    """One HR per video: confidence-weighted mean of the clip HRs."""
    m = np.ones(len(pred), bool) if mask is None or not mask.any() else mask
    return float(np.average(pred[m], weights=conf[m] + 1e-3))
