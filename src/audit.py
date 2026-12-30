import numpy as np
import pandas as pd

def audit_complex_survey(df: pd.DataFrame, weight_col, psu_col, strata_col, feature_cols, target_col=None):
    w = df[weight_col].to_numpy(dtype=float)
    psu_per_stratum = df.groupby(strata_col)[psu_col].nunique()
    kish_ess = float((w.sum() ** 2) / np.sum(w ** 2))
    report = {
        "n_rows": int(len(df)),
        "non_positive_weights": int((w <= 0).sum()),
        "weight_min_p99_ratio": float(np.quantile(w, 0.99) / max(np.quantile(w, 0.01), 1e-12)),
        "weight_cv": float(w.std(ddof=1) / max(w.mean(), 1e-12)),
        "kish_ess": kish_ess,
        "approx_weight_deff": float(len(df) / kish_ess),
        "n_strata": int(df[strata_col].nunique()),
        "n_psu": int(df[psu_col].nunique()),
        "lonely_strata": psu_per_stratum[psu_per_stratum < 2].index.tolist(),
        "psu_size_median": float(df.groupby(psu_col).size().median()),
        "high_missing_cols": {
            k: round(float(v), 4) for k, v in df[feature_cols].isna().mean().items() if v > 0.05
        },
    }
    if target_col and target_col in df.columns:
        y = df[target_col].to_numpy(dtype=float)
        m = ~np.isnan(y)
        u_mean = float(y[m].mean())
        w_mean = float(np.sum(w[m] * y[m]) / np.sum(w[m]))
        report.update({"unweighted_target_mean": u_mean, "weighted_target_mean": w_mean, "weighting_bias_diff": w_mean - u_mean})
    return report
