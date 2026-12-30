import json, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import xgboost as xgb

from src.data_sim import make_synthetic_survey
from src.audit import audit_complex_survey
from src.preprocess import psu_train_test_split, fit_transform_mice
from src.model import SurveyFormerV2
from src.inference import mc_dropout_probs, stratified_psu_bootstrap_samples

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_cols, cat_cols = ["age", "bmi"], ["wealth_idx", "residence", "edu"]
    aux = ["wt", "psu_id", "strata_id"]

    df = make_synthetic_survey(save_csv="data/synthetic_survey.csv")
    audit = audit_complex_survey(df, "wt", "psu_id", "strata_id", num_cols + cat_cols, "outcome")
    tr_df, te_df = psu_train_test_split(df, "psu_id", seed=42)
    tr_imp, te_imp, _ = fit_transform_mice(tr_df, te_df, num_cols, cat_cols, aux, max_iter=6, seed=42)
    cat_dims = [int(tr_imp[c].max()) + 1 for c in cat_cols]

    def to_t(d, y):
        w = np.clip(d["wt"].to_numpy(dtype=np.float32), 1e-6, None)
        return (
            torch.tensor(d[num_cols].to_numpy(dtype=np.float32)),
            torch.tensor(d[cat_cols].to_numpy(dtype=np.int64)),
            torch.tensor(w / w.mean(), dtype=torch.float32),
            torch.tensor(np.log1p(w), dtype=torch.float32),
            torch.tensor(pd.factorize(d["psu_id"])[0], dtype=torch.long),
            torch.tensor(y.to_numpy(dtype=np.float32)),
        )

    tr_t, te_t = to_t(tr_imp, tr_df["outcome"]), to_t(te_imp, te_df["outcome"])
    dl = DataLoader(TensorDataset(*tr_t), batch_size=128, shuffle=True)

    model = SurveyFormerV2(len(num_cols), cat_dims).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    for _ in range(10):
        model.train()
        for xn, xc, wn, lw, cid, yb in dl:
            xn, xc, wn, lw, cid, yb = [z.to(device) for z in (xn, xc, wn, lw, cid, yb)]
            opt.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(model(xn, xc, lw, cid), yb, reduction="none") * wn).mean()
            loss.backward()
            opt.step()

    mean_p, std_p = mc_dropout_probs(model, te_t[0], te_t[1], te_t[3], te_t[4], device)
    boot_ests = stratified_psu_bootstrap_samples(mean_p, te_df["wt"].to_numpy(), te_df["psu_id"].to_numpy(), te_df["strata_id"].to_numpy())

    X_tr = pd.concat([tr_imp[num_cols], pd.get_dummies(tr_imp[cat_cols].astype(str), drop_first=True)], axis=1)
    X_te = pd.concat([te_imp[num_cols], pd.get_dummies(te_imp[cat_cols].astype(str), drop_first=True)], axis=1).reindex(columns=X_tr.columns, fill_value=0)
    lr = LogisticRegression(max_iter=1000).fit(X_tr, tr_df["outcome"], sample_weight=tr_df["wt"])
    bst = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, eval_metric="logloss", random_state=42).fit(X_tr, tr_df["outcome"], sample_weight=tr_df["wt"])

    out = {
        "audit": audit,
        "surveyformer_auroc": float(roc_auc_score(te_df["outcome"], mean_p)),
        "surveyformer_brier": float(brier_score_loss(te_df["outcome"], mean_p)),
        "weighted_lr_auroc": float(roc_auc_score(te_df["outcome"], lr.predict_proba(X_te)[:, 1])),
        "weighted_xgb_auroc": float(roc_auc_score(te_df["outcome"], bst.predict_proba(X_te)[:, 1])),
        "bootstrap_ci_95": [float(np.quantile(boot_ests, 0.025)), float(np.quantile(boot_ests, 0.975))],
        "mean_mc_std": float(std_p.mean()),
    }
    with open("results/sample_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
