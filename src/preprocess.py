import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

def psu_train_test_split(df: pd.DataFrame, psu_col: str, train_frac=0.8, seed=42):
    rng = np.random.default_rng(seed)
    psus = df[psu_col].unique()
    rng.shuffle(psus)
    train_psus = set(psus[:int(train_frac * len(psus))])
    tr = df[df[psu_col].isin(train_psus)].reset_index(drop=True)
    te = df[~df[psu_col].isin(train_psus)].reset_index(drop=True)
    return tr, te

def fit_transform_mice(train_df, test_df, num_cols, cat_cols, aux_cols, max_iter=6, seed=42):
    cols = list(num_cols) + list(cat_cols) + list(aux_cols)
    cat_maps = {}
    tr_in, te_in = train_df[cols].copy(), test_df[cols].copy()

    for c in cat_cols:
        cats = pd.Series(tr_in[c].dropna().unique()).tolist()
        cat_maps[c] = {v: i for i, v in enumerate(cats)}
        tr_in[c] = tr_in[c].map(cat_maps[c]).astype(float)
        te_in[c] = te_in[c].map(cat_maps[c]).astype(float)

    imp = IterativeImputer(max_iter=max_iter, random_state=seed, sample_posterior=True)
    tr_imp = pd.DataFrame(imp.fit_transform(tr_in), columns=cols)
    te_imp = pd.DataFrame(imp.transform(te_in), columns=cols)

    for c in cat_cols:
        n_cls = max(1, len(cat_maps[c]))
        tr_imp[c] = np.clip(np.rint(tr_imp[c].to_numpy()), 0, n_cls - 1).astype(np.int64)
        te_imp[c] = np.clip(np.rint(te_imp[c].to_numpy()), 0, n_cls - 1).astype(np.int64)
    return tr_imp, te_imp, cat_maps
