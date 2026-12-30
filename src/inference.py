import numpy as np
import torch
import torch.nn as nn

@torch.no_grad()
def mc_dropout_probs(model, x_num, x_cat, log_w, cluster_ids, device, n_samples=25):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    arr = np.stack([
        torch.sigmoid(model(x_num.to(device), x_cat.to(device), log_w.to(device), cluster_ids.to(device))).cpu().numpy()
        for _ in range(n_samples)
    ], axis=0)
    return arr.mean(axis=0), arr.std(axis=0)

def stratified_psu_bootstrap_samples(probs, weights, psu, strata, n_boot=120, seed=42):
    rng = np.random.default_rng(seed)
    strata_psus = {}
    for s, p in zip(strata, psu):
        strata_psus.setdefault(s, set()).add(p)
    strata_psus = {s: np.array(list(ps)) for s, ps in strata_psus.items()}

    psu_idx = {}
    for i, p in enumerate(psu):
        psu_idx.setdefault(p, []).append(i)
    psu_idx = {p: np.array(idx) for p, idx in psu_idx.items()}

    ests = [
        np.sum(weights[idx] * probs[idx]) / np.sum(weights[idx])
        for idx in (
            np.concatenate([psu_idx[p] for s, ps in strata_psus.items() for p in rng.choice(ps, size=len(ps), replace=True)])
            for _ in range(n_boot)
        )
    ]
    return np.asarray(ests, dtype=float)

def rubins_pool(estimates, variances):
    m = len(estimates)
    q_bar = float(np.mean(estimates))
    u_bar = float(np.mean(variances))
    b_var = float(np.var(estimates, ddof=1)) if m > 1 else 0.0
    se = float(np.sqrt(max(u_bar + (1.0 + 1.0 / m) * b_var, 1e-12)))
    return q_bar, se, q_bar - 1.96 * se, q_bar + 1.96 * se
