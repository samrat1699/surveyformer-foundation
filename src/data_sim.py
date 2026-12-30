import numpy as np
import pandas as pd

def make_synthetic_survey(n_strata=6, psus_per_stratum=25, hh_per_psu=30, seed=42, save_csv=None):
    rng = np.random.default_rng(seed)
    rows, psu_counter = [], 0

    for s in range(n_strata):
        stratum_shift = (s - n_strata / 2) * 0.25
        for _ in range(psus_per_stratum):
            psu_id = psu_counter
            psu_counter += 1
            u_psu = rng.normal(0, 0.85)
            psu_wt_scale = rng.lognormal(0.0, 0.65)

            for _ in range(hh_per_psu):
                age = rng.normal(0, 1)
                bmi = rng.normal(0, 1)
                wealth_idx = int(rng.integers(0, 5))
                residence = int(rng.integers(0, 2))
                edu = int(rng.integers(0, 3))

                lin = 0.65 * age - 0.45 * bmi - 0.25 * (wealth_idx - 2) + 0.35 * residence + stratum_shift + u_psu
                prob = 1.0 / (1.0 + np.exp(-lin))
                outcome = int(rng.binomial(1, prob))
                wt = float(psu_wt_scale * rng.gamma(1.8, 0.8) * (1.35 if outcome == 1 else 0.85))

                rows.append({
                    "strata_id": s, "psu_id": psu_id, "wt": wt,
                    "age": age, "bmi": bmi, "wealth_idx": wealth_idx,
                    "residence": residence, "edu": edu, "outcome": outcome,
                })

    df = pd.DataFrame(rows)
    df.loc[rng.random(len(df)) < 0.12, "age"] = np.nan
    df.loc[rng.random(len(df)) < 0.15, "bmi"] = np.nan
    df.loc[rng.random(len(df)) < 0.08, "edu"] = np.nan
    if save_csv:
        df.to_csv(save_csv, index=False)
    return df
