"""Person-clustered, survey-weighted bootstrap 95% CIs for the CPS young-worker DiD.

Unlike the binomial cell-redraw approximation in scripts/rule_drift.py, this resamples
unique CPS respondents (CPSIDP) with replacement and keeps WTFINL survey weights, so both
survey weights and repeated monthly observations of the same respondent are respected.

    python scripts/cps_bootstrap_ci.py --draws 1000
Writes results/exp2/cps_did_cluster_ci.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from labor_sim.config import load_config, resolve  # noqa: E402
from labor_sim.data.validation import EMPLOYED, _quarter, load_cps, occupation_exposure_for_census  # noqa: E402
from labor_sim.sim.compare import POST, START  # noqa: E402

MEASURES = ("eloundou", "anthropic", "microsoft", "aioe")
KEEP_Q = (START,) + POST


def cluster_bootstrap(df: pd.DataFrame, draws: int, rng: np.random.Generator) -> dict:
    """Exact nonparametric cluster bootstrap over CPSIDP with survey weights WTFINL."""
    # Restrict to the quarters and quintiles (1 and 5) that enter the DiD
    sub = df[df["quarter"].isin(KEEP_Q) & df["quintile"].isin([1, 5])].copy()
    sub["emp_w"] = sub["WTFINL"] * sub["employed"]
    sub["pop_w"] = sub["WTFINL"]

    # Map each unique person (cluster) to 0..K-1 and each (quarter, age_group, quintile) to 0..19
    q_idx = {q: i for i, q in enumerate(KEEP_Q)}
    sub["cell_id"] = (sub["quarter"].map(q_idx) * 4
                      + (sub["is_young"].astype(int)) * 2
                      + (sub["quintile"] == 5).astype(int))
    pids, p_codes = np.unique(sub["CPSIDP"].to_numpy(), return_inverse=True)
    K = len(pids)

    # Sparse (20 x K) matrices of person-level emp_w and pop_w per cell
    M_emp = sparse.csr_matrix((sub["emp_w"].to_numpy(), (sub["cell_id"].to_numpy(), p_codes)), shape=(20, K))
    M_pop = sparse.csr_matrix((sub["pop_w"].to_numpy(), (sub["cell_id"].to_numpy(), p_codes)), shape=(20, K))

    def did_from_totals(emp: np.ndarray, pop: np.ndarray) -> np.ndarray:
        # emp, pop shape: (20, B) -> reshape (5 quarters, 2 age [0=older,1=young], 2 quint [0=Q1,1=Q5], B)
        rate = (emp / pop).reshape(5, 2, 2, -1)
        did = (rate[:, 1, 1, :] - rate[:, 1, 0, :]) - (rate[:, 0, 1, :] - rate[:, 0, 0, :])
        return did[1:, :].mean(axis=0) - did[0, :]

    ones = np.ones((K, 1), dtype=np.float64)
    obs = float(did_from_totals(M_emp @ ones, M_pop @ ones)[0])

    # Run in batches of 200 draws to keep memory small
    boot = np.empty(draws, dtype=np.float64)
    pos = 0
    while pos < draws:
        b = min(200, draws - pos)
        W = np.empty((K, b), dtype=np.float64)
        for j in range(b):
            W[:, j] = np.bincount(rng.integers(0, K, size=K), minlength=K)
        boot[pos:pos + b] = did_from_totals(M_emp @ W, M_pop @ W)
        pos += b

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"cps_change": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "se": float(boot.std(ddof=1)), "n_persons": K, "n_obs": len(sub)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    cfg = load_config()
    raw, proc = resolve(cfg["paths"]["raw"]), resolve(cfg["paths"]["processed"])
    occ = pd.read_csv(proc / "occupations.csv", dtype={"soc": str})
    xw = pd.read_csv(raw / "crosswalk" / "census_occ_to_soc.csv", dtype={"soc": str})
    cps = load_cps(raw)
    if cps is None:
        raise FileNotFoundError("data/raw/ipums/cps.csv(.gz) not found")
    cps = cps.rename(columns=str.upper)
    cps = cps[(cps["AGE"] >= 22) & (cps["AGE"] <= 64)].copy()
    cps["quarter"] = _quarter(cps["YEAR"], cps["MONTH"])
    cps = cps[cps["quarter"].isin(KEEP_Q)].copy()
    cps["is_young"] = cps["AGE"] < cfg["simulation"]["young_age_max"] + 1
    cps["employed"] = cps["EMPSTAT"].isin(EMPLOYED).astype(np.float64)

    rng = np.random.default_rng(a.seed)
    rows = []
    for src in MEASURES:
        cg = occupation_exposure_for_census(occ, xw, src)
        df = cps.merge(cg.rename(columns={"census_occ": "OCC"}), on="OCC", how="inner")
        res = cluster_bootstrap(df, a.draws, rng)
        # Also unanimous Census codes check
        df_u = df[df["share"] >= 0.999]
        res_u = cluster_bootstrap(df_u, a.draws, rng)
        rows.append({"exposure": src, **res, "unanimous_change": res_u["cps_change"],
                     "unanimous_lo": res_u["ci_lo"], "unanimous_hi": res_u["ci_hi"]})

    out = resolve(cfg["paths"]["results"]) / "exp2"
    out.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out / "cps_did_cluster_ci.csv", index=False)
    pd.options.display.float_format = "{:.4f}".format
    print(res_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
