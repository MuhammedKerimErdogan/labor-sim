"""Explainable AI (XAI) analysis of Experiment 1 rationales and demographic feature attributions.

Computes:
1. Demographic feature attribution (ANOVA / partial R^2 and 5-fold CV R^2 predicting agent vs.
   weighted Pew attitude valence from education, industry, age, income, gender).
2. Natural-language rationale analysis across all 31,500 instruct-model `reason` texts:
   - Lexical homogenisation (unique rationale rate, mean pairwise TF-IDF cosine similarity).
   - Explicit demographic-cue citation rates (education, industry, age, income).
   - Explanation-decision faithfulness (5-fold CV accuracy predicting chosen answer from reason text)
     and within-persona cross-item dissonance (hopeful=Yes while expecting fewer job opportunities).
3. Publication-grade 2-panel figure `fig_xai.pdf`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
ANS_PATH = ROOT / "results" / "survey" / "main" / "answers.csv"
PEW_PATH = ROOT / "data" / "raw" / "pew" / "ATP W157.sav"
OUT_CSV = ROOT / "paper_results" / "xai"
OUT_FIG = ROOT.parent / "manuscript_v5_ipm" / "figures" / "fig_xai.pdf"

MODELS = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
INSTRUCT = ["llama-instruct", "mistral-instruct", "qwen-instruct"]
LABELS = {
    "pew": "Pew (real workers)",
    "llama-base": "Llama base",
    "llama-instruct": "Llama instruct",
    "mistral-base": "Mistral base",
    "mistral-instruct": "Mistral instruct",
    "qwen-instruct": "Qwen instruct",
}
COLORS = {
    "pew": "#111111",
    "llama-base": "#7aa6c8",
    "llama-instruct": "#1f5f99",
    "mistral-base": "#e0a067",
    "mistral-instruct": "#b84b0c",
    "qwen-instruct": "#4c8a5b",
}

FEEL_QS = ["feel_hopeful", "feel_excited", "feel_worried", "feel_overwhelmed"]

CUE_PATTERNS = {
    "education": re.compile(r"\b(educat\w*|degree|college|high school|diploma|postgraduate|graduate|bachelor|master|associate|schooling|credential)\b", re.I),
    "industry": re.compile(r"\b(industry|sector|field|hospitality|healthcare|health care|education|manufacturing|retail|finance|tech\w*|information|construction|government|service|transport\w*|agriculture|professional|sales|office)\b", re.I),
    "age": re.compile(r"\b(age|year[ -]old|older|young\w*|retir\w*|career stage|senior|junior|generation|mid-career)\b", re.I),
    "income": re.compile(r"\b(income|salary|wage|financ\w*|afford|money|pay|household|earning|budget|livelihood)\b", re.I),
}


def load_pew_respondent_valence() -> pd.DataFrame:
    """Compute per-respondent 4-feeling mean valence and demographic fields from Pew ATP Wave 157."""
    import sys
    sys.path.insert(0, str(ROOT))
    from labor_sim.survey import personas as P

    df, _ = pyreadstat.read_sav(str(PEW_PATH), apply_value_formats=True)
    emp = P.pew_eligible(df).copy()

    feel_map = {
        "AIWRKFEEL_a_W157": +1.0,  # hopeful
        "AIWRKFEEL_b_W157": +1.0,  # excited
        "AIWRKFEEL_c_W157": -1.0,  # worried
        "AIWRKFEEL_d_W157": -1.0,  # overwhelmed
    }
    vals = []
    for col, sign in feel_map.items():
        s = emp[col].astype(str).str.strip().str.lower()
        v = np.where(s == "yes", sign, np.where(s == "no", 0.0, np.nan))
        vals.append(v)
    mat = np.vstack(vals)
    # Require at least 1 answered feeling item (matches those who heard of AI)
    with np.errstate(invalid="ignore"):
        emp["feeling_valence"] = np.nanmean(mat, axis=0)

    out = pd.DataFrame({
        "age_group": emp["F_AGECAT"].astype(str),
        "gender": emp["F_GENDER"].astype(str),
        "education": emp["F_EDUCCAT2"].astype(str),
        "income": emp["F_INC_SDT1"].astype(str),
        "occupation_group": emp["INDUSTRYCOMBO_W157"].astype(str),
        "feeling_valence": emp["feeling_valence"],
        "weight": pd.to_numeric(emp["WEIGHT_W157"], errors="coerce"),
    })
    return out.dropna(subset=["feeling_valence", "weight"])


def feature_attribution(df_resp: pd.DataFrame, target_col: str, weight_col: str | None = None) -> dict:
    """Compute 5-fold CV R^2 and per-feature permutation R^2 drop using Ridge on one-hot demographics."""
    feats = ["education", "occupation_group", "age_group", "income", "gender"]
    d = df_resp.dropna(subset=feats + [target_col]).copy()
    X = d[feats].astype(str)
    y = d[target_col].to_numpy(dtype=float)
    w = d[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(d))

    # 5-fold CV R^2 (weighted)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(d))
    for tr, te in kf.split(X):
        pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), feats)])
        pipe = Pipeline([("pre", pre), ("reg", Ridge(alpha=5.0))])
        pipe.fit(X.iloc[tr], y[tr], reg__sample_weight=w[tr])
        oof[te] = pipe.predict(X.iloc[te])
    cv_r2 = float(r2_score(y, oof, sample_weight=w))

    # Marginal drop-one-feature CV R^2 (exact Shapley-like / drop-column attribution + single-feature R^2)
    single_r2 = {}
    drop_r2 = {}
    for f in feats:
        # Single feature R^2
        oof_s = np.zeros(len(d))
        for tr, te in kf.split(X):
            pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), [f])])
            pipe = Pipeline([("pre", pre), ("reg", Ridge(alpha=5.0))])
            pipe.fit(X.iloc[tr][[f]], y[tr], reg__sample_weight=w[tr])
            oof_s[te] = pipe.predict(X.iloc[te][[f]])
        single_r2[f] = max(0.0, float(r2_score(y, oof_s, sample_weight=w)))

        # Drop-one R^2
        rem = [k for k in feats if k != f]
        oof_d = np.zeros(len(d))
        for tr, te in kf.split(X):
            pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), rem)])
            pipe = Pipeline([("pre", pre), ("reg", Ridge(alpha=5.0))])
            pipe.fit(X.iloc[tr][rem], y[tr], reg__sample_weight=w[tr])
            oof_d[te] = pipe.predict(X.iloc[te][rem])
        drop_r2[f] = max(0.0, cv_r2 - float(r2_score(y, oof_d, sample_weight=w)))

    return {"n": len(d), "cv_r2": cv_r2, "single_r2": single_r2, "drop_r2": drop_r2}


def analyze_rationales(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze the 31,500 instruct rationales for homogenisation, cue citations, faithfulness, and dissonance."""
    rng = np.random.default_rng(42)
    summary_rows = []
    cue_rows = []

    for cond in INSTRUCT:
        sub = df[(df["condition"] == cond) & (df["valid"] == True)].copy()
        sub["reason_clean"] = sub["reason"].fillna("").astype(str).str.strip()
        sub["reason_norm"] = sub["reason_clean"].str.lower().str.replace(r"[^a-z0-9 ]+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()

        # 1. Exact duplicate / unique rate across all 7 questions
        uniq_rate = sub.groupby("question_id")["reason_norm"].apply(lambda s: s.nunique() / len(s)).mean()
        mean_words = sub["reason_clean"].str.split().str.len().mean()

        # 2. Mean pairwise TF-IDF cosine similarity within each question (sampled 300 per question for exact speed)
        cos_vals = []
        for q, g in sub.groupby("question_id"):
            texts = g["reason_clean"].tolist()
            idx = rng.choice(len(texts), size=min(350, len(texts)), replace=False)
            sample = [texts[i] for i in idx]
            vec = TfidfVectorizer(stop_words="english", max_features=2000)
            X = vec.fit_transform(sample)
            sim = cosine_similarity(X)
            tri = sim[np.triu_indices_from(sim, k=1)]
            cos_vals.append(float(tri.mean()))
        mean_cos = float(np.mean(cos_vals))

        # 3. Explanation -> chosen answer faithfulness (5-fold CV accuracy on binary feeling items + job_opportunities)
        faith_scores = []
        for q in ["feel_hopeful", "feel_excited", "feel_worried", "feel_overwhelmed", "job_opportunities"]:
            gq = sub[sub["question_id"] == q].dropna(subset=["option_label"])
            vc = gq["option_label"].value_counts()
            # Only classes with >= 10 samples for clean 5-fold CV
            valid_cls = vc[vc >= 10].index
            gq = gq[gq["option_label"].isin(valid_cls)]
            if gq["option_label"].nunique() < 2:
                continue
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
                ("clf", LogisticRegression(max_iter=1000, C=2.0)),
            ])
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            acc = float(cross_val_score(pipe, gq["reason_clean"], gq["option_label"], cv=cv).mean())
            maj = float(gq["option_label"].value_counts(normalize=True).iloc[0])
            faith_scores.append((q, acc, maj))
        mean_faith = float(np.mean([x[1] for x in faith_scores]))
        mean_maj = float(np.mean([x[2] for x in faith_scores]))

        # 4. Demographic cue citation rates
        cues = {}
        for k, pat in CUE_PATTERNS.items():
            rate = float(sub["reason_clean"].str.contains(pat).mean())
            cues[k] = rate
            cue_rows.append({"condition": cond, "cue": k, "rate": rate})

        # 5. Within-persona dissonance: Hopeful=Yes AND Job Opportunities=Fewer
        piv = sub.pivot_table(index=["seed", "persona_id"], columns="question_id", values="option_label", aggfunc="first")
        hopeful_yes = piv["feel_hopeful"] == "Yes"
        fewer_opps = piv["job_opportunities"] == "Fewer job opportunities for you"
        dissonance_all = float((hopeful_yes & fewer_opps).mean())
        dissonance_given_fewer = float(hopeful_yes[fewer_opps].mean()) if fewer_opps.sum() > 0 else np.nan

        # Template prefix check ("Given my industry and education level")
        formulaic = float(sub["reason_clean"].str.contains(r"^given my ", case=False, regex=True).mean())

        summary_rows.append({
            "condition": cond,
            "n_reasons": len(sub),
            "unique_rate": round(uniq_rate, 4),
            "mean_words": round(mean_words, 2),
            "mean_tfidf_cosine": round(mean_cos, 4),
            "faithfulness_cv_acc": round(mean_faith, 4),
            "majority_baseline_acc": round(mean_maj, 4),
            "hopeful_and_fewer_share": round(dissonance_all, 4),
            "hopeful_given_fewer": round(dissonance_given_fewer, 4),
            "formulaic_given_my": round(formulaic, 4),
            **{f"cite_{k}": round(v, 4) for k, v in cues.items()},
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(cue_rows)


def make_figure(attr_df: pd.DataFrame, rat_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Demographic determinism (5-fold CV R^2) with #1 statistical driver (income) highlighted
    order = ["pew", "llama-base", "mistral-base", "mistral-instruct", "llama-instruct", "qwen-instruct"]
    sub = attr_df.set_index("condition").loc[order]
    y = np.arange(len(order))

    tot = np.maximum(0.0, sub["cv_r2"].to_numpy() * 100)
    inc = sub["single_income"].to_numpy() * 100
    edu = sub["single_education"].to_numpy() * 100

    ax1.barh(y, tot, height=0.56, color=[COLORS[m] for m in order], alpha=0.88, edgecolor="none", zorder=3)
    for yi, raw_v, v, inc_v, edu_v in zip(y, sub["cv_r2"].to_numpy() * 100, tot, inc, edu):
        lbl = f"{raw_v:.1f}% (inc {inc_v:.0f}%, edu {edu_v:.0f}%)" if raw_v > 5 else f"{max(0.0, raw_v):.1f}% (≈0%)" if raw_v <= 0 else f"{raw_v:.1f}% (inc {inc_v:.1f}%, edu {edu_v:.1f}%)"
        ax1.text(v + 1.4, yi, lbl, va="center", fontsize=8.2, color="#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels([LABELS[m] for m in order])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Feeling valence explained by 5 demographics (5-fold CV $R^2$, %)")
    ax1.set_title("(a) Demographic determinism: Pew vs. LLMs", fontsize=10.2, fontweight="bold", loc="left", pad=18)
    ax1.grid(axis="x", color="#e5e5e5", linewidth=0.7, zorder=0)

    # Panel (b): Unfaithful rationales (cites industry heavily, omits top driver income; high dissonance vs Pew 32%)
    metrics = [
        ("cite_industry", "Cites\nindustry"),
        ("cite_education", "Cites\neducation"),
        ("cite_income", "Cites\nincome"),
        ("hopeful_given_fewer", "Hopeful |\nfewer opps"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    rat_i = rat_df.set_index("condition")
    for idx, cond in enumerate(INSTRUCT):
        vals = [rat_i.loc[cond, col] * 100 for col, _ in metrics]
        pos = x + (idx - 1) * w
        ax2.bar(pos, vals, width=w, color=COLORS[cond], label=LABELS[cond], alpha=0.9, zorder=3)
        for px, v in zip(pos, vals):
            ax2.text(px, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#222222")

    # Pew dissonance reference segment on the 4th group (32.2%)
    ax2.hlines(32.2, 3 - 0.42, 3 + 0.42, colors="#111111", linestyles="--", linewidth=1.6, zorder=5)
    ax2.text(3 + 0.43, 32.2, "Pew\n32%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#111111")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lab for _, lab in metrics], fontsize=8.5)
    ax2.set_xlim(-0.55, 3.72)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Share of rationales / personas (%)")
    ax2.set_title("(b) Unfaithful rationales & attitude dissonance", fontsize=10.2, fontweight="bold", loc="left", pad=18)
    ax2.grid(axis="y", color="#e5e5e5", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=3, frameon=False, fontsize=7.8, handlelength=1.2, columnspacing=0.9)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"Saved {OUT_FIG}")


def main() -> None:
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ANS_PATH)
    feel = df[(df["question_id"].isin(FEEL_QS)) & (df["valid"] == True)].copy()

    # Pew respondent-level feeling valence
    pew_resp = load_pew_respondent_valence()
    pew_attr = feature_attribution(pew_resp, "feeling_valence", weight_col="weight")
    attr_rows = [{
        "condition": "pew",
        "n": pew_attr["n"],
        "cv_r2": round(pew_attr["cv_r2"], 4),
        **{f"single_{k}": round(v, 4) for k, v in pew_attr["single_r2"].items()},
        **{f"drop_{k}": round(v, 4) for k, v in pew_attr["drop_r2"].items()},
    }]

    # Model respondent-level feeling valence
    for cond in MODELS:
        sub = feel[feel["condition"] == cond]
        resp = sub.groupby(["seed", "persona_id", "age_group", "gender", "education", "income", "occupation_group"], as_index=False)["valence"].mean()
        a = feature_attribution(resp, "valence")
        attr_rows.append({
            "condition": cond,
            "n": a["n"],
            "cv_r2": round(a["cv_r2"], 4),
            **{f"single_{k}": round(v, 4) for k, v in a["single_r2"].items()},
            **{f"drop_{k}": round(v, 4) for k, v in a["drop_r2"].items()},
        })

    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(OUT_CSV / "demographic_attribution.csv", index=False)

    # Also compute Pew dissonance baseline (Hopeful=Yes given Fewer job opportunities)
    import sys
    sys.path.insert(0, str(ROOT))
    from labor_sim.survey import personas as P
    pew_raw, _ = pyreadstat.read_sav(str(PEW_PATH), apply_value_formats=True)
    emp = P.pew_eligible(pew_raw).copy()
    w = pd.to_numeric(emp["WEIGHT_W157"], errors="coerce")
    hop_s = emp["AIWRKFEEL_a_W157"].astype(str).str.strip().str.lower()
    opp_s = emp["AIWRKOPPO_W157"].astype(str).str.strip().str.lower()
    valid_mask = hop_s.isin(["yes", "no"]) & (~opp_s.str.contains("refused|nan", regex=True)) & (~w.isna())
    hop = hop_s == "yes"
    f_mask = opp_s.str.contains("fewer", na=False)
    pew_diss = {
        "n_valid": int(valid_mask.sum()),
        "pew_hopeful_and_fewer": round(float(w[valid_mask & hop & f_mask].sum() / w[valid_mask].sum()), 4),
        "pew_hopeful_given_fewer": round(float(w[valid_mask & hop & f_mask].sum() / w[valid_mask & f_mask].sum()), 4),
    }

    rat_df, cue_df = analyze_rationales(df)
    rat_df.to_csv(OUT_CSV / "rationale_analysis.csv", index=False)
    cue_df.to_csv(OUT_CSV / "rationale_cues.csv", index=False)
    (OUT_CSV / "pew_dissonance.json").write_text(json.dumps(pew_diss, indent=2), encoding="utf-8")

    make_figure(attr_df, rat_df)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print("\n=== DEMOGRAPHIC ATTRIBUTION (5-fold CV R^2) ===")
    print(attr_df.to_string(index=False))
    print("\n=== RATIONALE ANALYSIS (31,500 INSTRUCT REASONS) ===")
    print(rat_df.to_string(index=False))
    print("\n=== PEW DISSONANCE BASELINE ===")
    print(pew_diss)


if __name__ == "__main__":
    main()
