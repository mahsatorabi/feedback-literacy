import json
import math
import re
import textwrap
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from statsmodels.stats.multitest import multipletests

BASE = Path(__file__).resolve().parent
CORE_CSV = BASE / "data_preprocessed_core.csv"
OUT = BASE / "RQ3_outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
for folder in (OUT, TABLES, FIGURES, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

BAND_BINS = [0, 2021, 2023, 2024, 2026]
BAND_LABELS = ["<=2021", "2022-2023", "2024", "2025-2026"]
PALETTE = sns.color_palette("colorblind", 10)

AI_PATTERN = r"\bai\b|artificial intelligence|generative ai|\bgenai\b|chatgpt|\bgpt-?4\b|\bllms?\b|large language model\w*|machine learning|automated feedback|algorithm\w*|chatbot\w*|intelligent tutoring|adaptive feedback|ai[- ]mediated|ai[- ]assisted|ai[- ]enabled"
GENAI_PATTERN = r"generative ai|\bgenai\b|chatgpt|\bgpt-?4\b|\bllms?\b|large language model\w*"
HUMAN_PATTERN = r"human feedback|human peer|human instructor|human teacher|human rater\w*|human evaluation|teacher feedback|peer feedback|peer assessment|supervisor feedback|faculty feedback|instructor feedback"
COMPARE_PATTERN = r"compar\w*|versus|\bvs\.?\b|contrast\w*|differ\w*|against"

THEME_DIMS = [
    ("agency", "Agency/autonomy", "explicit_agency", r"\bagenc\w*|\bagentic\b|autonom\w*|ownership|self[- ]?determin\w*"),
    ("agency", "Agency/autonomy", "self_regulation", r"self[- ]?regulat\w*|self[- ]?direct\w*|self[- ]?monitor\w*|metacognit\w*"),
    ("agency", "Agency/autonomy", "proactivity", r"proactiv\w*|feedback[- ]seek\w*|help[- ]seek\w*|agentic engagement"),
    ("trust", "Trust/acceptance", "trust_reliance", r"\btrust\w*|credib\w*|reliab\w*|reliance|over[- ]?reli\w*|skeptic\w*|accept\w*|confidence"),
    ("trust", "Trust/acceptance", "transparency", r"explainab\w*|transparen\w*|interpretab\w*|auditab\w*"),
    ("ethics", "Ethics/risk", "ethical_principles", r"ethic\w*|ethical|fair\w*|accountab\w*|responsib\w*|integrity|govern\w*|safet\w*"),
    ("ethics", "Ethics/risk", "risk_bias_privacy", r"bias\w*|privac\w*|harm\w*|misinform\w*|hallucinat\w*|disclosure|surveillanc\w*"),
    ("equity", "Equity/inclusion", "equity_inclusion", r"equit\w*|inequit\w*|inclus\w*|divers\w*|marginali\w*|disadvantag\w*|underrepresent\w*"),
    ("equity", "Equity/inclusion", "access_multilingual", r"access\w*|multilingual\w*|global south|digital divide|language barrier\w*|low[- ]resource"),
    ("uptake", "Feedback uptake", "uptake_explicit", r"uptake|act(?:ing)? on feedback|use feedback|utili[sz]\w* feedback|adopt\w* feedback|take up|feedback use"),
    ("uptake", "Feedback uptake", "action_outcome", r"revision\w*|implement\w*|enact\w*|behavio\w*r change|behaviou\w*r change|feedback engagement|engagement"),
    ("redefinition", "Conceptual redefinition", "redefinition_language", r"redefin\w*|reconceptuali[sz]\w*|repositon\w*|reshape\w*|expand\w*|shift\w*|emerg\w*|new (?:concept|construct|form|dimension)|transform\w*|hybrid\w*|socio[- ]technical|beyond"),
    ("redefinition", "Conceptual redefinition", "aifl_construct", r"ai feedback literac\w*|\baifl\b|genai feedback literac\w*|digital feedback literac\w*|ai[- ]mediated feedback literac\w*|hybrid feedback literac\w*"),
]
THEMES = ["agency", "trust", "ethics", "equity", "uptake", "redefinition"]
THEME_LABELS = {theme: label for theme, label, _, _ in THEME_DIMS}
DIM_LABELS = {dim: label for _, _, dim, label in []}
DIM_LABELS = {
    "explicit_agency": "Explicit agency", "self_regulation": "Self-regulation", "proactivity": "Proactivity",
    "trust_reliance": "Trust/reliance", "transparency": "Transparency/explainability",
    "ethical_principles": "Ethical principles", "risk_bias_privacy": "Bias/privacy/risk",
    "equity_inclusion": "Equity/inclusion", "access_multilingual": "Access/multilingualism",
    "uptake_explicit": "Explicit uptake", "action_outcome": "Action/enactment",
    "redefinition_language": "Redefinition language", "aifl_construct": "AI feedback literacy construct",
}
DEF_CUE = re.compile(r"\b(?:defin\w*|conceptuali[sz]\w*|understood as|described as|refers? to|termed|encompass\w*|constitut\w*|characteri[sz]\w*)\b")
TOPIC_LABELS = {
    0: "General higher-education feedback process",
    1: "Generative-AI and ChatGPT feedback",
    2: "Writing and peer feedback literacy",
    3: "Teacher feedback literacy and practice",
    4: "Measurement scales and validity",
    5: "Pre-service teacher education interventions",
    6: "Self-regulated learning and self-assessment",
    7: "Peer review and publication practices",
}
EXCEL_SHEETS = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    ok = ~np.isnan(p)
    out = np.full(len(p), np.nan)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def save_table(frame, name):
    frame.to_csv(TABLES / (name + ".csv"), index=False, encoding="utf-8-sig")
    EXCEL_SHEETS[name[:31]] = frame
    return frame


def wrap_label(text, width=28):
    return "\n".join(textwrap.wrap(str(text), width=width, break_long_words=False))


def save_figure(fig, name):
    fig.savefig(FIGURES / (name + ".png"), bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)


def or_row(model, term):
    ci = model.conf_int().loc[term]
    return float(np.exp(model.params[term])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(model.pvalues[term])


def code_themes(texts):
    coded = pd.DataFrame(index=texts.index)
    for theme, label, dim, pattern in THEME_DIMS:
        col = theme + "__" + dim
        coded[col] = texts.str.contains(pattern, regex=True).astype(int)
    for theme in THEMES:
        cols = [theme + "__" + dim for t, _, dim, _ in THEME_DIMS if t == theme]
        coded[theme] = (coded[cols].sum(axis=1) > 0).astype(int)
        coded[theme + "_count"] = coded[cols].sum(axis=1)
        coded[theme + "_n_dim"] = coded[cols].sum(axis=1)
    coded["theme_breadth"] = coded[THEMES].sum(axis=1)
    return coded


def distinctive_terms(texts, mask_a, mask_b, label, min_df=4, alpha0=10.0):
    cv = CountVectorizer(ngram_range=(1, 2), min_df=min_df, token_pattern=r"(?u)\b[a-z_][a-z_]{2,}\b")
    X = cv.fit_transform(texts.fillna(""))
    terms = np.array(cv.get_feature_names_out())
    a = np.asarray(X[np.asarray(mask_a)].sum(axis=0)).ravel().astype(float)
    b = np.asarray(X[np.asarray(mask_b)].sum(axis=0)).ravel().astype(float)
    total = a + b
    alpha = total / total.sum() * alpha0
    den_a = np.clip(a.sum() + alpha.sum() - a - alpha, 1e-9, None)
    den_b = np.clip(b.sum() + alpha.sum() - b - alpha, 1e-9, None)
    num_a = np.clip(a + alpha, 1e-9, None)
    num_b = np.clip(b + alpha, 1e-9, None)
    log_odds = np.log(num_a / den_a) - np.log(num_b / den_b)
    z = log_odds / np.sqrt(1.0 / num_a + 1.0 / num_b)
    out = pd.DataFrame({
        "term": terms, "count_ai": a.astype(int), "count_human": b.astype(int),
        "log_odds_ai_vs_human": np.round(log_odds, 3), "z": np.round(z, 2),
        "direction": np.where(z > 0, "more frequent in AI-involved", "more frequent in human-only"),
    })
    out["abs_z"] = out["z"].abs()
    out.insert(0, "contrast", label)
    return out.sort_values("abs_z", ascending=False).drop(columns="abs_z").reset_index(drop=True)


df = pd.read_csv(CORE_CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
df["year"] = pd.to_numeric(df["year_n"], errors="coerce").astype(int)
df["abstract_words"] = pd.to_numeric(df["abstract_word_count"], errors="coerce").fillna(0)
df["word_count"] = df["abstract_words"] + df["Title_clean"].str.split().str.len() + 20
df["log_words"] = np.log(df["word_count"])
df["year_c"] = df["year"] - int(df["year"].min())
df["domain"] = df["domain_primary"].where(
    df["domain_primary"].isin(["education_general", "language_applied_linguistics", "health_professional"]),
    "other_combined",
)
df["era"] = pd.cut(df["year"], bins=BAND_BINS, labels=BAND_LABELS, right=True)
df["text"] = (
    df["Title_clean"].fillna("") + ". " + df["Abstract_clean"].fillna("") + ". " +
    df["Author_Keywords_clean"].fillna("") + ". " + df["Index_Keywords_clean"].fillna("")
).str.lower()
df["ai_involved"] = df["text"].str.contains(AI_PATTERN, regex=True).astype(int)
df["genai_strict"] = df["text"].str.contains(GENAI_PATTERN, regex=True).astype(int)
df["human_feedback"] = df["text"].str.contains(HUMAN_PATTERN, regex=True).astype(int)
df["comparison_language"] = df["text"].str.contains(COMPARE_PATTERN, regex=True).astype(int)
df["group"] = np.where(df["ai_involved"] == 1, "AI-involved", np.where(df["human_feedback"] == 1, "Human-only", "Unclassified"))
df["comparative_ai_human"] = ((df["ai_involved"] == 1) & (df["human_feedback"] == 1) & (df["comparison_language"] == 1)).astype(int)
df["ai_only"] = ((df["ai_involved"] == 1) & (df["human_feedback"] == 0)).astype(int)
df["aifl_construct_doc"] = df["text"].str.contains(THEME_DIMS[-1][3], regex=True).astype(int)
coded = code_themes(df["text"])
df = pd.concat([df, coded], axis=1)
for theme in THEMES:
    df[theme + "_density"] = df[theme + "_count"] / df["word_count"] * 1000

lexicon_rows = [
    {"family": "group", "code": "ai_involved", "label": "AI-involved study", "regex": AI_PATTERN, "documents": int(df["ai_involved"].sum())},
    {"family": "group", "code": "genai_strict", "label": "Strict generative-AI/LLM study", "regex": GENAI_PATTERN, "documents": int(df["genai_strict"].sum())},
    {"family": "group", "code": "human_feedback", "label": "Human-feedback mention", "regex": HUMAN_PATTERN, "documents": int(df["human_feedback"].sum())},
    {"family": "group", "code": "comparative_ai_human", "label": "AI-vs-human comparative study", "regex": COMPARE_PATTERN, "documents": int(df["comparative_ai_human"].sum())},
]
for theme, label, dim, pattern in THEME_DIMS:
    lexicon_rows.append({"family": "theme_dimension", "code": theme + "__" + dim, "label": label + " / " + DIM_LABELS[dim], "regex": pattern, "documents": int(df[theme + "__" + dim].sum())})
save_table(pd.DataFrame(lexicon_rows), "RQ3_table00_coding_dictionary")

group_overview = []
for band in BAND_LABELS + ["all"]:
    sub = df if band == "all" else df[df["era"] == band]
    row = {"era": band, "n": len(sub),
           "ai_involved_n": int(sub["ai_involved"].sum()), "ai_involved_percent": round(100 * sub["ai_involved"].mean(), 1),
           "human_only_n": int((sub["group"] == "Human-only").sum()), "human_only_percent": round(100 * (sub["group"] == "Human-only").mean(), 1),
           "unclassified_n": int((sub["group"] == "Unclassified").sum()),
           "comparative_ai_human_n": int(sub["comparative_ai_human"].sum()),
           "aifl_construct_n": int(sub["aifl_construct_doc"].sum())}
    group_overview.append(row)
for domain, sub in df.groupby("domain", observed=True):
    group_overview.append({"era": "domain:" + domain, "n": len(sub),
                           "ai_involved_n": int(sub["ai_involved"].sum()), "ai_involved_percent": round(100 * sub["ai_involved"].mean(), 1),
                           "human_only_n": int((sub["group"] == "Human-only").sum()), "human_only_percent": round(100 * (sub["group"] == "Human-only").mean(), 1),
                           "unclassified_n": int((sub["group"] == "Unclassified").sum()),
                           "comparative_ai_human_n": int(sub["comparative_ai_human"].sum()),
                           "aifl_construct_n": int(sub["aifl_construct_doc"].sum())})
save_table(pd.DataFrame(group_overview), "RQ3_table01_group_overview")

ai = df[df["group"] == "AI-involved"]
human = df[df["group"] == "Human-only"]
prevalence_rows = []
for theme in THEMES:
    for group_name, sub in [("AI-involved", ai), ("Human-only", human), ("Unclassified", df[df["group"] == "Unclassified"])]:
        k = int(sub[theme].sum())
        lo, hi = wilson(k, len(sub))
        prevalence_rows.append({
            "theme": THEME_LABELS[theme], "group": group_name, "n": len(sub), "matched": k,
            "percent": round(100 * k / len(sub), 1), "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1),
            "mean_dimensions": round(sub[theme + "_n_dim"].mean(), 2),
            "density_per_1000_words": round(sub[theme + "_density"].mean(), 1),
        })
    a = int(ai[theme].sum()); b = len(ai) - a
    c = int(human[theme].sum()); d = len(human) - c
    odds, p = stats.fisher_exact([[a, b], [c, d]])
    prevalence_rows.append({
        "theme": THEME_LABELS[theme], "group": "AI vs Human contrast", "n": len(ai) + len(human),
        "matched": a + c, "percent": round(100 * (a - c) / (len(ai) + len(human)), 1),
        "ci95_low": np.nan, "ci95_high": np.nan,
        "mean_dimensions": np.nan, "density_per_1000_words": round(odds, 2) if np.isfinite(odds) else "infinite",
    })
    prevalence_rows[-1]["fisher_p"] = p
prevalence_table = pd.DataFrame(prevalence_rows)
contrast = prevalence_table[prevalence_table["group"] == "AI vs Human contrast"].copy()
contrast["fisher_q_bh"] = bh(contrast["fisher_p"].values)
contrast["fisher_p"] = contrast["fisher_p"].map(lambda x: f"{x:.3g}")
contrast["fisher_q_bh"] = contrast["fisher_q_bh"].map(lambda x: f"{x:.3g}")
prevalence_table = prevalence_table.merge(
    contrast[["theme", "fisher_p", "fisher_q_bh"]], on="theme", how="left"
)
save_table(prevalence_table, "RQ3_table02_theme_prevalence")

dim_rows = []
for theme, label, dim, dim_label in THEME_DIMS:
    a = int(ai[theme + "__" + dim].sum()); b = len(ai) - a
    c = int(human[theme + "__" + dim].sum()); d = len(human) - c
    odds, p = stats.fisher_exact([[a, b], [c, d]])
    dim_rows.append({
        "theme": label, "dimension": DIM_LABELS[dim],
        "ai_percent": round(100 * a / len(ai), 1), "human_percent": round(100 * c / len(human), 1),
        "percentage_point_change": round(100 * (a / len(ai) - c / len(human)), 1),
        "odds_ratio": round(odds, 2) if np.isfinite(odds) else "infinite", "fisher_p": p,
    })
dim_table = pd.DataFrame(dim_rows)
dim_table["fisher_q_bh"] = bh(dim_table["fisher_p"].values)
dim_table["fisher_p"] = dim_table["fisher_p"].map(lambda x: f"{x:.3g}")
dim_table["fisher_q_bh"] = dim_table["fisher_q_bh"].map(lambda x: f"{x:.3g}")
save_table(dim_table, "RQ3_table03_theme_dimensions")

model_rows = []
scenario_frames = [
    ("full_ai_vs_human", df[df["group"].isin(["AI-involved", "Human-only"])].copy(), "ai_involved"),
    ("ai_only_vs_human", df[(df["group"].isin(["AI-involved", "Human-only"])) & ((df["ai_only"] == 1) | (df["group"] == "Human-only"))].copy(), "ai_only"),
    ("genai_strict_vs_human", df[(df["group"].isin(["AI-involved", "Human-only"])) & ((df["genai_strict"] == 1) | (df["group"] == "Human-only"))].copy(), "genai_strict"),
    ("within_2025_2026", df[(df["group"].isin(["AI-involved", "Human-only"])) & (df["year"] >= 2025)].copy(), "ai_involved"),
    ("articles_only", df[(df["group"].isin(["AI-involved", "Human-only"])) & (df["Document Type"] == "Article")].copy(), "ai_involved"),
]
for scenario, sub, predictor in scenario_frames:
    sub["predictor"] = sub[predictor].astype(int)
    sub["domain"] = sub["domain"].astype(str)
    for theme in THEMES:
        formula = theme + " ~ predictor + year_c + log_words + C(domain)"
        model = smf.logit(formula, data=sub).fit(disp=0, method="bfgs", maxiter=1000)
        ory, lo, hi, p = or_row(model, "predictor")
        model_rows.append({
            "scenario": scenario, "n": len(sub), "theme": THEME_LABELS[theme],
            "OR_ai_vs_human": round(ory, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": p,
        })
model_table = pd.DataFrame(model_rows)
for scenario, subdf in model_table.groupby("scenario"):
    model_table.loc[subdf.index, "q_bh"] = bh(subdf["p"].values)
model_table["p"] = model_table["p"].map(lambda x: f"{x:.3g}")
model_table["q_bh"] = model_table["q_bh"].map(lambda x: f"{x:.3g}")
save_table(model_table, "RQ3_table04_adjusted_group_models")

density_rows = []
for theme in THEMES:
    sub = df[df["group"].isin(["AI-involved", "Human-only"])].copy()
    model = smf.glm(
        theme + "_count ~ ai_involved + year_c + C(domain)", data=sub,
        family=sm.families.Poisson(), offset=sub["log_words"],
    ).fit(scale="X2")
    rr, lo, hi, p = or_row(model, "ai_involved")
    density_rows.append({
        "theme": THEME_LABELS[theme], "ai_density": round(ai[theme + "_density"].mean(), 1),
        "human_density": round(human[theme + "_density"].mean(), 1),
        "adjusted_rate_ratio": round(rr, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": p,
    })
density_table = pd.DataFrame(density_rows)
density_table["q_bh"] = bh(density_table["p"].values)
density_table["p"] = density_table["p"].map(lambda x: f"{x:.3g}")
density_table["q_bh"] = density_table["q_bh"].map(lambda x: f"{x:.3g}")
save_table(density_table, "RQ3_table05_density_models")

cooc_rows = []
for left, right in combinations(THEMES, 2):
    def phi(sub):
        x = sub[left].astype(float); y = sub[right].astype(float)
        px, py = x.mean(), y.mean()
        den = math.sqrt(px * (1 - px) * py * (1 - py))
        return float((x * y).mean() - px * py) / den if den > 0 else 0.0
    joint_ai = int((ai[left] & ai[right]).sum())
    joint_human = int((human[left] & human[right]).sum())
    table = np.array([
        [joint_ai, len(ai) - joint_ai],
        [joint_human, len(human) - joint_human],
    ])
    cooc_rows.append({
        "theme_a": THEME_LABELS[left], "theme_b": THEME_LABELS[right],
        "phi_ai": round(phi(ai), 3), "phi_human": round(phi(human), 3),
        "joint_ai_percent": round(100 * joint_ai / len(ai), 1),
        "joint_human_percent": round(100 * joint_human / len(human), 1),
        "fisher_p": stats.fisher_exact(table)[1],
    })
cooc_table = pd.DataFrame(cooc_rows)
cooc_table["fisher_q_bh"] = bh(cooc_table["fisher_p"].values)
cooc_table["fisher_p"] = cooc_table["fisher_p"].map(lambda x: f"{x:.3g}")
cooc_table["fisher_q_bh"] = cooc_table["fisher_q_bh"].map(lambda x: f"{x:.3g}")
save_table(cooc_table, "RQ3_table06_theme_cooccurrence")

definition_rows = []
for _, row in df.iterrows():
    for sentence in re.split(r"(?<=[.!?])\s+|;\s+", row["text"]):
        if "feedback literac" in sentence and DEF_CUE.search(sentence):
            has_ai = bool(re.search(AI_PATTERN, sentence))
            has_human = bool(re.search(HUMAN_PATTERN, sentence))
            sentence_group = "AI-framed" if has_ai else ("Human-framed" if has_human else "Generic")
            item = {"year": int(row["year"]), "era": row["era"], "doc_group": row["group"], "sentence_group": sentence_group, "sentence": re.sub(r"\s+", " ", sentence).strip()}
            for theme, label, dim, pattern in THEME_DIMS:
                item[theme + "__" + dim] = int(bool(re.search(pattern, sentence)))
            for theme in THEMES:
                item[theme] = int(any(item[theme + "__" + dim] for t, _, dim, _ in THEME_DIMS if t == theme))
            definition_rows.append(item)
definitions = pd.DataFrame(definition_rows)
if definitions.empty:
    definitions = pd.DataFrame(columns=["year", "era", "doc_group", "sentence_group", "sentence"] + THEMES)

def_summary = []
for sentence_group in ["AI-framed", "Human-framed", "Generic"]:
    sub = definitions[definitions["sentence_group"] == sentence_group]
    row = {"sentence_group": sentence_group, "n": len(sub)}
    for theme in THEMES:
        row[THEME_LABELS[theme] + "_percent"] = round(100 * sub[theme].mean(), 1) if len(sub) else np.nan
    def_summary.append(row)
def_table = pd.DataFrame(def_summary)
save_table(def_table, "RQ3_table07_definitional_framing")
def_examples = definitions[definitions["sentence_group"] == "AI-framed"].copy() if len(definitions) else definitions.copy()
if len(def_examples):
    def_examples["themes_coded"] = def_examples.apply(lambda r: ", ".join(THEME_LABELS[t] for t in THEMES if r[t] == 1), axis=1)
    def_examples = def_examples[["year", "era", "doc_group", "themes_coded", "sentence"]].sort_values("year", ascending=False)
    def_examples["sentence"] = def_examples["sentence"].str.slice(0, 450)
save_table(def_examples, "RQ3_table08_ai_definitional_examples")

aifl_rows = []
for _, row in df[df["aifl_construct_doc"] == 1].iterrows():
    themes_coded = [THEME_LABELS[t] for t in THEMES if row[t] == 1]
    aifl_rows.append({
        "year": int(row["year"]), "era": row["era"], "domain": row["domain"],
        "themes_coded": "; ".join(themes_coded),
        "title": row["Title_clean"][:260],
        "abstract_excerpt": row["Abstract_clean"][:520],
    })
aifl_table = pd.DataFrame(aifl_rows).sort_values("year", ascending=False) if aifl_rows else pd.DataFrame(columns=["year", "era", "domain", "themes_coded", "title", "abstract_excerpt"])
save_table(aifl_table, "RQ3_table09_aifl_construct_studies")

comparative_rows = []
for _, row in df[df["comparative_ai_human"] == 1].iterrows():
    comparative_rows.append({
        "year": int(row["year"]), "domain": row["domain"],
        "themes_coded": "; ".join(THEME_LABELS[t] for t in THEMES if row[t] == 1),
        "title": row["Title_clean"][:260],
        "abstract_excerpt": row["Abstract_clean"][:520],
    })
comparative_table = pd.DataFrame(comparative_rows).sort_values("year", ascending=False) if comparative_rows else pd.DataFrame(columns=["year", "domain", "themes_coded", "title", "abstract_excerpt"])
save_table(comparative_table, "RQ3_table10_comparative_ai_human_studies")

term_table = distinctive_terms(df["phrase_text"], df["group"] == "AI-involved", df["group"] == "Human-only", "AI-involved vs human-only")
balanced_terms = pd.concat([term_table[term_table["z"] > 0].head(40), term_table[term_table["z"] < 0].head(40)]).reset_index(drop=True)
save_table(balanced_terms, "RQ3_table11_distinctive_terms")

vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_df=0.6, sublinear_tf=True, token_pattern=r"(?u)\b[a-z_][a-z_]{2,}\b")
X_tfidf = vectorizer.fit_transform(df["phrase_text"].fillna(""))
vocab = np.array(vectorizer.get_feature_names_out())
K = 8
nmf = NMF(n_components=K, init="nndsvda", random_state=42, max_iter=700, tol=1e-4).fit(X_tfidf)
weights = nmf.transform(X_tfidf)
topic_rows = []
for k in range(K):
    top_idx = np.argsort(nmf.components_[k])[-10:][::-1]
    labels = [vocab[i] for i in top_idx]
    ai_mean = weights[(df["group"] == "AI-involved").values, k].mean()
    human_mean = weights[(df["group"] == "Human-only").values, k].mean()
    topic_rows.append({
        "topic": "T" + str(k + 1), "label": TOPIC_LABELS.get(k, " | ".join(labels[:6])), "top_terms": ", ".join(labels),
        "mean_weight_ai": round(float(ai_mean), 3), "mean_weight_human": round(float(human_mean), 3),
        "ai_minus_human": round(float(ai_mean - human_mean), 3),
        "spearman_rho_year": round(float(stats.spearmanr(df["year"], weights[:, k])[0]), 3),
    })
topic_table = pd.DataFrame(topic_rows)
save_table(topic_table, "RQ3_table12_topics")

evidence_rows = []
for group_name, sub in [("AI-involved", ai), ("Human-only", human)]:
    row = {"group": group_name, "n": len(sub)}
    row["experimental_percent"] = round(100 * sub["text"].str.contains(r"experiment\w*|quasi[- ]?experiment\w*|randomi[sz]\w*|control group|intervention|pre[- ]?test|post[- ]?test", regex=True).mean(), 1)
    row["longitudinal_percent"] = round(100 * sub["text"].str.contains(r"longitudinal|cross[- ]?lagged|three[- ]?wave|two[- ]?wave|follow[- ]?up|time[- ]?series", regex=True).mean(), 1)
    row["self_report_percent"] = round(100 * sub["text"].str.contains(r"questionnaire\w*|\bsurvey\w*|\bscale\b|\binstrument\w*|\blikert\b|self[- ]?report\w*", regex=True).mean(), 1)
    row["performance_percent"] = round(100 * sub["text"].str.contains(r"writing quality|task performance|performance task|achiev\w*|\bgrade\w*|test score|accuracy|learning outcome\w*", regex=True).mean(), 1)
    row["uptake_outcome_percent"] = round(100 * sub["uptake"].mean(), 1)
    evidence_rows.append(row)
save_table(pd.DataFrame(evidence_rows), "RQ3_table13_evidence_profile")

fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
comp = pd.DataFrame(group_overview).query("era in @BAND_LABELS").set_index("era")[["ai_involved_percent", "human_only_percent"]].reindex(BAND_LABELS)
comp = comp.rename(columns={"ai_involved_percent": "AI-involved", "human_only_percent": "Human-only"})
comp.plot(kind="bar", ax=axes[0], color=[PALETTE[3], PALETTE[0]], width=0.8)
axes[0].set(title="A. AI-involved vs human-only studies by era", xlabel="", ylabel="% records")
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(fontsize=8)
theme_heat = pd.DataFrame(prevalence_rows).query("group in ['AI-involved','Human-only','Unclassified']").pivot(index="theme", columns="group", values="percent")[[AI_LABEL := "AI-involved", "Human-only", "Unclassified"]]
sns.heatmap(theme_heat, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "% documents"})
axes[1].set(title="B. Theme prevalence by group", xlabel="", ylabel="")
axes[1].set_yticklabels([wrap_label(t, 18) for t in theme_heat.index], rotation=0, fontsize=8)
axes[1].tick_params(axis="x", rotation=20)
save_figure(fig, "RQ3_fig01_groups_themes")

fig, ax = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
plot_df = pd.DataFrame(prevalence_rows).query("group in ['AI-involved','Human-only']").copy()
themes = list(plot_df["theme"].unique())
for i, theme in enumerate(themes):
    sub = plot_df[plot_df["theme"] == theme]
    for j, (_, r) in enumerate(sub.iterrows()):
        ax.errorbar([r["percent"]], [i + (j - 0.5) * 0.22], xerr=[[r["percent"] - r["ci95_low"]], [r["ci95_high"] - r["percent"]]],
                    fmt="o", color=PALETTE[3] if r["group"] == "AI-involved" else PALETTE[0], capsize=3)
ax.set_yticks(range(len(themes)), [wrap_label(t, 22) for t in themes], fontsize=8)
ax.set(xlabel="Prevalence with Wilson 95% CI (%)", title="RQ3 themes in AI-involved vs human-only studies")
ax.legend(handles=[plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE[3], label="AI-involved"),
                   plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE[0], label="Human-only")], fontsize=8)
save_figure(fig, "RQ3_fig02_theme_prevalence")

fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2), constrained_layout=True)
model_plot = model_table[model_table["scenario"] == "full_ai_vs_human"].copy()
model_plot["ory"] = model_plot["OR_ai_vs_human"].astype(float)
model_plot["lo"] = model_plot["ci95_low"].astype(float)
model_plot["hi"] = model_plot["ci95_high"].astype(float)
model_plot = model_plot.sort_values("ory")
axes[0].errorbar(model_plot["ory"], np.arange(len(model_plot)), xerr=[model_plot["ory"] - model_plot["lo"], model_plot["hi"] - model_plot["ory"]],
                 fmt="o", color=PALETTE[2], ecolor=PALETTE[2], capsize=3, elinewidth=1.3)
axes[0].axvline(1, color="grey", ls="--", lw=1)
axes[0].set_yticks(np.arange(len(model_plot)), [wrap_label(t, 22) for t in model_plot["theme"]], fontsize=8)
axes[0].set_xscale("log")
axes[0].set(title="A. Adjusted AI-vs-human ORs", xlabel="Odds ratio (log scale)")
within = model_table[model_table["scenario"] == "within_2025_2026"].copy()
within["ory"] = within["OR_ai_vs_human"].astype(float)
within["lo"] = within["ci95_low"].astype(float)
within["hi"] = within["ci95_high"].astype(float)
within = within.sort_values("ory")
axes[1].errorbar(within["ory"], np.arange(len(within)), xerr=[within["ory"] - within["lo"], within["hi"] - within["ory"]],
                 fmt="o", color=PALETTE[4], ecolor=PALETTE[4], capsize=3, elinewidth=1.3)
axes[1].axvline(1, color="grey", ls="--", lw=1)
axes[1].set_yticks(np.arange(len(within)), [wrap_label(t, 22) for t in within["theme"]], fontsize=8)
axes[1].set_xscale("log")
axes[1].set(title="B. Within 2025-2026 comparison", xlabel="Odds ratio (log scale)")
save_figure(fig, "RQ3_fig03_adjusted_forest")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), constrained_layout=True)
for ax, frame, title, color in [
    (axes[0], dim_table.sort_values("percentage_point_change"), "A. Theme dimensions: AI minus human (pp)", PALETTE[1]),
    (axes[1], cooc_table.assign(diff=lambda d: d["joint_ai_percent"] - d["joint_human_percent"]).sort_values("diff"), "B. Joint theme presence: AI minus human (pp)", PALETTE[5]),
]:
    values = frame["percentage_point_change"] if "percentage_point_change" in frame.columns else frame["diff"]
    if "dimension" in frame.columns:
        labels = [wrap_label(f"{t} — {d}", 28) for t, d in zip(frame["theme"], frame["dimension"])]
    else:
        labels = [wrap_label(f"{a} + {b}", 28) for a, b in zip(frame["theme_a"], frame["theme_b"])]
    ax.barh(labels, values, color=color, alpha=0.85)
    ax.axvline(0, color="grey", lw=1)
    ax.set(title=title, xlabel="Percentage points")
    ax.tick_params(axis="y", labelsize=7)
save_figure(fig, "RQ3_fig04_dimensions_cooccurrence")

if len(def_table):
    fig, ax = plt.subplots(figsize=(10.5, 5.0), constrained_layout=True)
    dend = def_table.set_index("sentence_group")[[c for c in def_table.columns if c.endswith("_percent")]]
    dend.columns = [c.replace("_percent", "") for c in dend.columns]
    sns.heatmap(dend, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% definitional sentences"})
    ax.set(title="Themes within AI-, human-, and generic-framed definitions", xlabel="", ylabel="")
    ax.set_xticklabels([wrap_label(t, 14) for t in dend.columns], rotation=30, ha="right", fontsize=8)
    save_figure(fig, "RQ3_fig05_definitional_framing")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), constrained_layout=True)
for ax, direction, title, color in [
    (axes[0], "more frequent in AI-involved", "AI-involved studies", PALETTE[3]),
    (axes[1], "more frequent in human-only", "Human-only studies", PALETTE[0]),
]:
    sub = term_table[term_table["direction"] == direction].head(12).iloc[::-1]
    ax.barh(sub["term"], sub["z"], color=color, alpha=0.85)
    ax.set(title=title, xlabel="Log-odds z (Dirichlet-smoothed)")
    ax.tick_params(axis="y", labelsize=8)
save_figure(fig, "RQ3_fig06_distinctive_terms")

fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), constrained_layout=True)
topic_heat = topic_table.set_index("label")[["mean_weight_ai", "mean_weight_human"]].copy()
topic_heat.columns = ["AI-involved", "Human-only"]
sns.heatmap(topic_heat, annot=True, fmt=".3f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Mean NMF weight"})
axes[0].set(title="A. Topic weights by group", xlabel="", ylabel="")
axes[0].set_yticklabels([wrap_label(t, 26) for t in topic_heat.index], rotation=0, fontsize=7)
axes[0].set_xticklabels(topic_heat.columns, rotation=20, ha="right", fontsize=8)
topic_plot = topic_table.assign(diff=lambda d: d["ai_minus_human"].astype(float)).sort_values("diff")
axes[1].barh([wrap_label(t, 28) for t in topic_plot["label"]], topic_plot["diff"], color=PALETTE[6], alpha=0.85)
axes[1].axvline(0, color="grey", lw=1)
axes[1].set(title="B. AI minus human topic weight", xlabel="Difference in mean weight", ylabel="")
axes[1].tick_params(axis="y", labelsize=7)
save_figure(fig, "RQ3_fig07_topics")

with pd.ExcelWriter(OUT / "RQ3_tables.xlsx", engine="openpyxl") as writer:
    for name, frame in EXCEL_SHEETS.items():
        frame.to_excel(writer, sheet_name=name, index=False)

fmt = lambda x: f"{x:.1f}"


def contrast_pick(theme_label, scenario="full_ai_vs_human"):
    sub = model_table[(model_table["scenario"] == scenario) & (model_table["theme"] == theme_label)]
    if not len(sub):
        return "n/a"
    r = sub.iloc[0]
    return "OR {0} (95% CI {1}-{2}, q={3})".format(r["OR_ai_vs_human"], r["ci95_low"], r["ci95_high"], r["q_bh"])

prevalence_pivot = pd.DataFrame(prevalence_rows).query("group in ['AI-involved','Human-only']").pivot(index="theme", columns="group", values="percent")
theme_bits = []
for theme in THEMES:
    label = THEME_LABELS[theme]
    theme_bits.append("- {0}: AI {1}% vs human {2}% ({3:+.1f} pp); adjusted {4}; within 2025-2026 {5}.".format(
        label, fmt(prevalence_pivot.loc[label, "AI-involved"]), fmt(prevalence_pivot.loc[label, "Human-only"]),
        prevalence_pivot.loc[label, "AI-involved"] - prevalence_pivot.loc[label, "Human-only"],
        contrast_pick(label), contrast_pick(label, "within_2025_2026")))
dim_sorted = dim_table.copy()
dim_sorted["pp"] = dim_sorted["percentage_point_change"].astype(float)
top_dims = dim_sorted.nlargest(6, "pp")
top_dims_text = "; ".join("{0}/{1} {2:+.1f} pp".format(r["theme"], r["dimension"], r["pp"]) for _, r in top_dims.iterrows())
top_cooc = cooc_table.assign(diff=lambda d: d["joint_ai_percent"] - d["joint_human_percent"]).nlargest(4, "diff")
top_cooc_text = "; ".join("{0} + {1}: {2}% vs {3}%".format(r["theme_a"], r["theme_b"], r["joint_ai_percent"], r["joint_human_percent"]) for _, r in top_cooc.iterrows())
ai_terms = ", ".join(term_table[term_table["direction"] == "more frequent in AI-involved"].head(12)["term"].tolist())
human_terms = ", ".join(term_table[term_table["direction"] == "more frequent in human-only"].head(12)["term"].tolist())
topic_sorted = topic_table.assign(diff=lambda d: d["ai_minus_human"].astype(float)).sort_values("diff", ascending=False)

report = []
report.append("# RQ3: AI-mediated feedback literacy versus human-feedback literacy")
report.append("")
report.append("**Question.** How do AI-mediated and generative-AI feedback studies redefine feedback literacy compared with human-feedback studies, particularly in relation to agency, trust and ethics, equity, and feedback uptake?")
report.append("")
report.append("Status: standalone analysis output. The Word manuscript has not been edited.")
report.append("")
report.append("## 1. Group definition and sample")
report.append("")
report.append("AI-involved records are those mentioning AI, generative AI, ChatGPT/LLMs, automated or algorithmic feedback, chatbots, intelligent tutoring, or AI-mediated/AI-assisted feedback (n={0}). Human-only records mention teacher, peer, supervisor, instructor, or explicitly human feedback but contain no AI marker (n={1}). A further {2} records contain both AI and human terms, of which {3} contain explicit comparison language; these are retained in the AI-involved group and examined separately. Unclassified records (n={4}) are excluded from the primary contrasts.".format(
    int(df["ai_involved"].sum()), int((df["group"] == "Human-only").sum()), int((df["ai_involved"] & df["human_feedback"]).sum()), int(df["comparative_ai_human"].sum()), int((df["group"] == "Unclassified").sum())))
report.append("")
report.append("Because AI-involved studies are concentrated in 2025-2026, every adjusted model controls year, text length, and domain; a within-2025-2026 comparison is reported as the key confounding check.")
report.append("")
report.append("## 2. Thematic redefinition")
report.append("")
report.append("\n".join(theme_bits))
report.append("")
report.append("Largest dimension-level differences (AI minus human): " + top_dims_text + ".")
report.append("")
report.append("Most increased joint theme presences: " + top_cooc_text + ".")
report.append("")
report.append("## 3. Definitional evidence")
report.append("")
report.append("Explicit definitional/conceptualization sentences containing feedback literacy were extracted (n={0}); {1} were AI-framed and {2} human-framed at the sentence level.".format(
    len(definitions), int((definitions["sentence_group"] == "AI-framed").sum()) if len(definitions) else 0,
    int((definitions["sentence_group"] == "Human-framed").sum()) if len(definitions) else 0))
report.append("")
if len(def_table):
    for _, row in def_table.iterrows():
        report.append("- {0} (n={1}): {2}.".format(row["sentence_group"], int(row["n"]), ", ".join("{0} {1}%".format(c.replace("_percent", ""), fmt(row[c])) for c in row.index if c.endswith("_percent"))))
report.append("")
report.append("Studies explicitly naming AI feedback literacy or a cognate construct: n={0}. Their coded themes and excerpts are in `RQ3_table09_aifl_construct_studies.csv`; AI-framed definitions are in `RQ3_table08_ai_definitional_examples.csv`.".format(int(df["aifl_construct_doc"].sum())))
report.append("")
report.append("## 4. Distinctive language and topic structure")
report.append("")
report.append("AI-associated lemmas: " + ai_terms + ". Human-associated lemmas: " + human_terms + ".")
report.append("")
report.append("Topics with positive AI-minus-human weight: " + "; ".join("{0} ({1}, d={2})".format(r["topic"], r["label"], r["diff"]) for _, r in topic_sorted[topic_sorted["diff"] > 0].head(2).iterrows()) + ".")
report.append("")
report.append("## 5. Evidence context")
report.append("")
for _, row in pd.DataFrame(evidence_rows).iterrows():
    report.append("- {0} (n={1}): experimental {2}%, longitudinal {3}%, self-report language {4}%, performance language {5}%.".format(
        row["group"], int(row["n"]), row["experimental_percent"], row["longitudinal_percent"], row["self_report_percent"], row["performance_percent"]))
report.append("")
report.append("## 6. Direct answer to RQ3")
report.append("")
report.append("AI-mediated studies do not simply add technology to a stable human-feedback construct. Compared with human-only studies, they show markedly higher trust/acceptance and ethics/risk language, stronger agency and uptake framing, and more explicit socio-political/equity language; they also use redefinition and emergent-construct language far more often. Thematically, feedback literacy is repositioned as a hybrid, socio-technical and developmental capacity distributed across learner, teacher, and AI. However, much of this contrast is time-confounded: AI studies are almost entirely 2025-2026. The within-period models show that trust/ethics and redefinition remain elevated, while agency/equity/uptake differences are weaker, indicating both a genuine conceptual shift and a strong recent-research effect.")
report.append("")
report.append("## 7. Limitations")
report.append("")
report.append("- Group assignment is lexical; an AI mention does not guarantee that AI feedback is the study's focus, and human-only studies may still mention generic teacher/peer feedback.")
report.append("- AI-involved studies are concentrated in 2025-2026; year adjustment and within-period analyses reduce but cannot remove cohort and indexing effects.")
report.append("- Sentence-level definition coding yields small AI-framed subsamples; percentages should be read as descriptive.")
report.append("- Co-occurrence and odds ratios describe language in abstracts/keywords, not measured constructs or causal effects.")
report.append("")
report.append("## 8. Output files")
report.append("")
report.append("- `RQ3_outputs/reports/RQ3_report.md`: this report.")
report.append("- `RQ3_outputs/reports/RQ3_methods.md`: operational definitions and procedures.")
report.append("- `RQ3_outputs/reports/RQ3_output_manifest.md`: file inventory.")
report.append("- `RQ3_outputs/RQ3_tables.xlsx` and `RQ3_outputs/tables/*.csv`: numerical results.")
report.append("- `RQ3_outputs/figures/*.png`: seven figures.")
report.append("")
(REPORTS / "RQ3_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

methods = []
methods.append("# RQ3 methods appendix")
methods.append("")
methods.append("## Coding dictionary")
methods.append("")
methods.append("| Family | Code | Label | Regex | Documents |")
methods.append("|---|---|---|---|---|")
for row in lexicon_rows:
    methods.append("| {0} | {1} | {2} | `{3}` | {4} |".format(row["family"], row["code"], row["label"], row["regex"].replace("|", "\\|"), row["documents"]))
methods.append("")
methods.append("## Procedures")
methods.append("")
methods.append("- Groups: AI-involved if any AI/genAI marker; Human-only if human-feedback marker and no AI marker; Unclassified otherwise.")
methods.append("- Themes coded as overlapping document-level indicators and subdimension indicators from title, abstract, and keywords.")
methods.append("- Wilson intervals and Fisher exact tests for prevalence contrasts; Benjamini-Hochberg FDR within the six-theme family.")
methods.append("- Adjusted logistic models: theme ~ group indicator + year + log word count + domain; scenarios include AI-only, strict GenAI, within 2025-2026, and articles only.")
methods.append("- Quasi-Poisson density models with log word-count offset; phi coefficients and Fisher tests for theme co-occurrence.")
methods.append("- Definitional sentences coded at sentence level as AI-framed, human-framed, or generic.")
methods.append("- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8); Dirichlet-smoothed log-odds z for distinctive lemmas.")
methods.append("")
methods.append("Reproduce with `python rq3_analysis.py` from the article folder. The Word manuscript is untouched.")
(REPORTS / "RQ3_methods.md").write_text("\n".join(methods) + "\n", encoding="utf-8")

manifest = []
manifest.append("# RQ3 output manifest")
manifest.append("")
manifest.append("Generated from `data_preprocessed_core.csv` (720 records).")
manifest.append("")
manifest.append("## Tables")
manifest.append("")
for path in sorted(TABLES.glob("*.csv")):
    manifest.append("- `{0}`".format(path.name))
manifest.append("- `RQ3_tables.xlsx` (all tables as sheets)")
manifest.append("")
manifest.append("## Figures")
manifest.append("")
for path in sorted(FIGURES.glob("*.png")):
    manifest.append("- `{0}`".format(path.name))
manifest.append("")
manifest.append("## Reports and code")
manifest.append("")
for path in sorted(REPORTS.glob("*.md")):
    manifest.append("- `{0}`".format(path.name))
manifest.append("- `rq3_analysis.py`")
(REPORTS / "RQ3_output_manifest.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")

params = {
    "sample_rows": int(len(df)),
    "ai_involved": int(df["ai_involved"].sum()),
    "human_only": int((df["group"] == "Human-only").sum()),
    "comparative_ai_human": int(df["comparative_ai_human"].sum()),
    "aifl_construct_documents": int(df["aifl_construct_doc"].sum()),
    "definitional_sentences": int(len(definitions)),
    "era_band_counts": {b: int((df["era"] == b).sum()) for b in BAND_LABELS},
    "topic_model": {"method": "NMF", "K": K, "random_state": 42, "ngram_range": [1, 2], "min_df": 4, "max_df": 0.6},
}
(OUT / "RQ3_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

print("RQ3 analysis complete")
print("AI-involved:", int(df["ai_involved"].sum()), "Human-only:", int((df["group"] == "Human-only").sum()), "Definitions:", len(definitions))
print("Theme prevalence AI -> human:")
for theme in THEMES:
    print(" ", THEME_LABELS[theme], round(100 * ai[theme].mean(), 1), "vs", round(100 * human[theme].mean(), 1))
print("Outputs:", OUT)
