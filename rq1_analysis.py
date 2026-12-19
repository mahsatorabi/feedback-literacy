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
OUT = BASE / "RQ1_outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
for folder in (OUT, TABLES, FIGURES, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

LEXICON = [
    ("individual_cognitive_affective", "cognitive", r"cognit\w*|knowledg\w*|aware\w*|understand\w*|interpret\w*|evaluat\w*|judg\w*|appraisal|perception|comprehen\w*|metacognit\w*", "cognition, knowledge, awareness, interpretation, evaluation, judgement, metacognition"),
    ("individual_cognitive_affective", "affective", r"affect\w*|emotion\w*|feeling\w*|motivat\w*|self[- ]?efficac\w*|confidence|anxi\w*|attitude\w*|belief\w*|frustrat\w*", "affect, emotion, motivation, self-efficacy, confidence, attitudes, beliefs"),
    ("individual_cognitive_affective", "capacity", r"capacit\w*|capabilit\w*|competenc\w*|\babilit\w*|disposition\w*", "individual capacity, capability, competence, ability, disposition"),
    ("relational_dialogic", "dialogic", r"dialog\w*|negotiat\w*|co[- ]construct\w*|recipro\w*|mutual\w*", "dialogue, negotiation, co-construction, reciprocity, mutuality"),
    ("relational_dialogic", "social_relational", r"relational|relationship\w*|interpersonal|social\w*|socio[- ]?emotional|sociocultural|communit\w*|collaborat\w*|interact\w*|trust", "relationships, social and sociocultural processes, interaction, collaboration, trust"),
    ("agentic", "agency_explicit", r"\bagenc\w*|\bagentic\b|autonom\w*|ownership|self[- ]?determin\w*", "agency, agentic, autonomy, ownership, self-determination"),
    ("agentic", "self_regulation", r"self[- ]?regulat\w*|self[- ]?monitor\w*|metacognit\w*|self[- ]?direct\w*", "self-regulation, self-monitoring, metacognition, self-direction"),
    ("agentic", "proactive", r"proactiv\w*|feedback[- ]seek\w*|help[- ]seek\w*|\binitiat\w*", "proactivity, feedback seeking, help seeking, initiative"),
    ("socio_political", "equity_inclusion", r"\bequit\w*|\binequit\w*|\binclus\w*|\bdivers\w*|\bmarginali\w*|\bdisadvantag\w*|\bjustice\b|\bprivileg\w*", "equity, inclusion, diversity, marginalisation, disadvantage, justice, privilege"),
    ("socio_political", "power_critical", r"power relation\w*|power dynamic\w*|power imbalance\w*|relations? of power|power hierarch\w*|ideolog\w*|critical pedagog\w*|critical perspect\w*|sociopolit\w*|socio[- ]political|hegemon\w*|oppress\w*", "power relations, critical pedagogy, ideology, sociopolitical critique"),
    ("digitally_mediated", "ai_specific", r"\bai\b|artificial intelligence|generative ai|\bgenai\b|chatgpt|\bgpt-?4\b|\bllms?\b|large language model\w*|machine learning|automated feedback|algorithm\w*|chatbot\w*|intelligent tutoring|adaptive feedback", "AI, generative AI, ChatGPT, LLMs, automated or algorithmic feedback"),
    ("digitally_mediated", "digital_infrastructure", r"digital\w*|technolog\w*|online|\be[- ]?feedback\b|computer[- ]mediated|virtual|platform\w*|learning management|\blms\b|e[- ]?learning|m[- ]?learning", "digital, technology-mediated, online, platform-based, e-feedback environments"),
]

FRAMES = [
    "individual_cognitive_affective",
    "relational_dialogic",
    "agentic",
    "socio_political",
    "digitally_mediated",
]
FRAME_SHORT = {
    "individual_cognitive_affective": "Individual cognitive-affective",
    "relational_dialogic": "Relational-dialogic",
    "agentic": "Agentic",
    "socio_political": "Socio-political",
    "digitally_mediated": "Digitally mediated",
}
DIM_SHORT = {
    "cognitive": "Cognitive",
    "affective": "Affective",
    "capacity": "Individual capacity",
    "dialogic": "Dialogic",
    "social_relational": "Social-relational",
    "agency_explicit": "Explicit agency",
    "self_regulation": "Self-regulation",
    "proactive": "Proactivity",
    "equity_inclusion": "Equity/inclusion",
    "power_critical": "Power/critical",
    "ai_specific": "AI-specific",
    "digital_infrastructure": "Digital infrastructure",
}
FRAME_TO_DIMS = {f: [d for fr, d, _, _ in LEXICON if fr == f] for f in FRAMES}
BAND_BINS = [0, 2021, 2023, 2024, 2026]
BAND_LABELS = ["<=2021", "2022-2023", "2024", "2025-2026"]
ERA3_BINS = [0, 2021, 2024, 2026]
ERA3_LABELS = ["2017-2021", "2022-2024", "2025-2026"]
DEF_CUE = re.compile(r"\b(?:defin\w*|conceptuali[sz]\w*|understood|described|termed|refer\w* to|encompass\w*|constitut\w*|characteri[sz]\w*)\b")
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


def logit_fit(data, outcome, adjusted=False):
    formula = outcome + " ~ year_c"
    if adjusted:
        formula += " + log_words + C(domain)"
    return smf.logit(formula, data=data).fit(disp=0, method="bfgs", maxiter=800)


def or_row(model, term="year_c"):
    ci = model.conf_int().loc[term]
    return float(np.exp(model.params[term])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(model.pvalues[term])


def code_text(texts):
    coded = pd.DataFrame(index=texts.index)
    for frame, dim, pattern, _ in LEXICON:
        col = frame + "__" + dim
        counts = texts.str.count(pattern)
        coded[col + "_count"] = counts
        coded[col] = (counts > 0).astype(int)
    for frame in FRAMES:
        dims = FRAME_TO_DIMS[frame]
        coded[frame] = (coded[[d + "__" + x for d in [frame] for x in dims]].sum(axis=1) > 0).astype(int)
        coded[frame + "_n_dim"] = coded[[frame + "__" + x for x in dims]].sum(axis=1)
        coded[frame + "_count"] = coded[[frame + "__" + x + "_count" for x in dims]].sum(axis=1)
    coded["frame_breadth"] = coded[FRAMES].sum(axis=1)
    coded["plural_3plus"] = (coded["frame_breadth"] >= 3).astype(int)
    return coded


df = pd.read_csv(CORE_CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
df["year"] = pd.to_numeric(df["year_n"], errors="coerce").astype(int)
df["abstract_words"] = pd.to_numeric(df["abstract_word_count"], errors="coerce").fillna(0)
title_words = df["Title_clean"].fillna("").str.split().str.len()
df["word_count"] = df["abstract_words"] + title_words + 20
df["log_words"] = np.log(df["word_count"])
df["year_c"] = df["year"] - int(df["year"].min())
df["domain"] = df["domain_primary"].where(
    df["domain_primary"].isin(["education_general", "language_applied_linguistics", "health_professional"]),
    "other_combined",
)
df["era"] = pd.cut(df["year"], bins=BAND_BINS, labels=BAND_LABELS, right=True)
df["era3"] = pd.cut(df["year"], bins=ERA3_BINS, labels=ERA3_LABELS, right=True)
df["text"] = (
    df["Title_clean"].fillna("") + ". " + df["Abstract_clean"].fillna("") + ". " +
    df["Author_Keywords_clean"].fillna("") + ". " + df["Index_Keywords_clean"].fillna("")
).str.lower()
df["text_title_abstract"] = (df["Title_clean"].fillna("") + ". " + df["Abstract_clean"].fillna("")).str.lower()
coded = code_text(df["text"])
df = pd.concat([df, coded], axis=1)
for frame in FRAMES:
    df[frame + "_density"] = df[frame + "_count"] / df["word_count"] * 1000

lexicon_rows = []
for frame, dim, pattern, description in LEXICON:
    col = frame + "__" + dim
    lexicon_rows.append({
        "frame": FRAME_SHORT[frame],
        "dimension": DIM_SHORT[dim],
        "regex": pattern,
        "description": description,
        "documents_matched": int(df[col].sum()),
        "total_matches": int(df[col + "_count"].sum()),
    })
save_table(pd.DataFrame(lexicon_rows), "RQ1_table00_coding_dictionary")

overview = df.groupby("year").agg(
    documents=("EID", "size"),
    mean_word_count=("word_count", "mean"),
    mean_frame_breadth=("frame_breadth", "mean"),
).reset_index()
for frame in FRAMES:
    overview[FRAME_SHORT[frame]] = df.groupby("year")[frame].sum().values
overview["cumulative_share"] = overview["documents"].cumsum() / len(df)
overview["mean_word_count"] = overview["mean_word_count"].round(1)
overview["mean_frame_breadth"] = overview["mean_frame_breadth"].round(2)
overview["cumulative_share"] = overview["cumulative_share"].round(3)
save_table(overview, "RQ1_table01_corpus_by_year")

prevalence_rows = []
for band in BAND_LABELS:
    sub = df[df["era"] == band]
    for frame in FRAMES:
        k = int(sub[frame].sum())
        lo, hi = wilson(k, len(sub))
        prevalence_rows.append({
            "level": "frame", "construct": FRAME_SHORT[frame], "era": band, "n": len(sub),
            "matched": k, "percent": round(100 * k / len(sub), 1),
            "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1),
        })
    for frame, dim, _, _ in LEXICON:
        col = frame + "__" + dim
        k = int(sub[col].sum())
        lo, hi = wilson(k, len(sub))
        prevalence_rows.append({
            "level": "dimension", "construct": DIM_SHORT[dim], "era": band, "n": len(sub),
            "matched": k, "percent": round(100 * k / len(sub), 1),
            "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1),
        })
save_table(pd.DataFrame(prevalence_rows), "RQ1_table02_prevalence_by_era")

yearly_rows = []
for year, sub in df.groupby("year"):
    for frame in FRAMES:
        yearly_rows.append({
            "year": year, "n": len(sub), "construct": FRAME_SHORT[frame],
            "matched": int(sub[frame].sum()), "percent": round(100 * sub[frame].mean(), 1),
            "density_per_1000_words": round(sub[frame + "_density"].mean(), 1),
        })
save_table(pd.DataFrame(yearly_rows), "RQ1_table03_prevalence_by_year")

trend_rows = []
for level, outcomes, labels in [
    ("frame", FRAMES, FRAME_SHORT),
    ("dimension", [f[0] + "__" + f[1] for f in LEXICON], DIM_SHORT),
]:
    for adjusted in (False, True) if level == "frame" else (True,):
        rows = []
        for outcome in outcomes:
            model = logit_fit(df, outcome, adjusted=adjusted)
            ory, lo, hi, p = or_row(model)
            rows.append({
                "level": level, "construct": labels[outcome.split("__")[-1] if "__" in outcome else outcome],
                "model": "adjusted" if adjusted else "unadjusted", "n": len(df),
                "OR_per_year": round(ory, 3), "OR_per_5_years": round(ory ** 5, 2),
                "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": p,
            })
        temp = pd.DataFrame(rows)
        temp["q_bh"] = bh(temp["p"].values)
        temp["p"] = temp["p"].map(lambda x: f"{x:.3g}")
        temp["q_bh"] = temp["q_bh"].map(lambda x: f"{x:.3g}")
        trend_rows.append(temp)
trend_table = pd.concat(trend_rows, ignore_index=True)
save_table(trend_table, "RQ1_table04_logistic_trends")

density_rows = []
for frame in FRAMES:
    rho, p_rho = stats.spearmanr(df["year"], df[frame + "_density"])
    model = smf.glm(
        frame + "_count ~ year_c + C(domain)", data=df,
        family=sm.families.Poisson(), offset=df["log_words"],
    ).fit(scale="X2")
    rr, lo, hi, p = or_row(model)
    density_rows.append({
        "construct": FRAME_SHORT[frame],
        "mean_density_early": round(df.loc[df["era"] == BAND_LABELS[0], frame + "_density"].mean(), 1),
        "mean_density_recent": round(df.loc[df["era"] == BAND_LABELS[-1], frame + "_density"].mean(), 1),
        "spearman_rho_year": round(rho, 3), "spearman_p": f"{p_rho:.3g}",
        "rate_ratio_per_year": round(rr, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": p,
    })
density_table = pd.DataFrame(density_rows)
density_table["q_bh"] = bh(density_table["p"].astype(float).values)
density_table["p"] = density_table["p"].map(lambda x: f"{x:.3g}")
density_table["q_bh"] = density_table["q_bh"].map(lambda x: f"{x:.3g}")
save_table(density_table, "RQ1_table05_density_trends")

early = df[df["era"] == BAND_LABELS[0]]
recent = df[df["era"] == BAND_LABELS[-1]]
contrast_rows = []
for level, outcomes, labels in [
    ("frame", FRAMES, FRAME_SHORT),
    ("dimension", [f[0] + "__" + f[1] for f in LEXICON], DIM_SHORT),
]:
    for outcome in outcomes:
        col = outcome if "__" not in outcome else outcome
        name = labels[outcome.split("__")[-1] if "__" in outcome else outcome]
        a = int(recent[col].sum()); b = len(recent) - a
        c = int(early[col].sum()); d = len(early) - c
        odds, p = stats.fisher_exact([[a, b], [c, d]])
        contrast_rows.append({
            "level": level, "construct": name, "early_percent": round(100 * c / len(early), 1),
            "recent_percent": round(100 * a / len(recent), 1),
            "percentage_point_change": round(100 * (a / len(recent) - c / len(early)), 1),
            "odds_ratio_recent_vs_early": round(odds, 2) if np.isfinite(odds) else "infinite (no early cases)",
            "fisher_p": p,
        })
contrast_table = pd.DataFrame(contrast_rows)
level_q = []
for level in ["frame", "dimension"]:
    mask = contrast_table["level"] == level
    level_q.append((mask, bh(contrast_table.loc[mask, "fisher_p"].values)))
for mask, q in level_q:
    contrast_table.loc[mask, "fisher_q_bh"] = q
contrast_table["fisher_p"] = contrast_table["fisher_p"].map(lambda x: f"{x:.3g}")
contrast_table["fisher_q_bh"] = contrast_table["fisher_q_bh"].map(lambda x: f"{x:.3g}")
save_table(contrast_table, "RQ1_table06_early_vs_recent")

cooc_rows = []
for left, right in combinations(FRAMES, 2):
    def phi(sub):
        x = sub[left].astype(float); y = sub[right].astype(float)
        px, py = x.mean(), y.mean()
        den = math.sqrt(px * (1 - px) * py * (1 - py))
        return float((x * y).mean() - px * py) / den if den > 0 else 0.0
    row = {
        "frame_a": FRAME_SHORT[left], "frame_b": FRAME_SHORT[right],
        "phi_all": round(phi(df), 3), "phi_early": round(phi(early), 3), "phi_recent": round(phi(recent), 3),
    }
    row["early_joint_percent"] = round(100 * (early[left] & early[right]).mean(), 1)
    row["recent_joint_percent"] = round(100 * (recent[left] & recent[right]).mean(), 1)
    row["joint_percentage_point_change"] = round(row["recent_joint_percent"] - row["early_joint_percent"], 1)
    joint = np.array([[int(((recent[left] == 1) & (recent[right] == 1)).sum()), int((~((recent[left] == 1) & (recent[right] == 1))).sum())],
                      [int(((early[left] == 1) & (early[right] == 1)).sum()), int((~((early[left] == 1) & (early[right] == 1))).sum())]])
    row["fisher_p_change"] = stats.fisher_exact(joint)[1]
    cooc_rows.append(row)
cooc_table = pd.DataFrame(cooc_rows)
cooc_table["fisher_q_bh"] = bh(cooc_table["fisher_p_change"].values)
cooc_table["fisher_p_change"] = cooc_table["fisher_p_change"].map(lambda x: f"{x:.3g}")
cooc_table["fisher_q_bh"] = cooc_table["fisher_q_bh"].map(lambda x: f"{x:.3g}")
save_table(cooc_table, "RQ1_table07_cooccurrence_change")

cv = CountVectorizer(ngram_range=(1, 2), min_df=5, token_pattern=r"(?u)\b[a-z_][a-z_]{2,}\b")
X_counts = cv.fit_transform(df["phrase_text"].fillna(""))
terms = np.array(cv.get_feature_names_out())
early_mask = (df["era"] == BAND_LABELS[0]).values
recent_mask = (df["era"] == BAND_LABELS[-1]).values
e = np.asarray(X_counts[early_mask].sum(axis=0)).ravel().astype(float)
r = np.asarray(X_counts[recent_mask].sum(axis=0)).ravel().astype(float)
total = e + r
alpha = total / total.sum() * 10.0
den_e = np.clip(e.sum() + alpha.sum() - e - alpha, 1e-9, None)
den_r = np.clip(r.sum() + alpha.sum() - r - alpha, 1e-9, None)
num_e = np.clip(e + alpha, 1e-9, None)
num_r = np.clip(r + alpha, 1e-9, None)
log_odds = np.log(num_e / den_e) - np.log(num_r / den_r)
variance = 1.0 / num_e + 1.0 / num_r
zscores = log_odds / np.sqrt(variance)
term_table = pd.DataFrame({
    "term": terms, "early_count": e.astype(int), "recent_count": r.astype(int),
    "log_odds_early_vs_recent": np.round(log_odds, 3), "z": np.round(zscores, 2),
})
term_table["direction"] = np.where(term_table["z"] > 0, "more frequent early", "more frequent recent")
term_table["abs_z"] = term_table["z"].abs()
term_table = term_table.sort_values("abs_z", ascending=False).drop(columns="abs_z").reset_index(drop=True)
balanced_terms = pd.concat([
    term_table[term_table["z"] > 0].head(40),
    term_table[term_table["z"] < 0].head(40),
]).reset_index(drop=True)
save_table(balanced_terms, "RQ1_table08_distinctive_terms")

vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_df=0.6, sublinear_tf=True, token_pattern=r"(?u)\b[a-z_][a-z_]{2,}\b")
X_tfidf = vectorizer.fit_transform(df["phrase_text"].fillna(""))
vocab = np.array(vectorizer.get_feature_names_out())
K = 8
nmf = NMF(n_components=K, init="nndsvda", random_state=42, max_iter=700, tol=1e-4).fit(X_tfidf)
weights = nmf.transform(X_tfidf)
topic_rows = []
topic_terms = {}
for k in range(K):
    top_idx = np.argsort(nmf.components_[k])[-10:][::-1]
    labels = [vocab[i] for i in top_idx]
    topic_terms[k] = labels
    label = TOPIC_LABELS.get(k, " | ".join(labels[:6]))
    rho, p = stats.spearmanr(df["year"], weights[:, k])
    row = {"topic": "T" + str(k + 1), "label": label, "top_terms": ", ".join(labels),
           "spearman_rho_year": round(rho, 3), "spearman_p": f"{p:.3g}"}
    for band in BAND_LABELS:
        row["mean_weight_" + band] = round(float(weights[(df["era"] == band).values, k].mean()), 3)
    topic_rows.append(row)
topic_table = pd.DataFrame(topic_rows)
save_table(topic_table, "RQ1_table09_topics")
save_table(pd.DataFrame([{"topic": "T" + str(k + 1), "term": t, "rank": i + 1} for k, terms_k in topic_terms.items() for i, t in enumerate(terms_k)]), "RQ1_table10_topic_terms")

definition_rows = []
for _, row in df.iterrows():
    for sentence in re.split(r"(?<=[.!?])\s+|;\s+", row["text"]):
        if "feedback literac" in sentence and DEF_CUE.search(sentence):
            item = {"year": int(row["year"]), "era": row["era"], "sentence": re.sub(r"\s+", " ", sentence).strip()}
            for frame in FRAMES:
                item[frame] = int(bool(re.search("|".join("(?:" + pat + ")" for fr, dim, pat, desc in LEXICON if fr == frame), sentence)))
            definition_rows.append(item)
definitions = pd.DataFrame(definition_rows)
if definitions.empty:
    definitions = pd.DataFrame(columns=["year", "era", "sentence"] + FRAMES)
def_summary = []
for band in BAND_LABELS:
    sub = definitions[definitions["era"] == band]
    row = {"era": band, "n_definitional_sentences": len(sub)}
    for frame in FRAMES:
        row[FRAME_SHORT[frame] + "_percent"] = round(100 * sub[frame].mean(), 1) if len(sub) else np.nan
    row["mean_frames_per_sentence"] = round(sub[FRAMES].sum(axis=1).mean(), 2) if len(sub) else np.nan
    def_summary.append(row)
save_table(pd.DataFrame(def_summary), "RQ1_table11_definitional_framing")
examples = definitions.copy()
if len(examples):
    examples["frames_coded"] = examples[FRAMES].apply(lambda r: ", ".join(FRAME_SHORT[f] for f in FRAMES if r[f] == 1), axis=1)
    examples = examples[["year", "era", "frames_coded", "sentence"]].sort_values(["era", "year"])
    examples["sentence"] = examples["sentence"].str.slice(0, 420)
save_table(examples, "RQ1_table12_definitional_examples")

sensitivity_rows = []
scenarios = {
    "articles_only": df[df["Document Type"] == "Article"],
    "exclude_2026": df[df["year"] <= 2025],
    "exclude_health": df[df["domain"] != "health_professional"],
    "title_abstract_only": df,
    "2017_2024_only": df[df["year"] <= 2024],
}
for name, sub in scenarios.items():
    texts = sub["text_title_abstract"] if name == "title_abstract_only" else sub["text"]
    sub = sub.copy()
    sub["year_c"] = sub["year"] - int(df["year"].min())
    sub["log_words"] = np.log(sub["word_count"])
    sub["domain"] = sub["domain"].astype(str)
    sub_coded = code_text(texts)
    for column in sub_coded.columns:
        sub[column] = sub_coded[column].values
    for frame in FRAMES:
        outcome = frame
        model = logit_fit(sub, outcome, adjusted=True)
        ory, lo, hi, p = or_row(model)
        sensitivity_rows.append({
            "scenario": name, "n": len(sub), "construct": FRAME_SHORT[frame],
            "OR_per_year": round(ory, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": f"{p:.3g}",
        })
save_table(pd.DataFrame(sensitivity_rows), "RQ1_table13_sensitivity")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.6, 1]}, constrained_layout=True)
colors = sns.color_palette("colorblind", len(FRAMES))
for i, frame in enumerate(FRAMES):
    yearly = 100 * df.groupby("year")[frame].mean()
    axes[0].plot(yearly.index, yearly.values, marker="o", lw=2.2, color=colors[i], label=FRAME_SHORT[frame])
    model = logit_fit(df, frame, adjusted=False)
    pred_years = np.arange(int(df["year"].min()), int(df["year"].max()) + 1)
    pred = model.predict(pd.DataFrame({"year_c": pred_years - int(df["year"].min())}, index=pred_years))
    axes[0].plot(pred_years, 100 * pred.values, ls="--", lw=1.4, color=colors[i], alpha=0.75)
axes[0].set(xlabel="Publication year", ylabel="Documents with frame (%)", title="A. Conceptual frames by publication year")
axes[0].legend(fontsize=8, loc="upper left", frameon=True)
era_prev = prevalence_table = pd.DataFrame(prevalence_rows)
era_prev = era_prev[era_prev["level"] == "frame"].pivot(index="construct", columns="era", values="percent").reindex([FRAME_SHORT[f] for f in FRAMES])[BAND_LABELS]
sns.heatmap(era_prev, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "% of documents"})
axes[1].set(title="B. Prevalence by era", xlabel="", ylabel="")
axes[1].set_yticklabels([wrap_label(t, 18) for t in era_prev.index], rotation=0, fontsize=8)
axes[1].tick_params(axis="x", rotation=25)
save_figure(fig, "RQ1_fig01_frame_trends")

breadth_by_year = df.groupby("year")["frame_breadth"].mean()
breadth_by_era = df.groupby("era", observed=True)["frame_breadth"].mean().reindex(BAND_LABELS)
plural_by_era = df.groupby("era", observed=True)["plural_3plus"].mean().reindex(BAND_LABELS) * 100
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
axes[0].plot(breadth_by_year.index, breadth_by_year.values, marker="o", color=colors[2], lw=2.2)
axes[0].set(xlabel="Publication year", ylabel="Mean number of frames (0-5)", title="A. Conceptual breadth over time")
axes[1].bar(range(len(BAND_LABELS)), breadth_by_era.values, color=colors[0], alpha=0.85, label="Mean frames")
axes[1].set_xticks(range(len(BAND_LABELS)), BAND_LABELS)
axes[1].set_ylabel("Mean number of frames")
axes[1].set_title("B. Breadth by era")
for i, value in enumerate(breadth_by_era.values):
    axes[1].text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=9)
ax2 = axes[1].twinx()
ax2.plot(range(len(BAND_LABELS)), plural_by_era.values, color=colors[3], marker="s", lw=1.8, label=">=3 frames (%)")
ax2.set_ylabel("Documents with >=3 frames (%)", color=colors[3])
ax2.tick_params(axis="y", labelcolor=colors[3])
lines1, labels1 = axes[1].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")
save_figure(fig, "RQ1_fig02_conceptual_breadth")

short = [FRAME_SHORT[f] for f in FRAMES]
def phi_matrix(sub):
    mat = np.eye(len(FRAMES))
    for i, j in combinations(range(len(FRAMES)), 2):
        x = sub[FRAMES[i]].astype(float).values; y = sub[FRAMES[j]].astype(float).values
        px, py = x.mean(), y.mean()
        den = math.sqrt(px * (1 - px) * py * (1 - py))
        value = (x * y).mean() - px * py
        mat[i, j] = mat[j, i] = value / den if den > 0 else 0.0
    return mat
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
for ax, sub, title in zip(axes, [early, recent], ["<=2021 (n=" + str(len(early)) + ")", "2025-2026 (n=" + str(len(recent)) + ")"]):
    sns.heatmap(pd.DataFrame(phi_matrix(sub), index=short, columns=short), annot=True, fmt=".2f", center=0,
                cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.75})
    ax.set(title="Phi co-occurrence: " + title, xlabel="", ylabel="")
    ax.set_xticklabels([wrap_label(t, 14) for t in short], rotation=35, ha="right", fontsize=7)
    ax.set_yticklabels([wrap_label(t, 14) for t in short], rotation=0, fontsize=7)
save_figure(fig, "RQ1_fig03_cooccurrence")

top_early = term_table[term_table["direction"] == "more frequent early"].head(12)
top_recent = term_table[term_table["direction"] == "more frequent recent"].head(12)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), constrained_layout=True)
for ax, temp, title, color in [
    (axes[0], top_early.iloc[::-1], "More frequent in <=2021", colors[0]),
    (axes[1], top_recent.iloc[::-1], "More frequent in 2025-2026", colors[3]),
]:
    ax.barh(temp["term"], temp["z"], color=color, alpha=0.85)
    ax.set(title=title, xlabel="Log-odds z (Dirichlet-smoothed)")
    ax.tick_params(axis="y", labelsize=8)
save_figure(fig, "RQ1_fig04_distinctive_terms")

topic_matrix = topic_table.set_index("label")[[c for c in topic_table.columns if c.startswith("mean_weight_")]]
topic_matrix.columns = BAND_LABELS
fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.25, 1]}, constrained_layout=True)
sns.heatmap(topic_matrix, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Mean NMF weight"})
axes[0].set(title="A. Topic prevalence by era", xlabel="", ylabel="")
axes[0].set_yticklabels([wrap_label(t, 26) for t in topic_matrix.index], rotation=0, fontsize=7)
axes[0].tick_params(axis="x", rotation=20)
top_changing = topic_table.assign(absrho=lambda d: d["spearman_rho_year"].astype(float).abs()).nlargest(4, "absrho")
for _, row in top_changing.iterrows():
    k = int(row["topic"][1:]) - 1
    means = [weights[(df["era"] == band).values, k].mean() for band in BAND_LABELS]
    axes[1].plot(range(4), means, marker="o", lw=2, label=row["topic"] + ": " + wrap_label(row["label"], 28))
axes[1].set_xticks(range(4), BAND_LABELS)
axes[1].set(title="B. Strongest temporal topic shifts", xlabel="", ylabel="Mean NMF weight")
axes[1].legend(fontsize=7, loc="best", frameon=True)
save_figure(fig, "RQ1_fig05_topics")

if len(definitions):
    defmat = pd.DataFrame(def_summary).set_index("era")[[c for c in pd.DataFrame(def_summary).columns if c.endswith("_percent")]]
    defmat.columns = [c.replace("_percent", "") for c in defmat.columns]
    defmat = defmat.reindex(BAND_LABELS)
    fig, ax = plt.subplots(figsize=(10.5, 5.0), constrained_layout=True)
    sns.heatmap(defmat, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% of definitional sentences"})
    ax.set(title="Frames within definitional statements about feedback literacy", xlabel="", ylabel="")
    ax.set_xticklabels([wrap_label(t, 14) for t in defmat.columns], rotation=30, ha="right", fontsize=8)
    save_figure(fig, "RQ1_fig06_definitional_framing")

forest = trend_table[(trend_table["model"] == "adjusted") & (trend_table["level"].isin(["frame", "dimension"]))].copy()
forest["ory"] = forest["OR_per_year"].astype(float)
forest["lo"] = forest["ci95_low"].astype(float)
forest["hi"] = forest["ci95_high"].astype(float)
forest = forest.sort_values("ory")
fig, ax = plt.subplots(figsize=(9.5, 8.0), constrained_layout=True)
ypos = np.arange(len(forest))
ax.errorbar(forest["ory"], ypos, xerr=[forest["ory"] - forest["lo"], forest["hi"] - forest["ory"]], fmt="o", color=colors[1], ecolor=colors[1], elinewidth=1.4, capsize=3)
ax.axvline(1, color="grey", ls="--", lw=1)
ax.set_yticks(ypos, [wrap_label(t, 32) for t in forest["construct"]], fontsize=8)
ax.set_xscale("log")
ax.set(xlabel="Adjusted odds ratio per year (log scale)", title="Temporal change in conceptual coding, 2017-2026")
save_figure(fig, "RQ1_fig07_forest_plot")

with pd.ExcelWriter(OUT / "RQ1_tables.xlsx", engine="openpyxl") as writer:
    for name, frame in EXCEL_SHEETS.items():
        frame.to_excel(writer, sheet_name=name, index=False)

frame_trend = trend_table[(trend_table["level"] == "frame") & (trend_table["model"] == "adjusted")].set_index("construct")
frame_contrast = contrast_table[contrast_table["level"] == "frame"].set_index("construct")
fmt = lambda x: f"{x:.1f}"
summary_bits = []
for frame in FRAMES:
    label = FRAME_SHORT[frame]
    row = frame_trend.loc[label]
    contrast = frame_contrast.loc[label]
    summary_bits.append(
        "- {0}: {1}% in <=2021 vs {2}% in 2025-2026 ({3:+.1f} pp); adjusted OR/year = {4} "
        "(95% CI {5}-{6}, q={7}).".format(
            label, fmt(contrast["early_percent"]), fmt(contrast["recent_percent"]),
            contrast["percentage_point_change"], row["OR_per_year"], row["ci95_low"], row["ci95_high"], row["q_bh"]
        )
    )
dim_contrast = contrast_table[contrast_table["level"] == "dimension"].set_index("construct")
dim_bits = []
for dim in ["AI-specific", "Equity/inclusion", "Explicit agency", "Dialogic", "Cognitive", "Affective"]:
    row = dim_contrast.loc[dim]
    dim_bits.append("- {0}: {1}% -> {2}% ({3:+.1f} pp, q={4}).".format(
        dim, fmt(row["early_percent"]), fmt(row["recent_percent"]), row["percentage_point_change"], row["fisher_q_bh"]))
topic_sorted = topic_table.assign(rho=lambda d: d["spearman_rho_year"].astype(float)).sort_values("rho", ascending=False)
cooc_sorted = cooc_table.assign(change=lambda d: d["joint_percentage_point_change"].astype(float)).sort_values("change", ascending=False)
term_early = ", ".join(term_table[term_table["direction"] == "more frequent early"].head(10)["term"].tolist())
term_recent = ", ".join(term_table[term_table["direction"] == "more frequent recent"].head(10)["term"].tolist())
ai_term_rows = term_table[term_table["term"].str.contains(r"(?:^ai$|^ai_|chatgpt|genai|llm|automat|algorithm)", regex=True) & (term_table["recent_count"] >= 10)].sort_values("recent_count", ascending=False).head(8)
ai_term_text = ", ".join("{0} ({1} vs {2})".format(r["term"], int(r["recent_count"]), int(r["early_count"])) for _, r in ai_term_rows.iterrows())
sensitivity_table = pd.DataFrame(sensitivity_rows)
sens_bits = []
for scenario in ["articles_only", "exclude_2026", "exclude_health", "title_abstract_only", "2017_2024_only"]:
    selection = sensitivity_table[(sensitivity_table["scenario"] == scenario) & (sensitivity_table["construct"] == "Digitally mediated")]
    if len(selection):
        row = selection.iloc[0]
        sens_bits.append("- {0} (n={1}): digitally mediated OR/year {2} (95% CI {3}-{4}, p={5}).".format(
            scenario, row["n"], row["OR_per_year"], row["ci95_low"], row["ci95_high"], row["p"]))
def_notes = []
if len(definitions):
    for _, row in pd.DataFrame(def_summary).iterrows():
        def_notes.append("- {0}: n={1}; {2}".format(row["era"], int(row["n_definitional_sentences"]),
            ", ".join("{0} {1}%".format(c.replace("_percent", ""), fmt(row[c])) for c in row.index if c.endswith("_percent"))))
breadth_early = df.loc[df["era"] == BAND_LABELS[0], "frame_breadth"].mean()
breadth_recent = df.loc[df["era"] == BAND_LABELS[-1], "frame_breadth"].mean()
plural_early = 100 * df.loc[df["era"] == BAND_LABELS[0], "plural_3plus"].mean()
plural_recent = 100 * df.loc[df["era"] == BAND_LABELS[-1], "plural_3plus"].mean()
domain_counts = df["domain"].value_counts()

report = []
report.append("# RQ1: Conceptual evolution of feedback literacy")
report.append("")
report.append("**Question.** How has the conceptual boundary of feedback literacy shifted from an individual cognitive-affective capacity toward relational, agentic, socio-political, and digitally mediated constructions?")
report.append("")
report.append("Status: standalone analysis output. The Word manuscript has not been edited.")
report.append("")
report.append("## 1. Analytical sample")
report.append("")
report.append("The analysis used `data_preprocessed_core.csv`, the 720 analysis-ready records flagged `include_in_analysis=True` in the preprocessing pipeline. Records are English, core-scope (`feedback literacy` in title/abstract/keywords), non-noise, abstract >=80 words, publication year <=2026, and canonical after exact/near deduplication. Years span {0}-{1}. Era bands are {2}.".format(int(df["year"].min()), int(df["year"].max()), ", ".join(BAND_LABELS)))
report.append("")
report.append("Sample by era: " + "; ".join("{0} n={1}".format(b, int((df["era"] == b).sum())) for b in BAND_LABELS) + ". Domains: " + "; ".join("{0} n={1}".format(k, v) for k, v in domain_counts.items()) + ".")
report.append("")
report.append("The corpus is strongly weighted to recent years ({0}% of records are 2025-2026), so all inferences use within-corpus proportions and year-adjusted models rather than raw publication counts.".format(round(100 * (df["era"] == BAND_LABELS[-1]).mean(), 1)))
report.append("")
report.append("## 2. Operationalization")
report.append("")
report.append("Five theory-driven frames were coded from lowercased title + abstract + author keywords + index keywords using a transparent regular-expression dictionary stored in `RQ1_table00_coding_dictionary.csv`. Each frame has two or three subdimensions. A document is coded 1 if any subdimension pattern occurs; counts per 1,000 words are also computed. Patterns were checked against term frequencies before finalization (for example, `e-feedback` was bounded with `\\b` to avoid `give feedback`).")
report.append("")
report.append("- **Individual cognitive-affective:** cognitive, affective, and individual-capacity language (e.g., cognition, knowledge, judgement, emotion, motivation, self-efficacy, capacity, competence).")
report.append("- **Relational-dialogic:** dialogue, negotiation, relationships, social/sociocultural processes, collaboration, interaction, trust.")
report.append("- **Agentic:** explicit agency/autonomy, self-regulation, proactivity and feedback seeking.")
report.append("- **Socio-political:** equity/inclusion/diversity/justice and power/critical/ideology language; `power` alone was not accepted without relational or critical context.")
report.append("- **Digitally mediated:** AI-specific terms (AI, GenAI, ChatGPT, LLM, automated/algorithmic feedback) and digital-infrastructure terms (digital, technology, online, e-feedback, platform, LMS).")
report.append("")
report.append("Triangulation: (i) binomial logistic trends per year; (ii) quasi-Poisson trends in matches per 1,000 words with a log word-count offset; (iii) early-vs-recent Fisher contrasts; (iv) frame co-occurrence phi coefficients; (v) NMF topic model on preprocessed phrase text; (vi) Dirichlet-smoothed log-odds distinctive terms; (vii) coding of sentences that explicitly define or conceptualize feedback literacy. Benjamini-Hochberg q-values control false discovery rate within each family of tests.")
report.append("")
report.append("## 3. Results")
report.append("")
report.append("### 3.1 Frame prevalence and adjusted trends")
report.append("")
report.append("\n".join(summary_bits))
report.append("")
report.append("The individual cognitive-affective frame remains highly prevalent rather than disappearing. The clearest expansion is digitally mediated and AI-specific language, concentrated in 2025-2026; socio-political and explicit-agency language also rise from a low base. Relational language is already common in the early band and does not show a comparable increase in this corpus.")
report.append("")
report.append("### 3.2 Subdimension change (early vs recent)")
report.append("")
report.append("\n".join(dim_bits))
report.append("")
report.append("### 3.3 Breadth and co-occurrence")
report.append("")
report.append("Mean frames per document changed from {0} in <=2021 to {1} in 2025-2026; documents coding on at least three frames changed from {2}% to {3}%. This supports boundary *broadening* rather than a clean replacement of one construction by another.".format(round(breadth_early, 2), round(breadth_recent, 2), round(plural_early, 1), round(plural_recent, 1)))
report.append("")
report.append("Largest increases in joint presence (early -> recent): " + "; ".join("{0} + {1}: {2}% -> {3}%".format(r["frame_a"], r["frame_b"], r["early_joint_percent"], r["recent_joint_percent"]) for _, r in cooc_sorted.head(4).iterrows()) + ".")
report.append("")
report.append("### 3.4 Unsupervised topic evidence")
report.append("")
report.append("An eight-topic NMF model on lemmatized phrase text gives independent evidence of thematic movement. Topics with the strongest positive year association: " + "; ".join("{0} ({1}, rho={2}, top terms: {3})".format(r["topic"], r["label"][:60], r["spearman_rho_year"], r["top_terms"][:110]) for _, r in topic_sorted.head(3).iterrows()) + ".")
report.append("")
report.append("Topics with the strongest negative year association: " + "; ".join("{0} ({1}, rho={2})".format(r["topic"], r["label"][:60], r["spearman_rho_year"]) for _, r in topic_sorted.tail(2).iterrows()) + ".")
report.append("")
report.append("### 3.5 Definitional statements")
report.append("")
report.append("Sentences explicitly defining/conceptualizing feedback literacy were extracted (n={0}). Frame prevalence within those sentences by era:".format(len(definitions)))
report.append("")
report.append("\n".join(def_notes) if def_notes else "- Too few definitional sentences for stable era estimates.")
report.append("")
report.append("### 3.6 Distinctive vocabulary")
report.append("")
report.append("Early-associated lemmas: " + term_early + ". Recent-associated lemmas: " + term_recent + ".")
report.append("AI-related lemmas with >=10 recent occurrences (recent vs early counts): " + (ai_term_text if ai_term_text else "none") + ".")
report.append("")
report.append("### 3.7 Sensitivity")
report.append("")
report.append("Adjusted year trends were re-estimated for articles only, after excluding 2026, after excluding health/professional records, using title+abstract only, and within 2017-2024. Digitally mediated results by scenario:")
report.append("")
report.append("\n".join(sens_bits))
report.append("")
report.append("The positive digitally mediated trend remains in the full corpus, articles-only, health-excluded, and title+abstract-only analyses, but it disappears when 2026 is excluded or when estimation is confined to 2017-2024. The change is therefore best described as a sharp post-2024 expansion, not a gradual linear trend across the whole observation window. Full estimates are in `RQ1_table13_sensitivity.csv`.")
report.append("")
report.append("## 4. Direct answer to RQ1")
report.append("")
report.append("The conceptual boundary has broadened, not simply migrated. The older individual cognitive-affective vocabulary remains prevalent across the corpus. Relational-dialogic language was already common in the earliest band and remains so. Agency and socio-political equity/power language increase moderately. The largest and most robust recent change is the arrival of digitally mediated and AI-specific constructions, which are essentially absent before 2022 and prominent in 2025-2026; sensitivity analyses locate this as a post-2024 discontinuity rather than a steady long-run trend. Joint coding and topic-model results show that newer constructions tend to be layered onto, rather than substituted for, the individual and relational bases of feedback literacy.")
report.append("")
report.append("## 5. Limitations")
report.append("")
report.append("- Dictionary coding is transparent but cannot fully disambiguate metaphorical or generic uses; definitional-sentence coding and unsupervised topics are included as triangulation.")
report.append("- 2025-2026 accounts for most records and 2026 is not a complete calendar year at the search date; results describe the retrieved corpus, not publication productivity.")
report.append("- Abstracts and keywords only are available; full-text operationalizations cannot be assessed.")
report.append("- Early bands are small (<=2021 n=64), so early percentages have wide intervals and should be read as approximate.")
report.append("- Cross-sectional association with year is not a causal account of conceptual change.")
report.append("")
report.append("## 6. Output files")
report.append("")
report.append("- `RQ1_outputs/reports/RQ1_report.md`: this report.")
report.append("- `RQ1_outputs/reports/RQ1_methods.md`: operational definitions and statistical methods.")
report.append("- `RQ1_outputs/reports/RQ1_output_manifest.md`: file inventory.")
report.append("- `RQ1_outputs/RQ1_tables.xlsx` and `RQ1_outputs/tables/*.csv`: all numerical results.")
report.append("- `RQ1_outputs/figures/*.png`: seven publication-ready figures.")
report.append("")
(REPORTS / "RQ1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

methods = []
methods.append("# RQ1 methods appendix")
methods.append("")
methods.append("## Dictionary")
methods.append("")
methods.append("| Frame | Dimension | Regex | Description |")
methods.append("|---|---|---|---|")
for frame, dim, pattern, description in LEXICON:
    methods.append("| {0} | {1} | `{2}` | {3} |".format(FRAME_SHORT[frame], DIM_SHORT[dim], pattern.replace("|", "\\|"), description))
methods.append("")
methods.append("## Statistical procedures")
methods.append("")
methods.append("- Wilson 95% intervals for proportions.")
methods.append("- `logit(frame ~ year_c)` and `logit(frame ~ year_c + log_words + C(domain))`; year_c = year - 2017; domain collapsed to education, applied linguistics, health, other combined to avoid sparse separation.")
methods.append("- Quasi-Poisson GLM `count ~ year_c + C(domain)` with `offset=log(word_count)` and dispersion-scaled standard errors.")
methods.append("- Fisher exact early-vs-recent contrasts and phi coefficients for pairwise frame co-occurrence.")
methods.append("- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8); topic weights summarized by era and Spearman-correlated with year.")
methods.append("- Dirichlet-smoothed log-odds z-scores for distinctive lemmas (alpha0=10, min_df=5) comparing <=2021 with 2025-2026.")
methods.append("- Benjamini-Hochberg FDR within frame, dimension, density, contrast, and co-occurrence test families.")
methods.append("")
methods.append("Reproduce with `python rq1_analysis.py` from the article folder. Analysis uses the existing preprocessed core corpus; the Word manuscript is untouched.")
(REPORTS / "RQ1_methods.md").write_text("\n".join(methods) + "\n", encoding="utf-8")

manifest = []
manifest.append("# RQ1 output manifest")
manifest.append("")
manifest.append("Generated from `data_preprocessed_core.csv` (720 records).")
manifest.append("")
manifest.append("## Tables")
manifest.append("")
for path in sorted(TABLES.glob("*.csv")):
    manifest.append("- `{0}`".format(path.name))
manifest.append("- `RQ1_tables.xlsx` (all tables as sheets)")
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
manifest.append("- `rq1_analysis.py`")
(REPORTS / "RQ1_output_manifest.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")

params = {
    "sample_rows": int(len(df)),
    "year_min": int(df["year"].min()),
    "year_max": int(df["year"].max()),
    "era_band_counts": {b: int((df["era"] == b).sum()) for b in BAND_LABELS},
    "topic_model": {"method": "NMF", "K": K, "random_state": 42, "ngram_range": [1, 2], "min_df": 4, "max_df": 0.6},
    "definitional_sentences": int(len(definitions)),
    "frame_prevalence_early": {FRAME_SHORT[f]: round(100 * early[f].mean(), 1) for f in FRAMES},
    "frame_prevalence_recent": {FRAME_SHORT[f]: round(100 * recent[f].mean(), 1) for f in FRAMES},
}
(OUT / "RQ1_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

print("RQ1 analysis complete")
print("Rows:", len(df), "Definitional sentences:", len(definitions))
print("Frame prevalence early -> recent:")
for frame in FRAMES:
    print(" ", FRAME_SHORT[frame], round(100 * early[frame].mean(), 1), "->", round(100 * recent[frame].mean(), 1))
print("Outputs:", OUT)
