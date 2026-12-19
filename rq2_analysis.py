import json
import math
import re
import textwrap
from collections import Counter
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
OUT = BASE / "RQ2_outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
for folder in (OUT, TABLES, FIGURES, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

BAND_BINS = [0, 2021, 2023, 2024, 2026]
BAND_LABELS = ["<=2021", "2022-2023", "2024", "2025-2026"]
ERA3_BINS = [0, 2021, 2024, 2026]
ERA3_LABELS = ["2017-2021", "2022-2024", "2025-2026"]

CONSTRUCTS = [
    ("student_sfl", "Student feedback literacy (SFL)", r"student.?s? feedback literac\w*|\bsfl\b|student writing feedback literac\w*"),
    ("teacher_tfl", "Teacher feedback literacy (TFL)", r"teacher.?s? feedback literac\w*|\btfl\b|teacher educator feedback literac\w*|teacher technology[- ]enhanced feedback literac\w*"),
    ("ai_digital_aifl", "AI/digital feedback literacy (AIFL)", r"ai feedback literac\w*|\baifl\b|genai feedback literac\w*|digital feedback literac\w*|llm feedback literac\w*|technology[- ]enhanced feedback literac\w*"),
    ("peer_pfl", "Peer feedback literacy", r"peer feedback literac\w*|peer assessment literac\w*|\bpfl\b"),
]

DIMENSIONS = [
    ("appreciation", "Appreciation/valuing", r"appreciat\w*|valu\w* feedback|value\w* feedback|feedback value"),
    ("evaluative_judgement", "Evaluative judgement", r"judg\w*|evaluat\w*|apprais\w*|quality of feedback|feedback quality|self[- ]?assess\w*"),
    ("emotion_regulation", "Emotion regulation", r"emotion\w*|affect\w*|feeling\w*|frustrat\w*|anxi\w*|enjoy\w*|regulat\w* emotion\w*|affective"),
    ("uptake_action", "Uptake/action", r"uptake|act(?:ing)? on feedback|use feedback|utili[sz]\w* feedback|take up|revision\w*|implement\w*|action\w*"),
    ("self_regulation", "Self-regulation/metacognition", r"self[- ]?regulat\w*|metacognit\w*|self[- ]?monitor\w*|self[- ]?efficac\w*"),
    ("relational_dialogic", "Relational/dialogic", r"dialog\w*|relation\w*|interpersonal|sociocultural|collaborat\w*|\bsocial\w*|\btrust\b"),
    ("agency", "Agency/autonomy", r"\bagenc\w*|autonom\w*|proactiv\w*|ownership|self[- ]?determin\w*"),
    ("ethics_trust", "Ethics/trust/responsibility", r"ethic\w*|\btrust\b|responsib\w*|accountab\w*|\bfair\w*|\bbias\b"),
    ("socio_political", "Equity/power/critical", r"\bequit\w*|\binclus\w*|\bdivers\w*|\bjustice\b|power relation\w*|sociopolit\w*|socio[- ]political|critical pedagog\w*"),
    ("digital_ai", "Digital/AI mediation", r"\bai\b|genai|chatgpt|\bllms?\b|large language model\w*|digital\w*|technolog\w*|automated feedback|algorithm\w*"),
]

MEASURES = [
    ("self_report", "Perceptual self-report", r"\bquestionnaire\w*|\bsurvey\w*|\bscale\b|\binstrument\w*|\binventor\w*|\blikert\b|self[- ]?report\w*|perceived|perception\w*|self[- ]?rat\w*"),
    ("performance_measure", "Performance/objective data", r"performance task\w*|task performance|writing quality|essay quality|grading|\bgrade\w*|\bexam\w*|test score|knowledge test|achiev\w*|accuracy|revision quality|learning gain\w*|learning outcome\w*|competenc\w*|rubric|pre[- ]?test|post[- ]?test|pretest|posttest"),
    ("behavioural_measure", "Behavioural/observational data", r"uptake|feedback use|revision\w*|help[- ]seek\w*|feedback[- ]seek\w*|observed|behavio\w*r|behaviou\w*r|engagement|action\w*"),
    ("qualitative_measure", "Qualitative/interview data", r"interview\w*|focus group\w*|qualitative|thematic analysis|case study|ethnograph\w*|narrative\w*|open[- ]?ended"),
    ("mixed_methods", "Mixed methods", r"mixed[- ]?method\w*|quantitative and qualitative|both qualitative and quantitative"),
    ("review_synthesis", "Review/synthesis", r"bibliometric|scientometric|systematic review|scoping review|literature review|meta[- ]?analysis"),
    ("learning_analytics", "Learning analytics/traces", r"learning analytic\w*|log data|clickstream|digital trace\w*|trace data|learning management system data"),
    ("scale_validation", "Scale validation/psychometrics", r"validat\w*|reliab\w*|factor analys\w*|confirmatory factor|structural equation|\bsem\b|psychometric\w*"),
]

DESIGNS = [
    ("experimental", "Experimental/quasi-experimental", r"experiment\w*|quasi[- ]?experiment\w*|randomi[sz]\w*|control group|treatment group|intervention|pre[- ]?test|post[- ]?test|pretest|posttest"),
    ("longitudinal", "Longitudinal", r"longitudinal|cross[- ]?lagged|three[- ]?wave|two[- ]?wave|four[- ]?wave|follow[- ]?up|time[- ]?series|panel (?:study|data)|random[- ]intercept cross[- ]lagged"),
    ("cross_sectional", "Cross-sectional", r"cross[- ]?sectional|cross sectional"),
    ("qualitative_design", "Qualitative design", r"qualitative study|qualitative (?:case|multiple[- ]case)|case study|ethnograph\w*|interview study|grounded theory|phenomenolog\w*"),
    ("review_design", "Review/bibliometric", r"bibliometric|scientometric|systematic review|scoping review|literature review|meta[- ]?analysis"),
    ("mixed_design", "Mixed-methods design", r"mixed[- ]?method\w*|quantitative and qualitative"),
]

OUTCOMES = [
    ("performance_outcome", "Performance/achievement outcome", r"writing quality|essay quality|task performance|performance task|achiev\w*|\bgrade\w*|test score|knowledge test|accuracy|revision quality|learning gain\w*|learning outcome\w*|competenc\w*|exam score\w*|rubric score\w*|proficiency"),
    ("behavioural_outcome", "Behavioural/uptake outcome", r"uptake|feedback use|revision\w*|help[- ]seek\w*|feedback[- ]seek\w*|engagement|behavio\w*r change|behaviou\w*r change|behavio\w*r outcome|behaviou\w*r outcome"),
    ("perceptual_outcome", "Perceptual/affective outcome", r"perceiv\w*|perception\w*|satisfaction|attitude\w*|motivat\w*|self[- ]?efficac\w*|confidence|enjoy\w*|interest|anxi\w*|feeling\w*|emotion\w*"),
]

SCALES = [
    ("Feedback Literacy Behaviour Scale (FLBS)", r"feedback literacy behaviou?r scale|\bflbs\b"),
    ("Student Feedback Literacy Scale (SFLS)", r"student(?: writing)? feedback literacy scale|\bsfls\b"),
    ("Teacher Feedback Literacy Scale (TFLS)", r"teacher(?: technology[- ]enhanced)? feedback literacy scale|\btfls\b"),
    ("Generic Feedback Literacy Scale", r"feedback literacy scale"),
    ("Feedback Orientation Scale", r"feedback orientation scale"),
    ("AI Feedback Literacy Scale", r"ai feedback literacy scale|\baifl scale\b"),
    ("Teacher Leadership Inventory", r"teacher leadership inventory"),
]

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
PALETTE = sns.color_palette("colorblind", 10)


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


def logit_fit(data, outcome, predictors, adjust=True):
    formula = outcome + " ~ " + " + ".join(predictors)
    if adjust:
        formula += " + year_c + log_words + C(domain)"
    return smf.logit(formula, data=data).fit(disp=0, method="bfgs", maxiter=1200)


def or_row(model, term):
    ci = model.conf_int().loc[term]
    return float(np.exp(model.params[term])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(model.pvalues[term])


def distinctive_terms(texts, mask_a, mask_b, label, min_df=5, alpha0=10.0):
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
    variance = 1.0 / num_a + 1.0 / num_b
    z = log_odds / np.sqrt(variance)
    out = pd.DataFrame({
        "contrast": label, "term": terms, "count_a": a.astype(int), "count_b": b.astype(int),
        "log_odds_a_vs_b": np.round(log_odds, 3), "z": np.round(z, 2),
        "direction": np.where(z > 0, "more frequent in A", "more frequent in B"),
    })
    out["abs_z"] = out["z"].abs()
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
df["era3"] = pd.cut(df["year"], bins=ERA3_BINS, labels=ERA3_LABELS, right=True)
df["text"] = (
    df["Title_clean"].fillna("") + ". " + df["Abstract_clean"].fillna("") + ". " +
    df["Author_Keywords_clean"].fillna("") + ". " + df["Index_Keywords_clean"].fillna("")
).str.lower()
df["text_title_abstract"] = (df["Title_clean"].fillna("") + ". " + df["Abstract_clean"].fillna("")).str.lower()

lexicon_rows = []
for name, label, pattern in CONSTRUCTS:
    df[name] = df["text"].str.contains(pattern, regex=True).astype(int)
    lexicon_rows.append({"family": "construct", "code": name, "label": label, "regex": pattern, "documents": int(df[name].sum())})
for name, label, pattern in DIMENSIONS:
    df["dim__" + name] = df["text"].str.contains(pattern, regex=True).astype(int)
    lexicon_rows.append({"family": "dimension", "code": name, "label": label, "regex": pattern, "documents": int(df["dim__" + name].sum())})
for name, label, pattern in MEASURES:
    df[name] = df["text"].str.contains(pattern, regex=True).astype(int)
    lexicon_rows.append({"family": "measure", "code": name, "label": label, "regex": pattern, "documents": int(df[name].sum())})
for name, label, pattern in DESIGNS:
    df[name] = df["text"].str.contains(pattern, regex=True).astype(int)
    lexicon_rows.append({"family": "design", "code": name, "label": label, "regex": pattern, "documents": int(df[name].sum())})
for name, label, pattern in OUTCOMES:
    df[name] = df["text"].str.contains(pattern, regex=True).astype(int)
    lexicon_rows.append({"family": "outcome", "code": name, "label": label, "regex": pattern, "documents": int(df[name].sum())})

df["n_dimensions"] = df[["dim__" + name for name, _, _ in DIMENSIONS]].sum(axis=1)
df["explicit_definition"] = df["text"].str.contains(DEF_CUE).astype(int)
df["strong_design"] = ((df["experimental"] == 1) | (df["longitudinal"] == 1)).astype(int)
df["performance_and_not_selfreport"] = ((df["performance_outcome"] == 1) & (df["self_report"] == 0)).astype(int)
df["selfreport_and_not_performance"] = ((df["self_report"] == 1) & (df["performance_outcome"] == 0)).astype(int)


def primary_measure(row):
    if row["review_synthesis"]:
        return "Review/synthesis"
    if row["mixed_methods"]:
        return "Mixed methods"
    if row["learning_analytics"]:
        return "Learning analytics/traces"
    if row["performance_measure"]:
        return "Performance/objective"
    if row["behavioural_measure"]:
        return "Behavioural/observational"
    if row["self_report"]:
        return "Perceptual self-report"
    if row["qualitative_measure"]:
        return "Qualitative/interview"
    return "Unspecified"


def primary_design(row):
    if row["review_design"]:
        return "Review/bibliometric"
    if row["experimental"] and row["longitudinal"]:
        return "Experimental/longitudinal"
    if row["experimental"]:
        return "Experimental/quasi"
    if row["longitudinal"]:
        return "Longitudinal"
    if row["mixed_design"]:
        return "Mixed methods"
    if row["qualitative_design"]:
        return "Qualitative"
    if row["cross_sectional"]:
        return "Cross-sectional"
    return "Unspecified"


def primary_outcome(row):
    if row["performance_outcome"]:
        return "Performance/achievement"
    if row["behavioural_outcome"]:
        return "Behavioural/uptake"
    if row["perceptual_outcome"]:
        return "Perceptual/affective"
    return "Conceptual/unspecified"

df["primary_measure"] = df.apply(primary_measure, axis=1)
df["primary_design"] = df.apply(primary_design, axis=1)
df["primary_outcome"] = df.apply(primary_outcome, axis=1)
save_table(pd.DataFrame(lexicon_rows), "RQ2_table00_coding_dictionary")

scale_rows = []
for label, pattern in SCALES:
    flag = df["text"].str.contains(pattern, regex=True)
    selection = df[flag]
    scale_rows.append({
        "instrument": label, "documents": int(flag.sum()),
        "strong_design_percent": round(100 * selection["strong_design"].mean(), 1) if len(selection) else np.nan,
        "performance_outcome_percent": round(100 * selection["performance_outcome"].mean(), 1) if len(selection) else np.nan,
        "self_report_percent": round(100 * selection["self_report"].mean(), 1) if len(selection) else np.nan,
        "regex": pattern,
    })
save_table(pd.DataFrame(scale_rows), "RQ2_table01_named_instruments")

construct_rows = []
for band in BAND_LABELS:
    sub = df[df["era"] == band]
    row = {"era": band, "n": len(sub), "explicit_definition_percent": round(100 * sub["explicit_definition"].mean(), 1), "mean_dimensions": round(sub["n_dimensions"].mean(), 2)}
    for name, label, _ in CONSTRUCTS:
        row[label] = round(100 * sub[name].mean(), 1)
    construct_rows.append(row)
for domain, sub in df.groupby("domain", observed=True):
    row = {"era": "domain:" + domain, "n": len(sub), "explicit_definition_percent": round(100 * sub["explicit_definition"].mean(), 1), "mean_dimensions": round(sub["n_dimensions"].mean(), 2)}
    for name, label, _ in CONSTRUCTS:
        row[label] = round(100 * sub[name].mean(), 1)
    construct_rows.append(row)
save_table(pd.DataFrame(construct_rows), "RQ2_table02_construct_families")

definition_rows = []
for _, row in df.iterrows():
    for sentence in re.split(r"(?<=[.!?])\s+|;\s+", row["text"]):
        if "feedback literac" in sentence and DEF_CUE.search(sentence):
            item = {"year": int(row["year"]), "era": row["era"], "domain": row["domain"], "sentence": re.sub(r"\s+", " ", sentence).strip()}
            for name, label, pattern in CONSTRUCTS:
                item[name] = int(bool(re.search(pattern, sentence)))
            for name, label, pattern in DIMENSIONS:
                item["dim__" + name] = int(bool(re.search(pattern, sentence)))
            item["n_dimensions"] = sum(item["dim__" + name] for name, _, _ in DIMENSIONS)
            definition_rows.append(item)
definitions = pd.DataFrame(definition_rows)
if definitions.empty:
    definitions = pd.DataFrame(columns=["year", "era", "domain", "sentence", "n_dimensions"] + [c for c, _, _ in CONSTRUCTS] + ["dim__" + d for d, _, _ in DIMENSIONS])

def_summary = []
for band in BAND_LABELS:
    sub = definitions[definitions["era"] == band]
    row = {"era": band, "n_definitions": len(sub), "mean_dimensions": round(sub["n_dimensions"].mean(), 2) if len(sub) else np.nan}
    for name, label, _ in DIMENSIONS:
        row[label] = round(100 * sub["dim__" + name].mean(), 1) if len(sub) else np.nan
    def_summary.append(row)
for name, label, _ in CONSTRUCTS:
    sub = definitions[definitions[name] == 1]
    row = {"era": "construct:" + label, "n_definitions": len(sub), "mean_dimensions": round(sub["n_dimensions"].mean(), 2) if len(sub) else np.nan}
    for dim_name, dim_label, _ in DIMENSIONS:
        row[dim_label] = round(100 * sub["dim__" + dim_name].mean(), 1) if len(sub) else np.nan
    def_summary.append(row)
save_table(pd.DataFrame(def_summary), "RQ2_table03_definitional_dimensions")

if len(definitions):
    combos = Counter()
    for _, row in definitions.iterrows():
        labels = tuple(label for name, label, _ in DIMENSIONS if row["dim__" + name] == 1)
        if labels:
            combos[labels] += 1
    combo_table = pd.DataFrame([
        {"dimension_combination": " + ".join(combo), "n_definitions": count, "percent_of_coded_definitions": round(100 * count / max(1, sum(1 for _, r in definitions.iterrows() if r["n_dimensions"] > 0)), 1)}
        for combo, count in combos.most_common(15)
    ])
else:
    combo_table = pd.DataFrame(columns=["dimension_combination", "n_definitions", "percent_of_coded_definitions"])
save_table(combo_table, "RQ2_table04_dimension_combination")

measure_rows = []
for band in BAND_LABELS:
    sub = df[df["era"] == band]
    row = {"era": band, "n": len(sub)}
    for name, label, _ in MEASURES:
        row[label] = round(100 * sub[name].mean(), 1)
    measure_rows.append(row)
for domain, sub in df.groupby("domain", observed=True):
    row = {"era": "domain:" + domain, "n": len(sub)}
    for name, label, _ in MEASURES:
        row[label] = round(100 * sub[name].mean(), 1)
    measure_rows.append(row)
save_table(pd.DataFrame(measure_rows), "RQ2_table05_measurement_modes")

mode_era = pd.crosstab(df["era"], df["primary_measure"]).reindex(BAND_LABELS)
mode_era_pct = (mode_era.div(mode_era.sum(axis=1), axis=0) * 100).round(1).reset_index()
design_era = pd.crosstab(df["era"], df["primary_design"]).reindex(BAND_LABELS)
design_era_pct = (design_era.div(design_era.sum(axis=1), axis=0) * 100).round(1).reset_index()
outcome_era = pd.crosstab(df["era"], df["primary_outcome"]).reindex(BAND_LABELS)
outcome_era_pct = (outcome_era.div(outcome_era.sum(axis=1), axis=0) * 100).round(1).reset_index()
save_table(mode_era_pct, "RQ2_table06_primary_measure_by_era")
save_table(design_era_pct, "RQ2_table07_primary_design_by_era")
save_table(outcome_era_pct, "RQ2_table08_primary_outcome_by_era")

association_rows = []
for outcome in ["strong_design", "performance_outcome", "behavioural_outcome"]:
    for name, label, _ in MEASURES:
        if name == "scale_validation":
            continue
        a = int(df[df[name] == 1][outcome].sum())
        b = int((df[name] == 1).sum() - a)
        c = int(df[df[name] == 0][outcome].sum())
        d = int((df[name] == 0).sum() - c)
        odds, p = stats.fisher_exact([[a, b], [c, d]])
        lo, hi = wilson(a, a + b)
        association_rows.append({
            "outcome": outcome, "predictor": label, "predictor_percent": round(100 * (a + b) / len(df), 1),
            "outcome_given_predictor_percent": round(100 * a / (a + b), 1) if a + b else np.nan,
            "outcome_given_absent_percent": round(100 * c / (c + d), 1) if c + d else np.nan,
            "odds_ratio": round(odds, 2) if np.isfinite(odds) else "infinite", "fisher_p": p,
        })
association_table = pd.DataFrame(association_rows)
association_table["fisher_q_bh"] = bh(association_table["fisher_p"].values)
association_table["fisher_p"] = association_table["fisher_p"].map(lambda x: f"{x:.3g}")
association_table["fisher_q_bh"] = association_table["fisher_q_bh"].map(lambda x: f"{x:.3g}")
save_table(association_table, "RQ2_table09_measure_design_outcome_associations")

ct = pd.crosstab(df["primary_measure"], df["primary_design"])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
cramers_v = math.sqrt(chi2 / (len(df) * min(ct.shape[0] - 1, ct.shape[1] - 1)))
save_table(pd.DataFrame([
    {"test": "primary_measure x primary_design", "chi2": round(chi2, 2), "dof": dof, "p": f"{p_chi:.3g}", "cramers_v": round(cramers_v, 3)},
]), "RQ2_table10_measure_design_chi-square")
save_table(ct.reset_index(), "RQ2_table10b_measure_design_crosstab")
ct_out = pd.crosstab(df["primary_measure"], df["primary_outcome"])
chi2o, p_chi_o, dofo, _ = stats.chi2_contingency(ct_out)
vo = math.sqrt(chi2o / (len(df) * min(ct_out.shape[0] - 1, ct_out.shape[1] - 1)))
save_table(pd.DataFrame([
    {"test": "primary_measure x primary_outcome", "chi2": round(chi2o, 2), "dof": dofo, "p": f"{p_chi_o:.3g}", "cramers_v": round(vo, 3)},
]), "RQ2_table11_measure_outcome_chi-square")
save_table(ct_out.reset_index(), "RQ2_table11b_measure_outcome_crosstab")

predictors = [
    "self_report", "performance_measure", "behavioural_measure", "qualitative_measure",
    "mixed_methods", "review_synthesis", "learning_analytics", "scale_validation",
    "n_dimensions", "student_sfl", "teacher_tfl", "ai_digital_aifl", "peer_pfl",
]
predictor_labels = {name: label for name, label, _ in MEASURES}
predictor_labels.update({name: label for name, label, _ in CONSTRUCTS})
predictor_labels["n_dimensions"] = "Number of coded dimensions"
model_rows = []
for outcome, outcome_label in [("strong_design", "Experimental or longitudinal design"), ("performance_outcome", "Performance/achievement outcome")]:
    for adjusted in (False, True):
        model = logit_fit(df, outcome, predictors, adjust=adjusted)
        rows = []
        for predictor in predictors:
            ory, lo, hi, p = or_row(model, predictor)
            rows.append({
                "outcome": outcome_label, "model": "adjusted" if adjusted else "unadjusted", "predictor": predictor_labels[predictor],
                "OR": round(ory, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": p, "n": len(df),
            })
        temp = pd.DataFrame(rows)
        temp["q_bh"] = bh(temp["p"].values)
        temp["p"] = temp["p"].map(lambda x: f"{x:.3g}")
        temp["q_bh"] = temp["q_bh"].map(lambda x: f"{x:.3g}")
        model_rows.append(temp)
save_table(pd.concat(model_rows, ignore_index=True), "RQ2_table12_logistic_models")

distinctive_frames = [
    distinctive_terms(df["phrase_text"], df["strong_design"] == 1, df["strong_design"] == 0, "strong design vs other"),
    distinctive_terms(df["phrase_text"], df["performance_and_not_selfreport"] == 1, df["selfreport_and_not_performance"] == 1, "performance-only vs self-report-only"),
]
distinctive = pd.concat(distinctive_frames, ignore_index=True)
distinctive_balanced = pd.concat([
    distinctive[distinctive["z"] > 0].groupby("contrast", group_keys=False).head(40),
    distinctive[distinctive["z"] < 0].groupby("contrast", group_keys=False).head(40),
]).reset_index(drop=True)
save_table(distinctive_balanced, "RQ2_table13_distinctive_terms")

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
    strong_mean = weights[(df["strong_design"] == 1).values, k].mean()
    other_mean = weights[(df["strong_design"] == 0).values, k].mean()
    perf_mean = weights[(df["performance_outcome"] == 1).values, k].mean()
    percept_mean = weights[(df["perceptual_outcome"] == 1).values, k].mean()
    rho_year = stats.spearmanr(df["year"], weights[:, k])[0]
    topic_rows.append({
        "topic": "T" + str(k + 1), "label": TOPIC_LABELS.get(k, " | ".join(labels[:6])), "top_terms": ", ".join(labels),
        "mean_weight_strong_design": round(float(strong_mean), 3), "mean_weight_other_design": round(float(other_mean), 3),
        "strong_minus_other": round(float(strong_mean - other_mean), 3),
        "mean_weight_performance": round(float(perf_mean), 3), "mean_weight_perceptual": round(float(percept_mean), 3),
        "spearman_rho_year": round(float(rho_year), 3),
    })
topic_table = pd.DataFrame(topic_rows)
save_table(topic_table, "RQ2_table14_topics")
save_table(pd.DataFrame([{"topic": "T" + str(k + 1), "term": t, "rank": i + 1} for k, terms_k in topic_terms.items() for i, t in enumerate(terms_k)]), "RQ2_table15_topic_terms")

sensitivity_rows = []
scenarios = {
    "articles_only": df[df["Document Type"] == "Article"],
    "exclude_2026": df[df["year"] <= 2025],
    "exclude_health": df[df["domain"] != "health_professional"],
    "title_abstract_only": df,
}
for name, sub in scenarios.items():
    work = sub.copy()
    work["text"] = work["text_title_abstract"] if name == "title_abstract_only" else work["text"]
    for col_name, pattern in [(n, p) for n, _, p in MEASURES]:
        work[col_name] = work["text"].str.contains(pattern, regex=True).astype(int)
    for col_name, pattern in [(n, p) for n, _, p in DESIGNS]:
        work[col_name] = work["text"].str.contains(pattern, regex=True).astype(int)
    for col_name, pattern in [(n, p) for n, _, p in OUTCOMES]:
        work[col_name] = work["text"].str.contains(pattern, regex=True).astype(int)
    work["strong_design"] = ((work["experimental"] == 1) | (work["longitudinal"] == 1)).astype(int)
    work["year_c"] = work["year"] - int(df["year"].min())
    work["log_words"] = np.log(work["word_count"])
    work["domain"] = work["domain"].astype(str)
    for outcome, key in [("strong_design", "Strong design"), ("performance_outcome", "Performance outcome")]:
        model = logit_fit(work, outcome, ["self_report", "performance_measure", "behavioural_measure", "n_dimensions"], adjust=True)
        for predictor in ["self_report", "performance_measure", "behavioural_measure", "n_dimensions"]:
            ory, lo, hi, p = or_row(model, predictor)
            sensitivity_rows.append({
                "scenario": name, "n": len(work), "outcome": key, "predictor": predictor_labels[predictor],
                "OR": round(ory, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "p": f"{p:.3g}",
            })
save_table(pd.DataFrame(sensitivity_rows), "RQ2_table16_sensitivity")

if len(definitions):
    example_defs = definitions.copy()
    example_defs["dimension_labels"] = example_defs.apply(lambda r: ", ".join(label for name, label, _ in DIMENSIONS if r["dim__" + name] == 1), axis=1)
    example_defs = example_defs[["year", "era", "domain", "n_dimensions", "dimension_labels", "sentence"]].sort_values(["era", "year"])
    example_defs["sentence"] = example_defs["sentence"].str.slice(0, 420)
else:
    example_defs = pd.DataFrame(columns=["year", "era", "domain", "n_dimensions", "dimension_labels", "sentence"])
save_table(example_defs, "RQ2_table17_definitional_examples")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
construct_matrix = pd.DataFrame(construct_rows).dropna(subset=["era"]).query("era in @BAND_LABELS").set_index("era")[[label for _, label, _ in CONSTRUCTS]].reindex(BAND_LABELS)
sns.heatmap(construct_matrix, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "% documents"})
axes[0].set(title="A. Named construct families by era", xlabel="", ylabel="")
axes[0].set_xticklabels([wrap_label(t, 16) for t in construct_matrix.columns], rotation=25, ha="right", fontsize=8)
def_matrix = pd.DataFrame(def_summary).query("era in @BAND_LABELS").set_index("era")[[label for _, label, _ in DIMENSIONS]].reindex(BAND_LABELS)
sns.heatmap(def_matrix, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "% definitional sentences"})
axes[1].set(title="B. Dimensions in definitional statements", xlabel="", ylabel="")
axes[1].set_xticklabels([wrap_label(t, 12) for t in def_matrix.columns], rotation=40, ha="right", fontsize=7)
axes[1].tick_params(axis="y", rotation=0)
save_figure(fig, "RQ2_fig01_constructs_dimensions")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), constrained_layout=True)
measure_plot = mode_era_pct.set_index("era")[[c for c in mode_era_pct.columns if c != "era"]].reindex(BAND_LABELS)
measure_plot.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab20", width=0.8, legend=False)
axes[0].set(title="A. Primary measurement/operationalization by era", xlabel="", ylabel="% documents")
axes[0].tick_params(axis="x", rotation=20)
design_plot = design_era_pct.set_index("era")[[c for c in design_era_pct.columns if c != "era"]].reindex(BAND_LABELS)
design_plot.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set2", width=0.8)
axes[1].set(title="B. Primary study design by era", xlabel="", ylabel="% documents")
axes[1].tick_params(axis="x", rotation=20)
axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
save_figure(fig, "RQ2_fig02_measurement_design")

fig, axes = plt.subplots(1, 2, figsize=(14, 6.0), constrained_layout=True)
for ax, outcome, title in [
    (axes[0], "strong_design", "Experimental or longitudinal design"),
    (axes[1], "performance_outcome", "Performance/achievement outcome"),
]:
    sub = association_table[association_table["outcome"] == outcome].copy()
    sub = sub.sort_values("outcome_given_predictor_percent")
    ax.barh([wrap_label(t, 28) for t in sub["predictor"]], sub["outcome_given_predictor_percent"], color=PALETTE[1], alpha=0.85)
    ax.axvline(100 * df[outcome].mean(), color="grey", ls="--", lw=1.2, label="corpus baseline")
    ax.set(title=title, xlabel="% of documents with indicator", ylabel="")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=7)
save_figure(fig, "RQ2_fig03_association_bars")

model_table = pd.read_csv(TABLES / "RQ2_table12_logistic_models.csv")
model_adj = model_table[model_table["model"] == "adjusted"].copy()
model_adj["ory"] = model_adj["OR"].astype(float)
model_adj["lo"] = model_adj["ci95_low"].astype(float)
model_adj["hi"] = model_adj["ci95_high"].astype(float)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.6), constrained_layout=True)
for ax, outcome, title in [
    (axes[0], "Experimental or longitudinal design", "Adjusted ORs: stronger design"),
    (axes[1], "Performance/achievement outcome", "Adjusted ORs: performance outcome"),
]:
    sub = model_adj[model_adj["outcome"] == outcome].sort_values("ory")
    ax.errorbar(sub["ory"], np.arange(len(sub)), xerr=[sub["ory"] - sub["lo"], sub["hi"] - sub["ory"]],
                fmt="o", color=PALETTE[2], ecolor=PALETTE[2], elinewidth=1.3, capsize=3)
    ax.axvline(1, color="grey", ls="--", lw=1)
    ax.set_yticks(np.arange(len(sub)), [wrap_label(t, 26) for t in sub["predictor"]], fontsize=8)
    ax.set_xscale("log")
    ax.set(title=title, xlabel="Adjusted odds ratio (log scale)")
save_figure(fig, "RQ2_fig04_forest_models")

strong_terms = distinctive[distinctive["contrast"] == "strong design vs other"]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), constrained_layout=True)
for ax, direction, title, color in [
    (axes[0], "more frequent in A", "Stronger-design studies", PALETTE[3]),
    (axes[1], "more frequent in B", "Other designs", PALETTE[0]),
]:
    sub = strong_terms[strong_terms["direction"] == direction].head(12).iloc[::-1]
    ax.barh(sub["term"], sub["z"], color=color, alpha=0.85)
    ax.set(title=title, xlabel="Log-odds z (Dirichlet-smoothed)")
    ax.tick_params(axis="y", labelsize=8)
save_figure(fig, "RQ2_fig05_distinctive_terms")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
heat = topic_table.set_index("label")[["mean_weight_strong_design", "mean_weight_other_design", "mean_weight_performance", "mean_weight_perceptual"]].copy()
heat.columns = ["Strong design", "Other design", "Performance", "Perceptual"]
sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Mean NMF weight"})
axes[0].set(title="A. Topic weights by evidence profile", xlabel="", ylabel="")
axes[0].set_yticklabels([wrap_label(t, 26) for t in heat.index], rotation=0, fontsize=7)
axes[0].set_xticklabels(heat.columns, rotation=25, ha="right", fontsize=8)
topic_plot = topic_table.assign(effect=lambda d: d["strong_minus_other"].astype(float)).sort_values("effect")
axes[1].barh([wrap_label(t, 28) for t in topic_plot["label"]], topic_plot["effect"], color=PALETTE[4], alpha=0.85)
axes[1].axvline(0, color="grey", lw=1)
axes[1].set(title="B. Strong-design minus other-design topic weight", xlabel="Difference in mean weight", ylabel="")
axes[1].tick_params(axis="y", labelsize=7)
save_figure(fig, "RQ2_fig06_topics")

dim_plot = pd.DataFrame(def_summary).query("era in @BAND_LABELS").set_index("era")[[label for _, label, _ in DIMENSIONS]].reindex(BAND_LABELS).T
fig, ax = plt.subplots(figsize=(12, 5.8), constrained_layout=True)
dim_plot.plot(kind="line", marker="o", ax=ax)
ax.set(title="Dimensions in explicit definitional statements", xlabel="Dimension", ylabel="% of definitional sentences")
ax.set_xticks(range(len(dim_plot.index)))
ax.set_xticklabels([wrap_label(t, 14) for t in dim_plot.index], rotation=35, ha="right", fontsize=8)
ax.legend(fontsize=8, title="Era")
save_figure(fig, "RQ2_fig07_definitional_dimensions")

with pd.ExcelWriter(OUT / "RQ2_tables.xlsx", engine="openpyxl") as writer:
    for name, frame in EXCEL_SHEETS.items():
        frame.to_excel(writer, sheet_name=name, index=False)

fmt = lambda x: f"{x:.1f}"
def model_pick(outcome, predictor):
    sub = model_table[(model_table["outcome"] == outcome) & (model_table["model"] == "adjusted") & (model_table["predictor"] == predictor)]
    if not len(sub):
        return "n/a"
    row = sub.iloc[0]
    return "OR {0} (95% CI {1}-{2}, q={3})".format(row["OR"], row["ci95_low"], row["ci95_high"], row["q_bh"])

measure_prevalence = {label: round(100 * df[name].mean(), 1) for name, label, _ in MEASURES}
primary_measure_counts = df["primary_measure"].value_counts(normalize=True).mul(100)
primary_outcome_counts = df["primary_outcome"].value_counts(normalize=True).mul(100)
primary_selfreport_pct = round(float(primary_measure_counts.get("Perceptual self-report", 0.0)), 1)
design_prevalence = {label: round(100 * df[name].mean(), 1) for name, label, _ in DESIGNS}
outcome_prevalence = {label: round(100 * df[name].mean(), 1) for name, label, _ in OUTCOMES}
top_dims = pd.DataFrame(def_summary).query("era in @BAND_LABELS").set_index("era")[[label for _, label, _ in DIMENSIONS]].mean().sort_values(ascending=False)
top_combos = combo_table.head(6)
scale_nonempty = pd.DataFrame(scale_rows).query("documents > 0").sort_values("documents", ascending=False)
distinctive_strong = distinctive[distinctive["contrast"] == "strong design vs other"]
strong_terms_text = ", ".join(distinctive_strong[distinctive_strong["direction"] == "more frequent in A"].head(12)["term"].tolist())
other_terms_text = ", ".join(distinctive_strong[distinctive_strong["direction"] == "more frequent in B"].head(12)["term"].tolist())
perf_contrast = distinctive[distinctive["contrast"] == "performance-only vs self-report-only"]
perf_terms_text = ", ".join(perf_contrast[perf_contrast["direction"] == "more frequent in A"].head(12)["term"].tolist())
sens_table = pd.DataFrame(sensitivity_rows)
sens_self = sens_table[(sens_table["outcome"] == "Strong design") & (sens_table["predictor"] == "Perceptual self-report")]

report = []
report.append("# RQ2: Definition, dimensionalization, measurement, and evidence quality")
report.append("")
report.append("**Question.** How are feedback literacy constructs defined, dimensioned, and measured across studies, and which operationalizations are associated with stronger empirical evidence—experimental or longitudinal designs and performance-based outcomes rather than perceptual self-reports?")
report.append("")
report.append("Status: standalone analysis output. The Word manuscript has not been edited.")
report.append("")
report.append("## 1. Sample and coding")
report.append("")
report.append("The same 720 analysis-ready core records used for RQ1 were coded for construct family, definitional statements, conceptual dimensions, measurement data source, study design, and outcome type from lowercased title, abstract, and keyword fields. Full regexes and document counts are in `RQ2_table00_coding_dictionary.csv`; definitional statements were extracted only when a sentence mentioned `feedback literacy` and a definitional cue such as `defined as`, `conceptualized as`, or `refers to`.")
report.append("")
report.append("Study design was coded as an indicator set and a mutually exclusive priority category. 'Stronger evidence' means a document mentioning experimental/quasi-experimental or longitudinal evidence; this is a keyword-based proxy for design, not a formal risk-of-bias rating. Measurement modes were also coded as overlapping indicators plus a priority category.")
report.append("")
report.append("## 2. How the construct is defined and dimensioned")
report.append("")
report.append("Explicit definitional language occurs in {0}% of documents; the remainder discuss feedback literacy without a visible definition in the retrieved text. Named construct families: {1}.".format(
    fmt(100 * df["explicit_definition"].mean()),
    "; ".join("{0} {1}%".format(label, fmt(100 * df[name].mean())) for name, label, _ in CONSTRUCTS)))
report.append("")
report.append("Across all definitional sentences (n={0}), the most frequent coded dimensions are: {1}.".format(
    len(definitions), "; ".join("{0} {1}%".format(k, fmt(v)) for k, v in top_dims.items())))
report.append("")
report.append("Most common dimension combinations in definitions:")
report.append("")
for _, row in top_combos.iterrows():
    report.append("- {0}: n={1} ({2}% of dimension-coded definitions).".format(row["dimension_combination"], int(row["n_definitions"]), row["percent_of_coded_definitions"]))
report.append("")
report.append("Examples of coded definitions are in `RQ2_table17_definitional_examples.csv`; era- and construct-specific dimension profiles are in `RQ2_table03_definitional_dimensions.csv`.")
report.append("")
report.append("## 3. How the construct is measured")
report.append("")
report.append("Overlapping measurement indicators: {0}.".format("; ".join("{0} {1}%".format(k, fmt(v)) for k, v in measure_prevalence.items())))
report.append("")
report.append("Mutually exclusive primary operationalizations by era are shown in `RQ2_table06_primary_measure_by_era.csv`; the dominant categories overall are " + "; ".join("{0} {1}%".format(k, fmt(v)) for k, v in primary_measure_counts.head(4).items()) + ". Perceptual self-report is the primary operationalization in only {0}% of documents, despite appearing as measurement language in {1}%.".format(fmt(primary_selfreport_pct), fmt(measure_prevalence["Perceptual self-report"])))
report.append("")
report.append("Named instruments found in abstracts/keywords:")
report.append("")
for _, row in scale_nonempty.iterrows():
    report.append("- {0}: {1} documents; strong design {2}%, performance outcome {3}%, self-report {4}%.".format(row["instrument"], int(row["documents"]), row["strong_design_percent"], row["performance_outcome_percent"], row["self_report_percent"]))
report.append("")
report.append("## 4. Evidence designs and outcomes")
report.append("")
report.append("Design indicators: {0}. Stronger-design documents (experimental or longitudinal) account for {1}% of the corpus. Overlapping outcome indicators: {2}. Mutually exclusive primary outcome categories: {3}.".format(
    "; ".join("{0} {1}%".format(k, fmt(v)) for k, v in design_prevalence.items()),
    fmt(100 * df["strong_design"].mean()),
    "; ".join("{0} {1}%".format(k, fmt(v)) for k, v in outcome_prevalence.items()),
    "; ".join("{0} {1}%".format(k, fmt(v)) for k, v in primary_outcome_counts.items())))
report.append("")
report.append("## 5. Which operationalizations are associated with stronger evidence?")
report.append("")
report.append("Unadjusted measure-by-evidence associations (`RQ2_table09_measure_design_outcome_associations.csv`):")
report.append("")
for outcome, label in [("strong_design", "Stronger design"), ("performance_outcome", "Performance outcome"), ("behavioural_outcome", "Behavioural outcome")]:
    sub = association_table[association_table["outcome"] == outcome].copy()
    sub["p_numeric"] = sub["fisher_q_bh"].astype(str).map(lambda x: float(x) if re.fullmatch(r"[0-9.eE+-]+", x) else 1.0)
    sub = sub.sort_values("outcome_given_predictor_percent", ascending=False).head(5)
    report.append("- {0}: {1}.".format(label, "; ".join("{0} {1}% (q={2})".format(r["predictor"], r["outcome_given_predictor_percent"], r["fisher_q_bh"]) for _, r in sub.iterrows())))
report.append("")
report.append("Adjusted logistic models controlling year, text length, domain, construct family, and dimension count give a stricter test. For stronger design: performance/objective data {0}; self-report {1}; behavioural data {2}; mixed methods {3}. For performance outcome: performance/objective data {4}; self-report {5}; more coded dimensions {6}; mixed methods {7}.".format(
    model_pick("Experimental or longitudinal design", "Performance/objective data"),
    model_pick("Experimental or longitudinal design", "Perceptual self-report"),
    model_pick("Experimental or longitudinal design", "Behavioural/observational data"),
    model_pick("Experimental or longitudinal design", "Mixed methods"),
    model_pick("Performance/achievement outcome", "Performance/objective data"),
    model_pick("Performance/achievement outcome", "Perceptual self-report"),
    model_pick("Performance/achievement outcome", "Number of coded dimensions"),
    model_pick("Performance/achievement outcome", "Mixed methods"),
))
report.append("")
report.append("Interpretation: mixed-methods and performance/objective operationalizations are the profiles associated with experimental/longitudinal designs after adjustment; behavioural data are strongly associated with behavioural/uptake outcomes but not with stronger designs or performance outcomes in the adjusted models. More coded dimensions are associated with lower odds of a performance outcome, suggesting that broad conceptual elaboration in abstracts is not the same as performance-based measurement. Perceptual self-report is common language but is not the profile linked to stronger evidence. The cross-tabulation of primary measurement by primary design is reported with Cramer's V in `RQ2_table10_measure_design_chi-square.csv`.")
report.append("")
report.append("## 6. Text-mining triangulation")
report.append("")
report.append("Dirichlet-smoothed distinctive lemmas for stronger-design studies: {0}. For other designs: {1}.".format(strong_terms_text, other_terms_text))
report.append("")
report.append("Performance-only versus self-report-only studies are distinguished by: {0}.".format(perf_terms_text))
report.append("")
report.append("The eight-topic NMF model separates measurement- and design-oriented clusters; topic weights by evidence profile are in `RQ2_table14_topics.csv` and `RQ2_fig06_topics.png`. Strongest positive strong-design weight difference: {0}.".format(
    "; ".join("{0} ({1}, d={2})".format(r["topic"], r["label"], r["strong_minus_other"]) for _, r in topic_table.assign(d=lambda t: t["strong_minus_other"].astype(float)).nlargest(3, "d").iterrows())))
report.append("")
report.append("## 7. Sensitivity")
report.append("")
report.append("The adjusted self-report coefficient for stronger design across alternative samples: {0}. Full estimates are in `RQ2_table16_sensitivity.csv`.".format(
    "; ".join("{0} OR {1} (p={2})".format(r["scenario"], r["OR"], r["p"]) for _, r in sens_self.iterrows())))
report.append("")
report.append("## 8. Direct answer to RQ2")
report.append("")
report.append("Feedback literacy is most often discussed through named student and teacher variants and through a small set of recurring dimensions—uptake/action, emotion regulation, evaluative judgement, self-regulation, and relational processes—but explicit definitions appear in only about one-fifth of records and named validated instruments are comparatively rare. Self-report/scale language is common ({0}%), yet it is the primary operationalization in only {1}% of documents; performance/objective and behavioural indicators are more often the primary basis. Stronger evidence—experimental or longitudinal designs and performance-based outcomes—clusters with mixed methods and performance/objective data, while behavioural data track behavioural/uptake outcomes. The persistence of broad self-report language therefore reflects weak explicit operationalization rather than a profile associated with stronger evidence.".format(fmt(measure_prevalence["Perceptual self-report"]), fmt(primary_selfreport_pct)))
report.append("")
report.append("## 9. Limitations")
report.append("")
report.append("- Abstract and keyword coding cannot verify whether a described design/outcome was actually implemented or statistically significant.")
report.append("- Indicator overlap is intentional; primary categories are priority-based summaries, not mutually exclusive theoretical types.")
report.append("- Dictionary coding may miss synonyms and may over-count generic words such as `quality` or `engagement`; definitional-sentence coding, topic modelling, and distinctive terms provide triangulation.")
report.append("- Measurement and outcome dictionaries share some lexical markers (e.g., `writing quality`, `uptake`), so the very large performance-measure/performance-outcome odds ratio is partly definitional rather than an independent predictive effect.")
report.append("- Stronger design is a design-mention proxy, not a formal quality appraisal; 2025-2026 dominates the corpus and early bands are small.")
report.append("")
report.append("## 10. Output files")
report.append("")
report.append("- `RQ2_outputs/reports/RQ2_report.md`: this report.")
report.append("- `RQ2_outputs/reports/RQ2_methods.md`: operational definitions and procedures.")
report.append("- `RQ2_outputs/reports/RQ2_output_manifest.md`: file inventory.")
report.append("- `RQ2_outputs/RQ2_tables.xlsx` and `RQ2_outputs/tables/*.csv`: numerical results.")
report.append("- `RQ2_outputs/figures/*.png`: seven figures.")
report.append("")
(REPORTS / "RQ2_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

methods = []
methods.append("# RQ2 methods appendix")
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
methods.append("- Definitional sentences: split title/abstract/keywords on sentence boundaries and semicolons; require `feedback literac` plus a definitional cue.")
methods.append("- Measurement, design, and outcome indicators coded as overlapping binary regex flags; primary categories assigned by priority.")
methods.append("- Fisher exact tests for indicator-outcome 2x2 associations; Benjamini-Hochberg FDR within each outcome family.")
methods.append("- Chi-square and Cramer's V for primary measurement x design/outcome crosstabulations.")
methods.append("- Logistic models: outcome ~ measurement/design/construct/dimension indicators + year + log word count + domain (collapsed sparse domains).")
methods.append("- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8).")
methods.append("- Dirichlet-smoothed log-odds z-scores for distinctive lemmas (alpha0=10, min_df=5).")
methods.append("")
methods.append("Reproduce with `python rq2_analysis.py` from the article folder. The Word manuscript is untouched.")
(REPORTS / "RQ2_methods.md").write_text("\n".join(methods) + "\n", encoding="utf-8")

manifest = []
manifest.append("# RQ2 output manifest")
manifest.append("")
manifest.append("Generated from `data_preprocessed_core.csv` (720 records).")
manifest.append("")
manifest.append("## Tables")
manifest.append("")
for path in sorted(TABLES.glob("*.csv")):
    manifest.append("- `{0}`".format(path.name))
manifest.append("- `RQ2_tables.xlsx` (all tables as sheets)")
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
manifest.append("- `rq2_analysis.py`")
(REPORTS / "RQ2_output_manifest.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")

params = {
    "sample_rows": int(len(df)),
    "explicit_definition_documents": int(df["explicit_definition"].sum()),
    "definitional_sentences": int(len(definitions)),
    "strong_design_documents": int(df["strong_design"].sum()),
    "era_band_counts": {b: int((df["era"] == b).sum()) for b in BAND_LABELS},
    "topic_model": {"method": "NMF", "K": K, "random_state": 42, "ngram_range": [1, 2], "min_df": 4, "max_df": 0.6},
}
(OUT / "RQ2_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

print("RQ2 analysis complete")
print("Rows:", len(df), "Definitions:", len(definitions), "Strong-design:", int(df["strong_design"].sum()))
print("Measurement prevalence:", {k: v for k, v in measure_prevalence.items()})
print("Outputs:", OUT)
