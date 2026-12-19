# Reframing Feedback Literacy in the Age of Generative AI

Replication package for the manuscript `feedback-literacy-2026-12-19.docx`: a statistical text-mining analysis of conceptual evolution, construct operationalization, and human–AI feedback research.

## Abstract

Feedback literacy is now a central concern in assessment research. Yet we still know relatively little about how the construct is being reframed and operationalised in generative-AI contexts. We analysed 720 Scopus records on feedback literacy published between 2017 and 2026. We combined theory-driven dictionary coding with logistic and quasi-Poisson models, Fisher contrasts, non-negative matrix factorisation, and Dirichlet-smoothed log-odds analyses. The results point to an expansion of the construct rather than a replacement of earlier views. Individual cognitive–affective language remains common, while digitally mediated, socio-political, and agentic framings have grown, especially after 2024. Explicit definitions appeared in only about one-fifth of the records. Self-report language was widespread, but mixed-methods and performance/objective markers were more closely associated with stronger empirical designs after adjustment. Compared with human-only studies, AI-involved studies used more language related to ethics, risk, and conceptual redefinition, including in 2025–2026. Taken together, these findings position feedback literacy as a socio-technical capacity shared across learners, teachers, peers, and AI systems. They also point to the need for measurement and feedback designs that build evaluative judgement, calibrated trust, and ethical responsibility without displacing human recognition.

**Keywords:** feedback literacy; generative artificial intelligence; assessment; text mining; bibliometric analysis; evaluative judgement; teacher feedback literacy; student feedback literacy; ethics; higher education

## Research questions

- **RQ1:** How have conceptual boundaries shifted from individual cognitive–affective constructions toward relational, agentic, socio-political, and digitally mediated framings?
- **RQ2:** How is the construct defined, dimensionalised, and measured, and which operationalizations are associated with stronger evidence profiles?
- **RQ3:** How do AI-mediated studies redefine feedback literacy relative to human-feedback research in terms of agency, trust and ethics, equity, and uptake?

## Repository contents

| Path | Description |
| --- | --- |
| `feedback-literacy-2026-12-19.docx` | Manuscript |
| `preprocess_scopus_2026.py` | Scopus export cleaning, deduplication, and core-corpus construction |
| `rq1_analysis.py`, `rq2_analysis.py`, `rq3_analysis.py` | RQ analysis scripts |
| `data_preprocessed_core.csv` | 720 analysis-ready core records used by all three RQ scripts |
| `preprocessing_summary.json` | Preprocessing counts and corpus diagnostics |
| `info.xlsx` | Export/field information for the Scopus data |
| `RQ1_outputs/`, `RQ2_outputs/`, `RQ3_outputs/` | Tables (CSV + XLSX), figures (PNG), methods, reports, and output manifests |

Each `RQ*_outputs/reports/RQ*_output_manifest.md` lists every generated artefact.

## Data availability

The raw Scopus export (`data.csv`, 55 MB) and the full preprocessed corpus (`data_preprocessed.csv`, 196 MB) are **not** included because they exceed practical GitHub size limits. The analysis-ready core corpus (`data_preprocessed_core.csv`, 7.6 MB) that reproduces all reported results is included. `preprocessing_summary.json` documents the full pipeline's counts, and `info.xlsx` records the export metadata.

## Reproduction

Install dependencies:

```bash
pip install -r requirements.txt
```

Re-run the analyses from the repository root (paths are resolved relative to each script):

```bash
python rq1_analysis.py
python rq2_analysis.py
python rq3_analysis.py
```

These commands regenerate the contents of `RQ1_outputs/`, `RQ2_outputs/`, and `RQ3_outputs/`.

To rebuild the preprocessed corpora from scratch, place the raw Scopus export at `data.csv` in the repository root and run:

```bash
python preprocess_scopus_2026.py
```

`spacy` and `nltk` are used for stop words and lemmatisation; a locally available English stop-word lexicon and WordNet data are required by the preprocessing script.
