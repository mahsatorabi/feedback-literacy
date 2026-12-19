# RQ2: Definition, dimensionalization, measurement, and evidence quality

**Question.** How are feedback literacy constructs defined, dimensioned, and measured across studies, and which operationalizations are associated with stronger empirical evidence—experimental or longitudinal designs and performance-based outcomes rather than perceptual self-reports?

Status: standalone analysis output. The Word manuscript has not been edited.

## 1. Sample and coding

The same 720 analysis-ready core records used for RQ1 were coded for construct family, definitional statements, conceptual dimensions, measurement data source, study design, and outcome type from lowercased title, abstract, and keyword fields. Full regexes and document counts are in `RQ2_table00_coding_dictionary.csv`; definitional statements were extracted only when a sentence mentioned `feedback literacy` and a definitional cue such as `defined as`, `conceptualized as`, or `refers to`.

Study design was coded as an indicator set and a mutually exclusive priority category. 'Stronger evidence' means a document mentioning experimental/quasi-experimental or longitudinal evidence; this is a keyword-based proxy for design, not a formal risk-of-bias rating. Measurement modes were also coded as overlapping indicators plus a priority category.

## 2. How the construct is defined and dimensioned

Explicit definitional language occurs in 21.8% of documents; the remainder discuss feedback literacy without a visible definition in the retrieved text. Named construct families: Student feedback literacy (SFL) 21.8%; Teacher feedback literacy (TFL) 11.2%; AI/digital feedback literacy (AIFL) 2.4%; Peer feedback literacy 3.1%.

Across all definitional sentences (n=58), the most frequent coded dimensions are: Uptake/action 25.6%; Emotion regulation 15.9%; Relational/dialogic 9.9%; Evaluative judgement 9.9%; Digital/AI mediation 9.1%; Appreciation/valuing 5.8%; Self-regulation/metacognition 3.0%; Agency/autonomy 1.9%; Equity/power/critical 1.9%; Ethics/trust/responsibility 1.1%.

Most common dimension combinations in definitions:

- Uptake/action: n=8 (26.7% of dimension-coded definitions).
- Digital/AI mediation: n=5 (16.7% of dimension-coded definitions).
- Emotion regulation: n=3 (10.0% of dimension-coded definitions).
- Uptake/action + Relational/dialogic: n=3 (10.0% of dimension-coded definitions).
- Appreciation/valuing + Evaluative judgement + Emotion regulation + Uptake/action: n=2 (6.7% of dimension-coded definitions).
- Emotion regulation + Relational/dialogic: n=2 (6.7% of dimension-coded definitions).

Examples of coded definitions are in `RQ2_table17_definitional_examples.csv`; era- and construct-specific dimension profiles are in `RQ2_table03_definitional_dimensions.csv`.

## 3. How the construct is measured

Overlapping measurement indicators: Perceptual self-report 43.1%; Performance/objective data 57.2%; Behavioural/observational data 60.8%; Qualitative/interview data 48.1%; Mixed methods 12.8%; Review/synthesis 7.4%; Learning analytics/traces 3.8%; Scale validation/psychometrics 15.0%.

Mutually exclusive primary operationalizations by era are shown in `RQ2_table06_primary_measure_by_era.csv`; the dominant categories overall are Performance/objective 42.8%; Behavioural/observational 20.6%; Mixed methods 11.9%; Review/synthesis 7.4%. Perceptual self-report is the primary operationalization in only 5.3% of documents, despite appearing as measurement language in 43.1%.

Named instruments found in abstracts/keywords:

- Generic Feedback Literacy Scale: 30 documents; strong design 33.3%, performance outcome 33.3%, self-report 96.7%.
- Student Feedback Literacy Scale (SFLS): 13 documents; strong design 23.1%, performance outcome 23.1%, self-report 100.0%.
- Feedback Literacy Behaviour Scale (FLBS): 10 documents; strong design 40.0%, performance outcome 30.0%, self-report 100.0%.
- Teacher Feedback Literacy Scale (TFLS): 6 documents; strong design 33.3%, performance outcome 33.3%, self-report 100.0%.
- Feedback Orientation Scale: 3 documents; strong design 66.7%, performance outcome 66.7%, self-report 100.0%.
- Teacher Leadership Inventory: 1 documents; strong design 0.0%, performance outcome 0.0%, self-report 100.0%.

## 4. Evidence designs and outcomes

Design indicators: Experimental/quasi-experimental 20.6%; Longitudinal 11.1%; Cross-sectional 2.4%; Qualitative design 13.2%; Review/bibliometric 7.4%; Mixed-methods design 12.6%. Stronger-design documents (experimental or longitudinal) account for 29.3% of the corpus. Overlapping outcome indicators: Performance/achievement outcome 34.7%; Behavioural/uptake outcome 39.9%; Perceptual/affective outcome 48.9%. Mutually exclusive primary outcome categories: Performance/achievement 34.7%; Behavioural/uptake 25.8%; Conceptual/unspecified 21.4%; Perceptual/affective 18.1%.

## 5. Which operationalizations are associated with stronger evidence?

Unadjusted measure-by-evidence associations (`RQ2_table09_measure_design_outcome_associations.csv`):

- Stronger design: Mixed methods 50.0% (q=5.34e-05); Review/synthesis 37.7% (q=0.261); Performance/objective data 34.0% (q=0.00687); Perceptual self-report 33.9% (q=0.0544); Qualitative/interview data 33.5% (q=0.0529).
- Performance outcome: Performance/objective data 57.0% (q=5.36e-54); Review/synthesis 45.3% (q=0.211); Mixed methods 41.3% (q=0.261); Perceptual self-report 38.1% (q=0.217); Behavioural/observational data 35.2% (q=0.885).
- Behavioural outcome: Behavioural/observational data 65.5% (q=6.24e-87); Mixed methods 56.5% (q=0.00313); Review/synthesis 49.1% (q=0.268); Qualitative/interview data 43.4% (q=0.159); Performance/objective data 42.0% (q=0.268).

Adjusted logistic models controlling year, text length, domain, construct family, and dimension count give a stricter test. For stronger design: performance/objective data OR 1.594 (95% CI 1.111-2.287, q=0.0732); self-report OR 1.195 (95% CI 0.834-1.712, q=0.555); behavioural data OR 1.107 (95% CI 0.755-1.623, q=0.755); mixed methods OR 2.216 (95% CI 1.342-3.659, q=0.0242). For performance outcome: performance/objective data OR 30.31 (95% CI 16.84-54.554, q=7.080000000000001e-29); self-report OR 1.094 (95% CI 0.729-1.641, q=0.925); more coded dimensions OR 0.81 (95% CI 0.71-0.925, q=0.0118); mixed methods OR 1.307 (95% CI 0.72-2.373, q=0.703).

Interpretation: mixed-methods and performance/objective operationalizations are the profiles associated with experimental/longitudinal designs after adjustment; behavioural data are strongly associated with behavioural/uptake outcomes but not with stronger designs or performance outcomes in the adjusted models. More coded dimensions are associated with lower odds of a performance outcome, suggesting that broad conceptual elaboration in abstracts is not the same as performance-based measurement. Perceptual self-report is common language but is not the profile linked to stronger evidence. The cross-tabulation of primary measurement by primary design is reported with Cramer's V in `RQ2_table10_measure_design_chi-square.csv`.

## 6. Text-mining triangulation

Dirichlet-smoothed distinctive lemmas for stronger-design studies: pre, sfl, rhetorical, level, stage, non, follow, pre service_teacher, improved, service_teacher, effect, instructor. For other designs: higher_education, challenge, topic, discipline, type, way, teacher, socio, internal_feedback, supervisor, background, educator.

Performance-only versus self-report-only studies are distinguished by: assessment, outcome, agency, peer_assessment, revision, focused, assessment_literacy, scoping_review, literacy, medical_education, teamwork, experimental.

The eight-topic NMF model separates measurement- and design-oriented clusters; topic weights by evidence profile are in `RQ2_table14_topics.csv` and `RQ2_fig06_topics.png`. Strongest positive strong-design weight difference: T6 (Pre-service teacher education interventions, d=0.027); T2 (Generative-AI and ChatGPT feedback, d=0.012); T3 (Writing and peer feedback literacy, d=0.009).

## 7. Sensitivity

The adjusted self-report coefficient for stronger design across alternative samples: articles_only OR 1.344 (p=0.12); exclude_2026 OR 1.115 (p=0.641); exclude_health OR 1.22 (p=0.284); title_abstract_only OR 1.283 (p=0.152). Full estimates are in `RQ2_table16_sensitivity.csv`.

## 8. Direct answer to RQ2

Feedback literacy is most often discussed through named student and teacher variants and through a small set of recurring dimensions—uptake/action, emotion regulation, evaluative judgement, self-regulation, and relational processes—but explicit definitions appear in only about one-fifth of records and named validated instruments are comparatively rare. Self-report/scale language is common (43.1%), yet it is the primary operationalization in only 5.3% of documents; performance/objective and behavioural indicators are more often the primary basis. Stronger evidence—experimental or longitudinal designs and performance-based outcomes—clusters with mixed methods and performance/objective data, while behavioural data track behavioural/uptake outcomes. The persistence of broad self-report language therefore reflects weak explicit operationalization rather than a profile associated with stronger evidence.

## 9. Limitations

- Abstract and keyword coding cannot verify whether a described design/outcome was actually implemented or statistically significant.
- Indicator overlap is intentional; primary categories are priority-based summaries, not mutually exclusive theoretical types.
- Dictionary coding may miss synonyms and may over-count generic words such as `quality` or `engagement`; definitional-sentence coding, topic modelling, and distinctive terms provide triangulation.
- Measurement and outcome dictionaries share some lexical markers (e.g., `writing quality`, `uptake`), so the very large performance-measure/performance-outcome odds ratio is partly definitional rather than an independent predictive effect.
- Stronger design is a design-mention proxy, not a formal quality appraisal; 2025-2026 dominates the corpus and early bands are small.

## 10. Output files

- `RQ2_outputs/reports/RQ2_report.md`: this report.
- `RQ2_outputs/reports/RQ2_methods.md`: operational definitions and procedures.
- `RQ2_outputs/reports/RQ2_output_manifest.md`: file inventory.
- `RQ2_outputs/RQ2_tables.xlsx` and `RQ2_outputs/tables/*.csv`: numerical results.
- `RQ2_outputs/figures/*.png`: seven figures.

