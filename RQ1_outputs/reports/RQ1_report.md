# RQ1: Conceptual evolution of feedback literacy

**Question.** How has the conceptual boundary of feedback literacy shifted from an individual cognitive-affective capacity toward relational, agentic, socio-political, and digitally mediated constructions?

Status: standalone analysis output. The Word manuscript has not been edited.

## 1. Analytical sample

The analysis used `data_preprocessed_core.csv`, the 720 analysis-ready records flagged `include_in_analysis=True` in the preprocessing pipeline. Records are English, core-scope (`feedback literacy` in title/abstract/keywords), non-noise, abstract >=80 words, publication year <=2026, and canonical after exact/near deduplication. Years span 2017-2026. Era bands are <=2021, 2022-2023, 2024, 2025-2026.

Sample by era: <=2021 n=64; 2022-2023 n=119; 2024 n=106; 2025-2026 n=431. Domains: education_general n=404; language_applied_linguistics n=221; health_professional n=88; other_combined n=7.

The corpus is strongly weighted to recent years (59.9% of records are 2025-2026), so all inferences use within-corpus proportions and year-adjusted models rather than raw publication counts.

## 2. Operationalization

Five theory-driven frames were coded from lowercased title + abstract + author keywords + index keywords using a transparent regular-expression dictionary stored in `RQ1_table00_coding_dictionary.csv`. Each frame has two or three subdimensions. A document is coded 1 if any subdimension pattern occurs; counts per 1,000 words are also computed. Patterns were checked against term frequencies before finalization (for example, `e-feedback` was bounded with `\b` to avoid `give feedback`).

- **Individual cognitive-affective:** cognitive, affective, and individual-capacity language (e.g., cognition, knowledge, judgement, emotion, motivation, self-efficacy, capacity, competence).
- **Relational-dialogic:** dialogue, negotiation, relationships, social/sociocultural processes, collaboration, interaction, trust.
- **Agentic:** explicit agency/autonomy, self-regulation, proactivity and feedback seeking.
- **Socio-political:** equity/inclusion/diversity/justice and power/critical/ideology language; `power` alone was not accepted without relational or critical context.
- **Digitally mediated:** AI-specific terms (AI, GenAI, ChatGPT, LLM, automated/algorithmic feedback) and digital-infrastructure terms (digital, technology, online, e-feedback, platform, LMS).

Triangulation: (i) binomial logistic trends per year; (ii) quasi-Poisson trends in matches per 1,000 words with a log word-count offset; (iii) early-vs-recent Fisher contrasts; (iv) frame co-occurrence phi coefficients; (v) NMF topic model on preprocessed phrase text; (vi) Dirichlet-smoothed log-odds distinctive terms; (vii) coding of sentences that explicitly define or conceptualize feedback literacy. Benjamini-Hochberg q-values control false discovery rate within each family of tests.

## 3. Results

### 3.1 Frame prevalence and adjusted trends

- Individual cognitive-affective: 90.6% in <=2021 vs 90.5% in 2025-2026 (-0.1 pp); adjusted OR/year = 0.924 (95% CI 0.796-1.071, q=0.367).
- Relational-dialogic: 62.5% in <=2021 vs 61.3% in 2025-2026 (-1.2 pp); adjusted OR/year = 1.001 (95% CI 0.92-1.089, q=0.98).
- Agentic: 26.6% in <=2021 vs 37.6% in 2025-2026 (+11.0 pp); adjusted OR/year = 1.092 (95% CI 0.997-1.195, q=0.0947).
- Socio-political: 7.8% in <=2021 vs 19.5% in 2025-2026 (+11.7 pp); adjusted OR/year = 1.181 (95% CI 1.035-1.347, q=0.0331).
- Digitally mediated: 40.6% in <=2021 vs 62.6% in 2025-2026 (+22.0 pp); adjusted OR/year = 1.21 (95% CI 1.11-1.32, q=7.67e-05).

The individual cognitive-affective frame remains highly prevalent rather than disappearing. The clearest expansion is digitally mediated and AI-specific language, concentrated in 2025-2026; socio-political and explicit-agency language also rise from a low base. Relational language is already common in the early band and does not show a comparable increase in this corpus.

### 3.2 Subdimension change (early vs recent)

- AI-specific: 0.0% -> 40.6% (+40.6 pp, q=8.28e-13).
- Equity/inclusion: 7.8% -> 18.8% (+11.0 pp, q=0.131).
- Explicit agency: 7.8% -> 20.4% (+12.6 pp, q=0.0934).
- Dialogic: 26.6% -> 21.1% (-5.4 pp, q=0.665).
- Cognitive: 82.8% -> 79.6% (-3.2 pp, q=0.824).
- Affective: 45.3% -> 47.1% (+1.8 pp, q=1).

### 3.3 Breadth and co-occurrence

Mean frames per document changed from 2.28 in <=2021 to 2.71 in 2025-2026; documents coding on at least three frames changed from 37.5% to 58.7%. This supports boundary *broadening* rather than a clean replacement of one construction by another.

Largest increases in joint presence (early -> recent): Individual cognitive-affective + Digitally mediated: 35.9% -> 58.2%; Agentic + Digitally mediated: 7.8% -> 26.2%; Relational-dialogic + Digitally mediated: 25.0% -> 38.5%; Individual cognitive-affective + Socio-political: 6.2% -> 17.2%.

### 3.4 Unsupervised topic evidence

An eight-topic NMF model on lemmatized phrase text gives independent evidence of thematic movement. Topics with the strongest positive year association: T2 (Generative-AI and ChatGPT feedback, rho=0.481, top terms: genai, generated_feedback, chatgpt, generative_ai, revision, feedback, based, supported, generative_ai_genai, ); T6 (Pre-service teacher education interventions, rho=0.08, top terms: pre, service_teacher, pre service_teacher, teacher_education, intervention, post, preservice_teacher, service,); T7 (Self-regulated learning and self-assessment, rho=0.074, top terms: self, assessment, regulated, self assessment, regulated_learning, self regulated_learning, reflection, self re).

Topics with the strongest negative year association: T8 (Peer review and publication practices, rho=-0.144); T1 (General higher-education feedback process, rho=-0.293).

### 3.5 Definitional statements

Sentences explicitly defining/conceptualizing feedback literacy were extracted (n=62). Frame prevalence within those sentences by era:

- <=2021: n=10; Individual cognitive-affective 50.0%, Relational-dialogic 0.0%, Agentic 10.0%, Socio-political 0.0%, Digitally mediated 10.0%
- 2022-2023: n=13; Individual cognitive-affective 53.8%, Relational-dialogic 38.5%, Agentic 15.4%, Socio-political 7.7%, Digitally mediated 7.7%
- 2024: n=13; Individual cognitive-affective 38.5%, Relational-dialogic 0.0%, Agentic 0.0%, Socio-political 0.0%, Digitally mediated 7.7%
- 2025-2026: n=26; Individual cognitive-affective 61.5%, Relational-dialogic 15.4%, Agentic 3.8%, Socio-political 0.0%, Digitally mediated 30.8%

### 3.6 Distinctive vocabulary

Early-associated lemmas: respect, forward, feedback_practice, patient, work, social, pilot, integrated_learning, health_profession, student_feedback_literacy. Recent-associated lemmas: reflection, feedback_literacy, level, non, based, competency, engagement, outcome, stage, finding.
AI-related lemmas with >=10 recent occurrences (recent vs early counts): genai (142 vs 0), chatgpt (70 vs 0), ai_feedback (43 vs 0), llm (33 vs 0), generative_ai_genai (30 vs 0), ai_feedback_literacy (29 vs 0), genai_feedback (19 vs 0), ai_tool (15 vs 0).

### 3.7 Sensitivity

Adjusted year trends were re-estimated for articles only, after excluding 2026, after excluding health/professional records, using title+abstract only, and within 2017-2024. Digitally mediated results by scenario:

- articles_only (n=576): digitally mediated OR/year 1.252 (95% CI 1.131-1.386, p=1.47e-05).
- exclude_2026 (n=406): digitally mediated OR/year 1.067 (95% CI 0.944-1.206, p=0.3).
- exclude_health (n=632): digitally mediated OR/year 1.285 (95% CI 1.167-1.414, p=3.2e-07).
- title_abstract_only (n=720): digitally mediated OR/year 1.207 (95% CI 1.107-1.316, p=2.12e-05).
- 2017_2024_only (n=289): digitally mediated OR/year 0.962 (95% CI 0.819-1.129, p=0.633).

The positive digitally mediated trend remains in the full corpus, articles-only, health-excluded, and title+abstract-only analyses, but it disappears when 2026 is excluded or when estimation is confined to 2017-2024. The change is therefore best described as a sharp post-2024 expansion, not a gradual linear trend across the whole observation window. Full estimates are in `RQ1_table13_sensitivity.csv`.

## 4. Direct answer to RQ1

The conceptual boundary has broadened, not simply migrated. The older individual cognitive-affective vocabulary remains prevalent across the corpus. Relational-dialogic language was already common in the earliest band and remains so. Agency and socio-political equity/power language increase moderately. The largest and most robust recent change is the arrival of digitally mediated and AI-specific constructions, which are essentially absent before 2022 and prominent in 2025-2026; sensitivity analyses locate this as a post-2024 discontinuity rather than a steady long-run trend. Joint coding and topic-model results show that newer constructions tend to be layered onto, rather than substituted for, the individual and relational bases of feedback literacy.

## 5. Limitations

- Dictionary coding is transparent but cannot fully disambiguate metaphorical or generic uses; definitional-sentence coding and unsupervised topics are included as triangulation.
- 2025-2026 accounts for most records and 2026 is not a complete calendar year at the search date; results describe the retrieved corpus, not publication productivity.
- Abstracts and keywords only are available; full-text operationalizations cannot be assessed.
- Early bands are small (<=2021 n=64), so early percentages have wide intervals and should be read as approximate.
- Cross-sectional association with year is not a causal account of conceptual change.

## 6. Output files

- `RQ1_outputs/reports/RQ1_report.md`: this report.
- `RQ1_outputs/reports/RQ1_methods.md`: operational definitions and statistical methods.
- `RQ1_outputs/reports/RQ1_output_manifest.md`: file inventory.
- `RQ1_outputs/RQ1_tables.xlsx` and `RQ1_outputs/tables/*.csv`: all numerical results.
- `RQ1_outputs/figures/*.png`: seven publication-ready figures.

