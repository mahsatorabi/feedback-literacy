# RQ3 methods appendix

## Coding dictionary

| Family | Code | Label | Regex | Documents |
|---|---|---|---|---|
| group | ai_involved | AI-involved study | `\bai\b\|artificial intelligence\|generative ai\|\bgenai\b\|chatgpt\|\bgpt-?4\b\|\bllms?\b\|large language model\w*\|machine learning\|automated feedback\|algorithm\w*\|chatbot\w*\|intelligent tutoring\|adaptive feedback\|ai[- ]mediated\|ai[- ]assisted\|ai[- ]enabled` | 189 |
| group | genai_strict | Strict generative-AI/LLM study | `generative ai\|\bgenai\b\|chatgpt\|\bgpt-?4\b\|\bllms?\b\|large language model\w*` | 117 |
| group | human_feedback | Human-feedback mention | `human feedback\|human peer\|human instructor\|human teacher\|human rater\w*\|human evaluation\|teacher feedback\|peer feedback\|peer assessment\|supervisor feedback\|faculty feedback\|instructor feedback` | 278 |
| group | comparative_ai_human | AI-vs-human comparative study | `compar\w*\|versus\|\bvs\.?\b\|contrast\w*\|differ\w*\|against` | 33 |
| theme_dimension | agency__explicit_agency | Agency/autonomy / Explicit agency | `\bagenc\w*\|\bagentic\b\|autonom\w*\|ownership\|self[- ]?determin\w*` | 121 |
| theme_dimension | agency__self_regulation | Agency/autonomy / Self-regulation | `self[- ]?regulat\w*\|self[- ]?direct\w*\|self[- ]?monitor\w*\|metacognit\w*` | 117 |
| theme_dimension | agency__proactivity | Agency/autonomy / Proactivity | `proactiv\w*\|feedback[- ]seek\w*\|help[- ]seek\w*\|agentic engagement` | 50 |
| theme_dimension | trust__trust_reliance | Trust/acceptance / Trust/reliance | `\btrust\w*\|credib\w*\|reliab\w*\|reliance\|over[- ]?reli\w*\|skeptic\w*\|accept\w*\|confidence` | 140 |
| theme_dimension | trust__transparency | Trust/acceptance / Transparency/explainability | `explainab\w*\|transparen\w*\|interpretab\w*\|auditab\w*` | 30 |
| theme_dimension | ethics__ethical_principles | Ethics/risk / Ethical principles | `ethic\w*\|ethical\|fair\w*\|accountab\w*\|responsib\w*\|integrity\|govern\w*\|safet\w*` | 118 |
| theme_dimension | ethics__risk_bias_privacy | Ethics/risk / Bias/privacy/risk | `bias\w*\|privac\w*\|harm\w*\|misinform\w*\|hallucinat\w*\|disclosure\|surveillanc\w*` | 27 |
| theme_dimension | equity__equity_inclusion | Equity/inclusion / Equity/inclusion | `equit\w*\|inequit\w*\|inclus\w*\|divers\w*\|marginali\w*\|disadvantag\w*\|underrepresent\w*` | 109 |
| theme_dimension | equity__access_multilingual | Equity/inclusion / Access/multilingualism | `access\w*\|multilingual\w*\|global south\|digital divide\|language barrier\w*\|low[- ]resource` | 59 |
| theme_dimension | uptake__uptake_explicit | Feedback uptake / Explicit uptake | `uptake\|act(?:ing)? on feedback\|use feedback\|utili[sz]\w* feedback\|adopt\w* feedback\|take up\|feedback use` | 103 |
| theme_dimension | uptake__action_outcome | Feedback uptake / Action/enactment | `revision\w*\|implement\w*\|enact\w*\|behavio\w*r change\|behaviou\w*r change\|feedback engagement\|engagement` | 333 |
| theme_dimension | redefinition__redefinition_language | Conceptual redefinition / Redefinition language | `redefin\w*\|reconceptuali[sz]\w*\|repositon\w*\|reshape\w*\|expand\w*\|shift\w*\|emerg\w*\|new (?:concept\|construct\|form\|dimension)\|transform\w*\|hybrid\w*\|socio[- ]technical\|beyond` | 234 |
| theme_dimension | redefinition__aifl_construct | Conceptual redefinition / AI feedback literacy construct | `ai feedback literac\w*\|\baifl\b\|genai feedback literac\w*\|digital feedback literac\w*\|ai[- ]mediated feedback literac\w*\|hybrid feedback literac\w*` | 15 |

## Procedures

- Groups: AI-involved if any AI/genAI marker; Human-only if human-feedback marker and no AI marker; Unclassified otherwise.
- Themes coded as overlapping document-level indicators and subdimension indicators from title, abstract, and keywords.
- Wilson intervals and Fisher exact tests for prevalence contrasts; Benjamini-Hochberg FDR within the six-theme family.
- Adjusted logistic models: theme ~ group indicator + year + log word count + domain; scenarios include AI-only, strict GenAI, within 2025-2026, and articles only.
- Quasi-Poisson density models with log word-count offset; phi coefficients and Fisher tests for theme co-occurrence.
- Definitional sentences coded at sentence level as AI-framed, human-framed, or generic.
- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8); Dirichlet-smoothed log-odds z for distinctive lemmas.

Reproduce with `python rq3_analysis.py` from the article folder. The Word manuscript is untouched.
