# RQ1 methods appendix

## Dictionary

| Frame | Dimension | Regex | Description |
|---|---|---|---|
| Individual cognitive-affective | Cognitive | `cognit\w*\|knowledg\w*\|aware\w*\|understand\w*\|interpret\w*\|evaluat\w*\|judg\w*\|appraisal\|perception\|comprehen\w*\|metacognit\w*` | cognition, knowledge, awareness, interpretation, evaluation, judgement, metacognition |
| Individual cognitive-affective | Affective | `affect\w*\|emotion\w*\|feeling\w*\|motivat\w*\|self[- ]?efficac\w*\|confidence\|anxi\w*\|attitude\w*\|belief\w*\|frustrat\w*` | affect, emotion, motivation, self-efficacy, confidence, attitudes, beliefs |
| Individual cognitive-affective | Individual capacity | `capacit\w*\|capabilit\w*\|competenc\w*\|\babilit\w*\|disposition\w*` | individual capacity, capability, competence, ability, disposition |
| Relational-dialogic | Dialogic | `dialog\w*\|negotiat\w*\|co[- ]construct\w*\|recipro\w*\|mutual\w*` | dialogue, negotiation, co-construction, reciprocity, mutuality |
| Relational-dialogic | Social-relational | `relational\|relationship\w*\|interpersonal\|social\w*\|socio[- ]?emotional\|sociocultural\|communit\w*\|collaborat\w*\|interact\w*\|trust` | relationships, social and sociocultural processes, interaction, collaboration, trust |
| Agentic | Explicit agency | `\bagenc\w*\|\bagentic\b\|autonom\w*\|ownership\|self[- ]?determin\w*` | agency, agentic, autonomy, ownership, self-determination |
| Agentic | Self-regulation | `self[- ]?regulat\w*\|self[- ]?monitor\w*\|metacognit\w*\|self[- ]?direct\w*` | self-regulation, self-monitoring, metacognition, self-direction |
| Agentic | Proactivity | `proactiv\w*\|feedback[- ]seek\w*\|help[- ]seek\w*\|\binitiat\w*` | proactivity, feedback seeking, help seeking, initiative |
| Socio-political | Equity/inclusion | `\bequit\w*\|\binequit\w*\|\binclus\w*\|\bdivers\w*\|\bmarginali\w*\|\bdisadvantag\w*\|\bjustice\b\|\bprivileg\w*` | equity, inclusion, diversity, marginalisation, disadvantage, justice, privilege |
| Socio-political | Power/critical | `power relation\w*\|power dynamic\w*\|power imbalance\w*\|relations? of power\|power hierarch\w*\|ideolog\w*\|critical pedagog\w*\|critical perspect\w*\|sociopolit\w*\|socio[- ]political\|hegemon\w*\|oppress\w*` | power relations, critical pedagogy, ideology, sociopolitical critique |
| Digitally mediated | AI-specific | `\bai\b\|artificial intelligence\|generative ai\|\bgenai\b\|chatgpt\|\bgpt-?4\b\|\bllms?\b\|large language model\w*\|machine learning\|automated feedback\|algorithm\w*\|chatbot\w*\|intelligent tutoring\|adaptive feedback` | AI, generative AI, ChatGPT, LLMs, automated or algorithmic feedback |
| Digitally mediated | Digital infrastructure | `digital\w*\|technolog\w*\|online\|\be[- ]?feedback\b\|computer[- ]mediated\|virtual\|platform\w*\|learning management\|\blms\b\|e[- ]?learning\|m[- ]?learning` | digital, technology-mediated, online, platform-based, e-feedback environments |

## Statistical procedures

- Wilson 95% intervals for proportions.
- `logit(frame ~ year_c)` and `logit(frame ~ year_c + log_words + C(domain))`; year_c = year - 2017; domain collapsed to education, applied linguistics, health, other combined to avoid sparse separation.
- Quasi-Poisson GLM `count ~ year_c + C(domain)` with `offset=log(word_count)` and dispersion-scaled standard errors.
- Fisher exact early-vs-recent contrasts and phi coefficients for pairwise frame co-occurrence.
- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8); topic weights summarized by era and Spearman-correlated with year.
- Dirichlet-smoothed log-odds z-scores for distinctive lemmas (alpha0=10, min_df=5) comparing <=2021 with 2025-2026.
- Benjamini-Hochberg FDR within frame, dimension, density, contrast, and co-occurrence test families.

Reproduce with `python rq1_analysis.py` from the article folder. Analysis uses the existing preprocessed core corpus; the Word manuscript is untouched.
