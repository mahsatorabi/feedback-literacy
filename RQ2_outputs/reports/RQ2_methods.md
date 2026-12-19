# RQ2 methods appendix

## Coding dictionary

| Family | Code | Label | Regex | Documents |
|---|---|---|---|---|
| construct | student_sfl | Student feedback literacy (SFL) | `student.?s? feedback literac\w*\|\bsfl\b\|student writing feedback literac\w*` | 157 |
| construct | teacher_tfl | Teacher feedback literacy (TFL) | `teacher.?s? feedback literac\w*\|\btfl\b\|teacher educator feedback literac\w*\|teacher technology[- ]enhanced feedback literac\w*` | 81 |
| construct | ai_digital_aifl | AI/digital feedback literacy (AIFL) | `ai feedback literac\w*\|\baifl\b\|genai feedback literac\w*\|digital feedback literac\w*\|llm feedback literac\w*\|technology[- ]enhanced feedback literac\w*` | 17 |
| construct | peer_pfl | Peer feedback literacy | `peer feedback literac\w*\|peer assessment literac\w*\|\bpfl\b` | 22 |
| dimension | appreciation | Appreciation/valuing | `appreciat\w*\|valu\w* feedback\|value\w* feedback\|feedback value` | 80 |
| dimension | evaluative_judgement | Evaluative judgement | `judg\w*\|evaluat\w*\|apprais\w*\|quality of feedback\|feedback quality\|self[- ]?assess\w*` | 314 |
| dimension | emotion_regulation | Emotion regulation | `emotion\w*\|affect\w*\|feeling\w*\|frustrat\w*\|anxi\w*\|enjoy\w*\|regulat\w* emotion\w*\|affective` | 236 |
| dimension | uptake_action | Uptake/action | `uptake\|act(?:ing)? on feedback\|use feedback\|utili[sz]\w* feedback\|take up\|revision\w*\|implement\w*\|action\w*` | 365 |
| dimension | self_regulation | Self-regulation/metacognition | `self[- ]?regulat\w*\|metacognit\w*\|self[- ]?monitor\w*\|self[- ]?efficac\w*` | 119 |
| dimension | relational_dialogic | Relational/dialogic | `dialog\w*\|relation\w*\|interpersonal\|sociocultural\|collaborat\w*\|\bsocial\w*\|\btrust\b` | 378 |
| dimension | agency | Agency/autonomy | `\bagenc\w*\|autonom\w*\|proactiv\w*\|ownership\|self[- ]?determin\w*` | 135 |
| dimension | ethics_trust | Ethics/trust/responsibility | `ethic\w*\|\btrust\b\|responsib\w*\|accountab\w*\|\bfair\w*\|\bbias\b` | 118 |
| dimension | socio_political | Equity/power/critical | `\bequit\w*\|\binclus\w*\|\bdivers\w*\|\bjustice\b\|power relation\w*\|sociopolit\w*\|socio[- ]political\|critical pedagog\w*` | 111 |
| dimension | digital_ai | Digital/AI mediation | `\bai\b\|genai\|chatgpt\|\bllms?\b\|large language model\w*\|digital\w*\|technolog\w*\|automated feedback\|algorithm\w*` | 263 |
| measure | self_report | Perceptual self-report | `\bquestionnaire\w*\|\bsurvey\w*\|\bscale\b\|\binstrument\w*\|\binventor\w*\|\blikert\b\|self[- ]?report\w*\|perceived\|perception\w*\|self[- ]?rat\w*` | 310 |
| measure | performance_measure | Performance/objective data | `performance task\w*\|task performance\|writing quality\|essay quality\|grading\|\bgrade\w*\|\bexam\w*\|test score\|knowledge test\|achiev\w*\|accuracy\|revision quality\|learning gain\w*\|learning outcome\w*\|competenc\w*\|rubric\|pre[- ]?test\|post[- ]?test\|pretest\|posttest` | 412 |
| measure | behavioural_measure | Behavioural/observational data | `uptake\|feedback use\|revision\w*\|help[- ]seek\w*\|feedback[- ]seek\w*\|observed\|behavio\w*r\|behaviou\w*r\|engagement\|action\w*` | 438 |
| measure | qualitative_measure | Qualitative/interview data | `interview\w*\|focus group\w*\|qualitative\|thematic analysis\|case study\|ethnograph\w*\|narrative\w*\|open[- ]?ended` | 346 |
| measure | mixed_methods | Mixed methods | `mixed[- ]?method\w*\|quantitative and qualitative\|both qualitative and quantitative` | 92 |
| measure | review_synthesis | Review/synthesis | `bibliometric\|scientometric\|systematic review\|scoping review\|literature review\|meta[- ]?analysis` | 53 |
| measure | learning_analytics | Learning analytics/traces | `learning analytic\w*\|log data\|clickstream\|digital trace\w*\|trace data\|learning management system data` | 27 |
| measure | scale_validation | Scale validation/psychometrics | `validat\w*\|reliab\w*\|factor analys\w*\|confirmatory factor\|structural equation\|\bsem\b\|psychometric\w*` | 108 |
| design | experimental | Experimental/quasi-experimental | `experiment\w*\|quasi[- ]?experiment\w*\|randomi[sz]\w*\|control group\|treatment group\|intervention\|pre[- ]?test\|post[- ]?test\|pretest\|posttest` | 148 |
| design | longitudinal | Longitudinal | `longitudinal\|cross[- ]?lagged\|three[- ]?wave\|two[- ]?wave\|four[- ]?wave\|follow[- ]?up\|time[- ]?series\|panel (?:study\|data)\|random[- ]intercept cross[- ]lagged` | 80 |
| design | cross_sectional | Cross-sectional | `cross[- ]?sectional\|cross sectional` | 17 |
| design | qualitative_design | Qualitative design | `qualitative study\|qualitative (?:case\|multiple[- ]case)\|case study\|ethnograph\w*\|interview study\|grounded theory\|phenomenolog\w*` | 95 |
| design | review_design | Review/bibliometric | `bibliometric\|scientometric\|systematic review\|scoping review\|literature review\|meta[- ]?analysis` | 53 |
| design | mixed_design | Mixed-methods design | `mixed[- ]?method\w*\|quantitative and qualitative` | 91 |
| outcome | performance_outcome | Performance/achievement outcome | `writing quality\|essay quality\|task performance\|performance task\|achiev\w*\|\bgrade\w*\|test score\|knowledge test\|accuracy\|revision quality\|learning gain\w*\|learning outcome\w*\|competenc\w*\|exam score\w*\|rubric score\w*\|proficiency` | 250 |
| outcome | behavioural_outcome | Behavioural/uptake outcome | `uptake\|feedback use\|revision\w*\|help[- ]seek\w*\|feedback[- ]seek\w*\|engagement\|behavio\w*r change\|behaviou\w*r change\|behavio\w*r outcome\|behaviou\w*r outcome` | 287 |
| outcome | perceptual_outcome | Perceptual/affective outcome | `perceiv\w*\|perception\w*\|satisfaction\|attitude\w*\|motivat\w*\|self[- ]?efficac\w*\|confidence\|enjoy\w*\|interest\|anxi\w*\|feeling\w*\|emotion\w*` | 352 |

## Procedures

- Definitional sentences: split title/abstract/keywords on sentence boundaries and semicolons; require `feedback literac` plus a definitional cue.
- Measurement, design, and outcome indicators coded as overlapping binary regex flags; primary categories assigned by priority.
- Fisher exact tests for indicator-outcome 2x2 associations; Benjamini-Hochberg FDR within each outcome family.
- Chi-square and Cramer's V for primary measurement x design/outcome crosstabulations.
- Logistic models: outcome ~ measurement/design/construct/dimension indicators + year + log word count + domain (collapsed sparse domains).
- NMF on TF-IDF of `phrase_text` (1-2 grams, min_df=4, max_df=0.6, random_state=42, K=8).
- Dirichlet-smoothed log-odds z-scores for distinctive lemmas (alpha0=10, min_df=5).

Reproduce with `python rq2_analysis.py` from the article folder. The Word manuscript is untouched.
