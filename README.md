# pd-scorecard

[![CI](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**An application PD model built the way a credit team needs it: target chosen against five
alternatives and defined in SQL, variables built from raw bureau history as of the
application date, validated out of time by vintage, tested as a GLM, judged against
LightGBM, XGBoost and CatBoost, explained with reason codes and SHAP, priced, provisioned,
backtested before and after on the portfolio metrics the market reads (FPD, Ever/Over
30-60-90, roll rates, PDD by stage), documented in a model card, tracked in MLflow,
monitored month by month against pre-set triggers, and explained in plain language by AI
that is checked for every claim it makes.**

A probability-of-default model is only worth what it changes in the business: who gets
approved, at what price, with how much provision. This repository builds a scorecard end to
end on synthetic personal-loan data and measures exactly that, then adds an AI layer where
the market is actually using it today: turning the model's reason codes into explanations,
with a faithfulness check in front of every answer.

> 🇧🇷 **Resumo em português.** Modelo de PD de concessão (scorecard) de ponta a ponta, com
> dados **sintéticos** de empréstimo pessoal: público e target escolhidos com evidência
> (ponto de não retorno do atraso, maturação, cinco definições alternativas e
> indeterminados), variáveis construídas a partir do histórico bruto de bureau e de
> consultas na data da proposta (janelas, médias, tendências e recência do atraso, em Python
> e em SQL, com teste de vazamento), binning monotônico com WoE/IV, regressão logística em
> pontos, calibração ancorada na tendência central, validação fora do tempo (Gini, KS, teste
> de Jeffreys, PSI), leitura estatística do scorecard como GLM no statsmodels (Wald, razão
> de verossimilhança, VIF, Hosmer-Lemeshow), desafiantes LightGBM, XGBoost e CatBoost com
> monotonicidade, julgados por uma regra fixada antes, SHAP comparado aos motivos do
> scorecard, target e curvas de safra também em SQL (DuckDB), model card gerado a cada
> versão, relatório mensal de monitoramento com gatilhos (PSI, CSI, indicadores precoces,
> Gini e calibração), rastreio no MLflow com teste de paridade do modelo servido, impacto no
> negócio (swap set, curva de estratégia, corte por custo contra corte no KS, preço por
> rating), métricas de carteira (FPD, Ever e Over 30/60/90 por MOB, curvas de safra, roll
> rate como cadeia de Markov), PDD por estágio no espírito da Res. CMN 4.966, backtest de
> antes e depois do modelo nesses indicadores (contra o bureau com o mesmo volume), alerta
> precoce por safra, PD calibrada contra recalibrada, expectativa para as próximas safras,
> segmentos de política explicáveis e explicações escritas por IA (Claude) a partir dos
> motivos do próprio modelo, com um verificador de fidelidade testado com erros plantados.
> Nenhum número vem de uma instituição real.
>
> **O resultado (simulação, mediana de 20 bases sintéticas):** com a mesma inadimplência da
> política de referência, o modelo aprova 88% em vez de 80% e gera 9% mais resultado; com o mesmo volume,
> corta cerca de 10% da perda. Na virada do ciclo, ele mostra que a PD ficou baixa e avisa
> até o 6º mês, não no 12º.

## The bottom line

**Same risk, more credit: in synthetic data, holding the baseline policy's default rate,
the scorecard approves 88% of the booked applicants instead of 80% and earns 9% more simulated
result. When the cycle turns, it shows the PD running low and raises the alarm by month 6,
not month 12.**

Medians across 20 synthetic datasets, out-of-time vintages, illustrative economics (LGD
60%, net margin 20%). The baseline policy ranks by the bureau score and approves 80%.

| What changes | Baseline policy | With the scorecard |
|---|---|---|
| Approval at the same default rate | 80% | 88% |
| Money lent at the same default rate | 100 | 108.6 |
| Simulated result at the same default rate | 100 | 109.3 (103.5 to 112.0) |
| Credit loss at the same approval (80%) | 100 | 90.5 (86.0 to 102.7) |
| Downturn vintages flagged before month 12 | none | 51 of 56, by month 6 |
| Declines explained with the model's own reasons | no | every one, each AI text checked |

**The problem it found.** The baseline policy is not wrong because it approves too much: it
approves the wrong people (the loans the bureau ranking keeps and the scorecard drops default
more than the ones the scorecard brings in) and it uses a PD level that does not follow the
cycle. In the downturn the riskiest grades are priced hundreds of basis points below their
risk and the provision runs short. Re-calibrated from the early read, 6 of 7 grades pass
the Jeffreys test on the last vintages; with the long-run level, or re-calibrated on matured
data, only 2 do.

![strategy curve](docs/img/strategy_curve.png)

## The model life cycle

Every step of a credit risk model, with the decision taken, the evidence behind it and the
code that does it. Numbers are medians of 20 synthetic datasets; the findings are in
[Results](#results-synthetic-data).

**1. Population and target.** Booked loans with the whole 12-month window observed; the bad
is 90+ days past due by month on book 12. Of the loans 30+ days late by month 6, 80% went on
to 90+; of those 60+ late, 92%. That makes 90 days the point where few loans come back, and
it is also the default definition of the provision and capital rules. A 6-month window
would see only half of the 12-month bads. Five alternative targets were fitted and compared,
and the loans 30-89 days late that never reach 90+ stay in as goods.
Finding 13 · `target`, `sql/target_definitions.sql`

**2. Variables.** Thirteen variables are built from raw inquiries and monthly bureau
snapshots, only with what existed before the application date: windows from 30 to 365 days,
averages, maximums, trends and recency of delinquency. The same definitions run in SQL and
are tested row by row, and a test floods the tables with records from after the decision to
prove the variables do not move. Then monotonic binning with WoE and IV; variables are
dropped for low IV, for correlation above 0.6 or for a flipped sign, and every drop is
logged with its evidence. Finding 15 · `history`, `features`, `sql/features.sql`,
[feature catalog](docs/feature_catalog.md), [decision log](docs/decisions.md)

**3. Training.** A logistic scorecard in points, against six challengers (LightGBM, XGBoost,
CatBoost, two scikit-learn boostings and a logistic on raw variables), judged by a rule
written before any of them was scored. Finding 3 · `scorecard`,
`challengers`

**4. Out-of-time validation by vintage.** The last 6 vintages are held out. The Gini is 0.34
against 0.26 for the bureau score alone, with the gain's interval above zero in 20 of 20
datasets, read vintage by vintage, plus the GLM tests (Wald, likelihood ratio, VIF).
Findings 1 and 11 · `validation`, `glm`

**5. Calibration.** Platt scaling anchored to the central tendency, tested grade by grade
with Jeffreys and by decile with Hosmer-Lemeshow. In the downturn the PD runs low; the
early read re-calibrates it before the target matures. Findings 2 and 9 · `calibration`,
`backtest`

**6. Explanation.** Reason codes from the points; SHAP of the LightGBM challenger agrees on
the main reason in 93% of the declines; AI-written text checked claim by claim. Finding 12 ·
`explain`, `explainability`, `faithfulness`

**7. Monitoring.** A monthly report (`pdscore monitor --as-of YYYY-MM`) with PSI, CSI, early
indicators of the live vintages, Gini and calibration, each against the triggers of the
model card. The early indicators flag the downturn months before the calibration tests on
matured vintages can. Finding 14 · `monitoring`

**8. Documentation and production.** A model card and a decision log generated with every
version; MLflow runs with the challengers nested and a pyfunc model that is reloaded and
scores with zero difference; CI with ruff, strict mypy and 100 tests. `model_card`,
`tracking`, `.github/workflows`

Stack: Python, Polars (pandas at the library edges), NumPy, SciPy, scikit-learn,
statsmodels, LightGBM, XGBoost, CatBoost, SQL on DuckDB, MLflow, matplotlib, Streamlit and
the Anthropic API.

## What it does

| Question | Where | CLI |
|---|---|---|
| Who enters the model, and why is the bad 90+ days within 12 months? | `target_study`, `sql/target_definitions.sql` | `examples/case_study.py` |
| Which variables come from the raw bureau history, and does any of them leak? | `build_features`, `sql/features.sql`, `feature_study` | `pdscore build --out out` |
| Which variables earn a place, and why were the others dropped? | `fit_scorecard`, decision log | `pdscore build --out out` |
| Does the model order risk out of time, better than the bureau score alone? | `validation`, paired bootstrap | `pdscore build` |
| Is the PD at the right level, grade by grade? | `calibration_table` (Jeffreys test) | `pdscore build` |
| Are the variables significant and not redundant? Does the fit hold by decile? | `glm_report`, `hosmer_lemeshow` (statsmodels) | `pdscore build` |
| Do LightGBM, XGBoost or CatBoost beat it, by a rule fixed in advance? | `run_challengers` | `pdscore build` |
| Would a boosting model give the customer the same reasons? | `compare_explanations` (TreeSHAP) | `examples/case_study.py` |
| What is it worth: approval, default rate, result, price? | `impact` | `pdscore build` |
| Where should the cut-off sit: maximum KS or lowest cost of error? | `cutoff_comparison` | `examples/case_study.py` |
| How do the vintages run: FPD, Ever/Over 30-60-90 by month on book? | `performance` | `examples/case_study.py` |
| Where do late loans go next month, and what does that project? | `roll_rate_matrix`, `project` | `examples/case_study.py` |
| How much provision (PDD) by stage, and what does a miscalibrated PD do to it? | `provisions` | `examples/case_study.py` |
| How would the vintages have run with the model in production? | `backtest.before_after` | `examples/case_study.py` |
| Would the early indicators have warned before the target matured? | `early_warning` | `examples/case_study.py` |
| Calibrated or re-calibrated PD: which level, for which use? | `pd_versions`, `recalibrate` | `examples/case_study.py` |
| What should the next vintages show, and when to raise the alarm? | `expectation_table` | `examples/case_study.py` |
| What does the monthly monitoring report say, and which trigger fired? | `monitor`, `monitoring_history` | `pdscore monitor --as-of 2025-01` |
| How does the score become readable policy rules? | `policy.fit_policy_tree` | `examples/case_study.py` |
| Do the conclusions hold on other datasets? | `stability` | `examples/case_study.py` |
| Why was this applicant declined, in words they can read? | `decision_facts` + writers | `pdscore explain APP-000042` |
| Can the AI's explanations be trusted? | `faithfulness`, `ai_eval` | `pdscore ai-eval` |
| How is the target built from raw tables? | `sql/modeling_table.sql`, `sql/vintage_curves.sql` (DuckDB) | `examples/case_study.py` |
| What does Risk, Policy or audit read about this version? | `model_card` | `pdscore build --out out` |
| Where are the runs, metrics and the served model? | `tracking.log_study` (MLflow) | `pdscore build --mlflow sqlite:///mlflow.db` |

## Quick start

```bash
git clone https://github.com/mathdeoliveira/pd-scorecard
cd pd-scorecard
uv sync                                     # or: pip install -e ".[plots,ai,sql,tracking]"

uv run pdscore build --out out              # fit, validate, challengers, impact, model card
uv run pdscore build --mlflow sqlite:///mlflow.db   # same, logged to MLflow
uv run pdscore monitor --as-of 2025-01      # the monthly monitoring report of that month
uv run pdscore monitor --history            # every trigger, month by month from go-live
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse runs and the logged model
uv run pdscore explain APP-000042 --lang pt-BR
uv run pdscore ai-eval                      # faithfulness of the template writer
uv run python examples/case_study.py        # rebuilds docs/ (about 10 minutes)
uv run streamlit run app/streamlit_app.py   # web interface (pip: install -e ".[app]")
```

From Python:

```python
from pdscore import run_study, decision_facts, check
from pdscore.llm import TemplateWriter

study = run_study(seed=42)
print(study.metrics, study.gain_over_bureau)
print(study.calibration_oot)
row = study.split.oot.head(1)
facts = decision_facts(study.model, row, language="en")
answer = TemplateWriter().write(facts)
print(answer.explanation, check(facts, answer.explanation).passed)
```

## Web interface

Six pages on top of the same package: the model, its challengers, SHAP and the GLM tests,
calibration and price by grade, portfolio monitoring and provisions, the backtest before and
after with the outlook for the next vintages, business impact with adjustable approval and
economics and the policy segments, and one decision explained, checked and broken on
purpose. Everything runs on
synthetic data generated on the fly.

| Model | Calibration and price |
|---|---|
| ![model page](docs/img/app_model.png) | ![calibration page](docs/img/app_calibration.png) |
| **Portfolio and provisions** | **Business impact** |
| ![portfolio page](docs/img/app_portfolio.png) | ![impact page](docs/img/app_impact.png) |
| **Backtest and outlook** | **Explain a decision** |
| ![backtest page](docs/img/app_backtest.png) | ![explain page](docs/img/app_explain.png) |

## Results (synthetic data)

Full output: [`docs/results.md`](docs/results.md); selection trail:
[`docs/decisions.md`](docs/decisions.md). The study was repeated on 20 independent synthetic
datasets; medians and ranges below.

**1. The model orders risk better than the bureau score, every time.** Out-of-time Gini
0.34 (0.31 to 0.38) against 0.26 for the bureau score alone; the gain's 95% interval is
above zero on 20 of 20 datasets.

![Gini by vintage](docs/img/gini_by_vintage.png)

**2. Ordering well is not the same as being right.** The last six vintages run into a
synthetic downturn. The grade distribution barely moves (PSI 0.005 in the seed-42 run), but
three of seven grades fail the Jeffreys test (median; 2 to 5): the PD sits below the observed
default rate, and the break-even price of the riskiest grades comes out hundreds of basis
points too low. The synthetic data also carry the *true* PD, which shows the gap is the cycle
and not noise.

![calibration by grade](docs/img/calibration_oot.png)

**3. Machine learning did not earn its complexity, even with the libraries lenders use.**
Six challengers saw all 15 candidate variables. With monotonic constraints, XGBoost passed
the pre-registered rule in 0 of 20 datasets, LightGBM in 1 and CatBoost in 4; scikit-learn's
histogram boosting never did. A plain logistic regression on all raw features passed in 13
of 20, by about +0.015 Gini: a sign that the information-value cut leaves a little on the
table (it drops housing, for example), worth revisiting before more complex models.

**4. What it is worth (simulation).** Among booked loans, at 80% approval the default rate
of the approved goes from 8.8% (bureau ranking) to 8.1% (scorecard), median across datasets.
Holding the bureau ranking's default rate, the scorecard approves up to 88% instead of 80%.
Putting the cut-off where KS peaks approves only 59% and gives up 23% of the simulated
result against the cut-off that prices each error (median; 14% to 34%). Economics are
illustrative (LGD 60%, net margin 20%).

**5. The portfolio shows the downturn before the target does.** Every booked loan carries
its delinquency bucket at each of its first 12 month ends. In the seed-42 run the
out-of-time vintages run +0.7 p.p. on FPD30 and +1.1 p.p. on Ever30 at MOB 3, months before
Ever90 at MOB 12 (+2.2 p.p.) can be read. Over90 at MOB 12 sits below Ever90 because some
loans cure. Roll rates estimated on the development vintages, used as a Markov chain,
project Over90 at MOB 12 from the MOB-3 bucket mix within half a point in development but
under-project the downturn (8.0% against 8.8% observed): a stable roll is exactly what a
downturn breaks.

![roll rates](docs/img/roll_rates.png)

**6. Provisions (PDD) by stage.** On the loans open at the last month end, staged in the
spirit of IFRS 9 and CMN Resolution 4,966 (stage 2 from 31 days past due, stage 3 above
90), the provision is 8.1% of the balance and covers the 90+ balance 2.2 times (medians).
Stage 1 uses the model's 12-month PD; with the true PD, the seed-42 stage-1 provision would
be higher by 4.7% of the total: the calibration gap of finding 2 becomes under-provisioning.

**7. Before and after, on the same vintages.** The booked portfolio replayed as if the
model had been in production, declining grades F and G (PD of 13% or more). Out of time,
Ever90 at MOB 12 goes from 10.4% (booked) to 8.2% with the model, against 8.9% for the
bureau tightened to the same volume (medians); FPD30, Ever30 and Over90 move the same way,
and the PDD of the open loans falls from 7.2% to 5.7% of the balance. The bureau comparison
matters: most of the drop from the booked portfolio is what any tightening buys; the gap to
the bureau is what the model adds. Only booked loans have outcomes, so the backtest can
remove loans but never add the ones the old policy declined. At these illustrative
economics the tighter policy gives up about 5% of the simulated result (the bureau, 6%):
loans up to 25% PD still pay, so the cut is a risk-appetite choice, not a profit one.

![before and after](docs/img/before_after.png)

**8. The early indicators would have warned months ahead.** Each out-of-time vintage gets
an expected rate: the development rate card by grade, weighted by its grade mix, with a 95%
band for its volume. Across the 20 datasets, 51 of the 56 vintages whose Ever90 at MOB 12
ended above the band had already breached on FPD30 or Ever30, at MOB 6 at the latest; 4 of
the 120 vintages raised a false alarm.

![early warning](docs/img/early_warning.png)

**9. Re-calibrate from the early read, not only from matured data.** Following Baranwal's
(2026) distinction, the scorecard keeps its variables, points and slope; only the intercept
moves. Re-calibrating on the last 12 matured vintages barely moves the level: the matured
window lags the cycle by a year. Moving it by the Ever30-at-MOB-3 ratio (observed over
expected, 1.32x median) lifts the grades passing the Jeffreys test on the last three
vintages from 2 to 6 of 7 (medians). The long-run PD stays the right one for price and
capital; the moved level is for provisions and monitoring. The outlook table gives the next
vintages' expected FPD, Ever and Over rates, the alert level for one month of volume and the
level the early read implies.

**10. From score to decision, rule by rule.** A shallow tree over the PD and three policy
variables kept outside the model, in the spirit of Gebara's (2026) WOE policy tree. The
minimums are my own illustrative choice: each split needs a minimum share, 30 bads and 30
goods per side, a minimum WOE gap and risk moving the declared way. It turns the PD into seven readable bands with an approve, review
or decline decision, monitored by vintage (PSI of the segment mix 0.016 at most). The policy
variables did not separate risk once the PD was known, so the tree added no rule for them:
no overlay without evidence.

**11. The statistics behind the points hold, until the cycle turns.** Refitted without the
penalty as a binomial GLM, every scorecard variable is significant in all 20 datasets (the
largest p-value is 0.0024 in the median dataset and 0.048 at worst) and no VIF passes 1.3.
In the seed-42 run the L2 penalty moves no coefficient by more than 0.03. The Hosmer-Lemeshow
test by PD decile passes on the test sample in 20 of 20 datasets and fails out of time in
20 of 20: the same downturn the Jeffreys test sees grade by grade.

**12. A boosting model would give the customer almost the same reasons.** On the
out-of-time declines, the scorecard's main reason is among the top 3 SHAP drivers of the
monotonic LightGBM in 93% of cases (81% to 97%), and the top 3 reasons overlap by 72%
(medians). Where they differ, LightGBM spreads weight over variables the scorecard dropped,
such as housing (low IV) and the registry past-due ratio (correlated with credit history).
Explaining a boosting model was not the obstacle here; its gain was.

![SHAP against points](docs/img/explanations.png)

**13. The target is a decision, and it has evidence.** Of the loans 30+ days late by month
on book 6, 80% (78% to 82%) went on to 90+ by month 12; of those 60+ late, 92%. A 6-month
window would have seen 50% of the 12-month bads, a 9-month one 81%. Refitted on each
of five alternative targets, the scorecard ranks the chosen one about as well (out-of-time
Gini 0.340 fitted on 90+ by month 12, 0.340 on 30+, 0.333 on 90+ by month 6, medians): the
Gini does not choose the target, the cure rates and the window do. Indeterminates (30-89
days, never 90+) are 3.5% of development. Dropping them would flatter the Gini by 0.013 on
a sample without them and push the mean PD 5% above the observed rate of the population the
model scores, so they stay in as goods. Synthetic caveat: the timing of default and the
cures are assumptions of the generator.

**14. The monthly report sees the downturn ten months before the calibration tests.** Run
month by month from go-live, using only what was known at each month end, the early
indicators (FPD30 and Ever30 at month 3) first flag a review 6 months after go-live (4 to
8), in 19 of 20 datasets; in 11 of them they reach act, two vintages in a row above the
band, also by month 6 (5 to 8). The Jeffreys and Hosmer-Lemeshow tests on matured vintages
first flag at month 16 (14 to 17), and in one dataset never. The grade-mix PSI stays green
in every month of all 20 datasets: the applicants look the same, they just pay worse, so a
monitor built on PSI alone would miss this downturn. Where the scorecard keeps the sales
channel (7 of 20 datasets), its CSI is in review every month, because the digital share
grows over time: a real shift in the population, caught.
Example reports: [2025-01](docs/monitoring/monitoring_2025-01.md) and
[2025-12](docs/monitoring/monitoring_2025-12.md).

**15. Variables from the raw history: a small gain, and a large lesson.** Built from raw
inquiries and monthly bureau snapshots, the history rebuilds `inquiries_90d` and
`revolving_utilization` (to the fourth decimal) in 20 of 20 datasets. The scorecard refitted
with the 13 new variables (v2) keeps 2 to 4 of them, such as balance growth over 6 months,
inquiries in the last 30 days and months since the last late month, and adds 0.010 of out-
of-time Gini (-0.005 to +0.023; 0.347 against 0.340). It passes the rule in 7 of 20
datasets, and at 80% approval the default rate moves from 8.1% to 8.0%: a candidate for the
next redevelopment, not a reason to redevelop now. The same variables built from the whole
table, without the date filter, reach a test Gini of 0.916 against 0.352. Scored on what
production sees, that model falls to 0.222 out of time, below the scorecard in production,
with a mean PD at 24% of the observed rate. The IV review above 0.5 flags 8 to 10 of its
variables: the check exists for exactly this. Synthetic caveat: how much the history reveals
is a parameter of the generator. Every variable is described in the [feature
catalog](docs/feature_catalog.md).

Every number above also goes into the [model card](docs/model_card.md), regenerated with
each version, and into the MLflow run when the build is logged.

## AI-written explanations, under control

Banks and fintechs keep the decision in a governed, explainable model and use generative AI
around it: drafting documents, summarising files, explaining decisions. Regulators expect
the reasons in an adverse-action notice to be specific and to reflect the factors the model
actually used (CFPB, 2022; 2023). This repository follows that split:

1. **The scorecard produces the reasons.** For each feature, the points the applicant lost
   against the best bin; the largest losses are the principal reasons, in order
   (`decision_facts`).
2. **A writer turns them into text**, in English or Brazilian Portuguese, in a fixed
   structure:
   - `TemplateWriter`: deterministic, no network; the default everywhere.
   - `ClaudeWriter`: Claude through the Anthropic API with structured outputs. It receives
     only the facts above, never the raw data, and cannot change the decision.
   - `ReplayWriter`: replays answers recorded by `ClaudeWriter`, so a recorded run can be re-checked offline at no cost (no recorded run is published yet).
3. **Every answer is checked** (`faithfulness.check`): decision, unknown factors, wrong
   direction, missing or reordered reasons, numbers not in the facts, and personal
   characteristics a credit explanation must not cite.
4. **The check is tested with planted errors** (`ai_eval.checker_sensitivity`): faithful
   explanations are broken on purpose in seven ways and the check must flag each one. It
   catches all of them; the first version did not catch an invented percentage, and this
   test is what found it.

To run the Claude writer you need credentials (`ant auth login`, or set `ANTHROPIC_API_KEY`).
Calls are billed to your account; `pdscore ai-eval --writer claude` asks for `--yes`
before running and prints the token count and estimated cost.

```bash
uv run pdscore ai-eval --writer claude --lang pt-BR --record --yes   # records to docs/ai/recorded
uv run pdscore ai-eval --writer replay --lang pt-BR                  # re-checks offline, no cost
```

## How it works

- **Target.** Ever 90+ days past due by month on book 12, on booked loans with the whole
  window observed. Five alternatives (ever 30+ and 60+ by MOB 12, ever 90+ by MOB 6 and 9,
  over 90+ at MOB 12) are each fitted with the same scorecard and compared out of time;
  loans 30-89 days late that never reach 90+ (indeterminates) are kept as goods, and the
  study refits without them to show what dropping them would do.
- **Feature engineering.** Raw tables: inquiries with their dates and monthly bureau
  snapshots (revolving limit and balance, worst delinquency bucket across tradelines). An
  inquiry counts only if it happened strictly before the application date, so the lender's
  own inquiry is out; a snapshot counts only if its month ended before the application
  month. From them: inquiries in 30, 180 and 365 days and the share made in the last 90;
  utilization averaged over 3 and 12 months, its maximum and its trend (months 1-3 against
  4-6); balance growth over 6 months; worst delinquency in 3 and 12 months, months since the
  last late month and how many. The rebuilt `inquiries_90d` and `revolving_utilization`
  must match the application table. A scorecard v2 on the 15 application variables plus
  these 13 goes through the same selection and is judged by the challengers' rule. The
  leakage check builds the same variables from the whole table and runs the same pipeline.
- **Binning.** Numeric features start from 20 quantile bins; adjacent bins merge until the
  bad rate is monotonic and every bin holds 5% of the sample. Missing values get their own
  bin. WoE is `ln(%goods / %bads)` with light smoothing.
- **Selection.** IV of at least 0.02 (debt-to-income is kept by policy if it falls below the cut, and the override is logged);
  WoE correlation above 0.6 drops the weaker variable; any variable whose coefficient flips
  sign is dropped and the model refitted.
- **Scaling.** 600 points at odds of 50:1, 20 points to double the odds.
- **Calibration.** Platt scaling on the test sample, then the intercept is anchored so the
  average PD equals the average of the development vintages' default rates.
- **Validation.** Gini with bootstrap intervals, paired bootstrap for gains, KS, Brier,
  log-loss, Jeffreys test by grade (ECB, 2019), PSI, Gini by vintage.
- **Statistical tests.** The scorecard refitted as an unpenalized binomial GLM
  (statsmodels) on the same WoE columns: Wald tests, 95% intervals, a likelihood-ratio test
  for dropping each variable, VIF, McFadden pseudo R2. Hosmer-Lemeshow by PD decile on the
  test sample and out of time, next to the Jeffreys test by grade.
- **Challengers.** Logistic regression on all raw features; gradient boosting from
  scikit-learn (histogram, with and without monotonic constraints), LightGBM, XGBoost and
  CatBoost, the three with monotonic constraints taken from the binning. Every challenger
  sees all 15 candidate variables, stops early on a slice of train only, and is
  recalibrated the same way as the champion. The acceptance rule is written to the decision
  log before any challenger is scored.
- **Monitoring.** The model goes live at the first out-of-time vintage. For each month the
  report reads only what was known at that month end: PSI of the grade mix and CSI of each
  variable on the month's applicants (bins from development), FPD30, Ever30 at MOB 3 and 6
  and Ever90 at MOB 12 of every readable live vintage against the rate card's expected level
  and a 95% band, Gini on the three latest readable vintages (counted in the trigger only
  with 100 events or more), and Jeffreys and Hosmer-Lemeshow once a live vintage reaches
  MOB 12. Each check ends in ok, review or act, at the levels of the model card.
- **SHAP against reason codes.** TreeSHAP values of the monotonic LightGBM (computed by
  LightGBM, checked to add up to the log-odds) against the scorecard's points in log-odds:
  global importance by variable and, for each out-of-time decline, whether the two models
  give the same top reasons.
- **Target in SQL.** The modeling table (`bad_12m`, `mob_bad`, `fpd30`, sample flag) and the
  vintage curves rebuilt from an `applications` table and a monthly `performance` table with
  CTEs and window functions, on DuckDB; tests check they match the Python pipeline row by
  row.
- **Model card.** `model_card` writes one document per version from the study: intended use,
  data and target, variables with their tests, performance, calibration, challengers,
  explainability, limitations, monitoring triggers and sign-off (Mitchell et al., 2019).
- **Tracking.** `log_study` logs one MLflow run per study (parameters, metrics by sample,
  scorecard table, decision log, model card), one nested run per challenger, and the model
  as a pyfunc logged as code. The model is then loaded back from the tracking store and
  scored again: the serving parity is measured, not assumed.
- **Impact.** Strategy curve, swap set, approval at equal risk, cut-off at maximum KS against
  the cut-off with the best simulated result, one-period break-even rate and 12-month
  expected loss by grade.
- **Performance.** Monthly buckets (current, 1-30, 31-60, 61-90, 90+ days past due) for the
  first 12 months on book. Ever X at MOB k: ever more than X days late up to month k. Over X
  at MOB k: more than X days late at the end of month k. FPD30: first installment still
  unpaid at 31+ days. Vintage report and curves by month on book.
- **Roll rates.** Month-to-month transition matrix between buckets; multiplied by itself
  *n* times it gives the bucket mix *n* months ahead, and with 90+ made absorbing it gives
  the chance of reaching 90+
  from any bucket. Backtested out of time.
- **Provisions.** Stage 1 (up to 30 days): 12-month PD from the model. Stage 2 (31 to 90):
  lifetime PD from the roll rates over the loan's remaining term. Stage 3 (above 90): PD 1.
  Expected loss = PD x LGD x outstanding principal of a Price loan.
- **Backtest.** Three scenarios on the booked loans: as booked, without the grades the new
  policy declines, and the bureau score cut to keep the same volume. Every indicator and
  the PDD by window (development, out of time) and by vintage.
- **Early warning and outlook.** Rate card by grade on the development vintages; the
  expected rate of a vintage is the card weighted by its grade mix; the alert level is the
  95% normal-approximation band for its volume.
- **Re-calibration.** `recalibrate` shifts only the intercept so the mean PD on a window
  equals a target (the matured default rate, or the mean PD times the early-read ratio).
  Changing variables or coefficients is a redevelopment, not a re-calibration.
- **Policy segments.** Recursive splits on quantile cuts, accepted only if each side keeps
  5% of the loans, 30 bads and 30 goods, the WOE gap is at least 0.25 and the bad rate moves
  in the declared direction; the best accepted split by information value wins. Each leaf
  is a readable rule with a decision set by appetite thresholds; PSI and observed against
  expected by segment and vintage.

## Synthetic data

`generate_applications` draws 72,000 personal-loan applications over 24 monthly vintages,
with each booked loan's delinquency bucket at its first 12 month ends.
A latent credit quality drives bureau, registry, income and behaviour signals with noise;
the 12-month default comes from a known probability that is mostly additive, with a U-shaped
utilisation effect, one interaction and a shock no feature explains. The digital channel
grows over time and a downturn hits the last six vintages. A legacy policy (bureau cut-off
and two knock-outs) decides who is booked, and only booked loans have outcomes. Every
parameter is made up.

`generate_history` draws the raw bureau history of the same applicants: dated inquiries
from 12 months before the application to 2 months after, and monthly bureau snapshots over
the same span. The 90 days before the application add up to `inquiries_90d` and the month
before holds `revolving_utilization`. Part of the default shock that no application
variable explains moves the history, each time with its own noise: utilization climbs,
inquiries bunch up in the last 90 days, delinquency shows up on other tradelines. The rows
after the application reflect the outcome, which is what makes them a leak.

## Development

```bash
uv sync
uv run pytest            # 100 tests, ~98% coverage, no network
uv run ruff check . && uv run ruff format --check .
uv run mypy              # strict
uv run pre-commit install
```

## Limitations

- No reject inference: the model learns only from booked loans, as the legacy policy chose
  them.
- The PD is a 12-month application PD. The lifetime PD of stage 2 comes from roll rates,
  not from a term-structure model; LGD and EAD are not modelled.
- Provisions are simplified: no discounting, no forward-looking scenarios, no regulatory
  minimums for stage 3, no write-offs or renegotiations. The staging uses days past due only.
- The monthly delinquency paths are synthetic; they are tied to the 12-month target (ever 90
  is the default flag) but the roll rates themselves are made-up dynamics.
- Economics are one-period simplifications with illustrative parameters.
- The backtest can only remove booked loans; what the declined applicants would have done
  needs reject inference or a controlled test. Development vintages are in-sample.
- The early-read re-calibration assumes the Ever30-at-MOB-3 ratio carries to the 12-month
  target. In these synthetic data it does; in a real portfolio, check it vintage by vintage.
- The target study runs on the generator's assumptions: when loans default, how they roll
  and how many cure are made up. It shows how the definition is chosen; on a real portfolio
  these tables decide it.
- The raw history covers one bureau's inquiries and monthly snapshots. There is no account
  or transaction data (bank statements, Open Finance), and how much the history reveals
  about the hidden risk is a parameter of the generator.
- The synthetic data stop booking at the last vintage, so in the later monitoring months
  the stability checks reuse the last month with applications.
- The SHAP comparison covers one challenger (LightGBM). SHAP explains the model, not the
  world: with correlated variables it splits the credit between them, so it is read as a
  ranking of reasons, not as causal effects.
- Tracking runs on a local MLflow store. There is no orchestration (Airflow or similar) and
  no Spark: the data fit in memory, and the SQL runs on DuckDB.
- The faithfulness check is mechanical: it guarantees facts, numbers and direction, not tone
  or clarity, which still need human review.

## References

- Anderson, R. (2007). *The Credit Scoring Toolkit*. Oxford University Press.
- Baranwal, S. K. (2026, January 6). "Calibrated PD" vs. "Re-calibrated PD": Understanding
  the distinction. *Medium*.
- Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal
  Rating Systems* (Working Paper No. 14). Bank for International Settlements.
- Board of Governors of the Federal Reserve System (2026). *SR 26-2: Model Risk Management
  Guidance* (supersedes SR 11-7).
- Banco Central do Brasil (2021). *Resolução CMN nº 4.966, de 25 de novembro de 2021*.
- Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval estimation for a binomial
  proportion. *Statistical Science*, 16(2), 101–133.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In
  *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and
  Data Mining* (pp. 785–794).
- Consumer Financial Protection Bureau (2022). *Circular 2022-03: Adverse action
  notification requirements in connection with credit decisions based on complex
  algorithms*.
- Consumer Financial Protection Bureau (2023). *Circular 2023-03: Adverse action
  notification requirements and the proper use of the CFPB's sample forms provided in
  Regulation B*.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- European Central Bank (2019). *Instructions for reporting the validation results of
  internal models: IRB Pillar I models for credit risk*.
- Gebara, F. (2026, May 24). Do score à decisão: como criar políticas de crédito
  explicáveis. *Medium*.
- Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied Logistic Regression*
  (3rd ed.). Wiley.
- IFRS Foundation (2014). *IFRS 9 Financial Instruments*. International Accounting
  Standards Board.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).
  LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural
  Information Processing Systems 30*.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R.,
  Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global
  understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. In *Advances in Neural Information Processing Systems 30*.
- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer,
  E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. In *Proceedings of
  the Conference on Fairness, Accountability, and Transparency* (pp. 220–229).
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods. In *Advances in Large Margin Classifiers* (pp. 61–74).
  MIT Press.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost:
  Unbiased boosting with categorical features. In *Advances in Neural Information
  Processing Systems 31*.
- Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling
  with Python. In *Proceedings of the 9th Python in Science Conference* (pp. 92–96).
- Siddiqi, N. (2017). *Intelligent Credit Scoring* (2nd ed.). Wiley.
- Thomas, L., Crook, J., & Edelman, D. (2017). *Credit Scoring and Its Applications*
  (2nd ed.). SIAM.

## License

MIT. Synthetic data only.
