# pd-scorecard

[![CI](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**An application PD model built the way a credit team needs it: validated out of time,
judged against machine learning, priced, provisioned, backtested before and after on the
portfolio metrics the market reads (FPD, Ever/Over 30-60-90, roll rates, PDD by stage), with
an outlook for the next vintages, and explained in plain language by AI that is checked for
every claim it makes.**

A probability-of-default model is only worth what it changes in the business: who gets
approved, at what price, with how much provision. This repository builds a scorecard end to
end on synthetic personal-loan data and measures exactly that, then adds an AI layer where
the market is actually using it today: turning the model's reason codes into explanations,
with a faithfulness check in front of every answer.

> 🇧🇷 **Resumo em português.** Modelo de PD de concessão (scorecard) de ponta a ponta, com
> dados **sintéticos** de empréstimo pessoal: binning monotônico com WoE/IV, regressão
> logística em pontos, calibração ancorada na tendência central, validação fora do tempo
> (Gini, KS, teste de Jeffreys, PSI), desafiantes de machine learning julgados por uma regra
> fixada antes, impacto no negócio (swap set, curva de estratégia, corte por custo contra
> corte no KS, preço por rating), métricas de carteira (FPD, Ever e Over 30/60/90 por MOB,
> curvas de safra, roll rate como cadeia de Markov), PDD por estágio no espírito da
> Res. CMN 4.966, backtest de antes e depois do modelo nesses indicadores (contra o bureau
> com o mesmo volume), alerta precoce por safra, PD calibrada contra recalibrada, expectativa
> para as próximas safras, segmentos de política explicáveis e
> explicações escritas por IA (Claude) a partir dos motivos do próprio modelo, com um
> verificador de fidelidade testado com erros plantados. Nenhum número vem de uma
> instituição real.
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

## What it does

| Question | Where | CLI |
|---|---|---|
| Which variables earn a place, and why were the others dropped? | `fit_scorecard`, decision log | `pdscore build --out out` |
| Does the model order risk out of time, better than the bureau score alone? | `validation`, paired bootstrap | `pdscore build` |
| Is the PD at the right level, grade by grade? | `calibration_table` (Jeffreys test) | `pdscore build` |
| Does machine learning beat it, by a rule fixed in advance? | `run_challengers` | `pdscore build` |
| What is it worth: approval, default rate, result, price? | `impact` | `pdscore build` |
| Where should the cut-off sit: maximum KS or lowest cost of error? | `cutoff_comparison` | `examples/case_study.py` |
| How do the vintages run: FPD, Ever/Over 30-60-90 by month on book? | `performance` | `examples/case_study.py` |
| Where do late loans go next month, and what does that project? | `roll_rate_matrix`, `project` | `examples/case_study.py` |
| How much provision (PDD) by stage, and what does a miscalibrated PD do to it? | `provisions` | `examples/case_study.py` |
| How would the vintages have run with the model in production? | `backtest.before_after` | `examples/case_study.py` |
| Would the early indicators have warned before the target matured? | `early_warning` | `examples/case_study.py` |
| Calibrated or re-calibrated PD: which level, for which use? | `pd_versions`, `recalibrate` | `examples/case_study.py` |
| What should the next vintages show, and when to raise the alarm? | `expectation_table` | `examples/case_study.py` |
| How does the score become readable policy rules? | `policy.fit_policy_tree` | `examples/case_study.py` |
| Do the conclusions hold on other datasets? | `stability` | `examples/case_study.py` |
| Why was this applicant declined, in words they can read? | `decision_facts` + writers | `pdscore explain APP-000042` |
| Can the AI's explanations be trusted? | `faithfulness`, `ai_eval` | `pdscore ai-eval` |

## Quick start

```bash
git clone https://github.com/mathdeoliveira/pd-scorecard
cd pd-scorecard
uv sync                                     # or: pip install -e ".[plots,ai]"

uv run pdscore build --out out              # fit, validate, challengers, impact
uv run pdscore explain APP-000042 --lang pt-BR
uv run pdscore ai-eval                      # faithfulness of the template writer
uv run python examples/case_study.py        # rebuilds docs/ (about 2 minutes)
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

Six pages on top of the same package: the model and its challengers, calibration and price by
grade, portfolio monitoring and provisions, the backtest before and after with the outlook
for the next vintages, business impact with adjustable approval and economics and the policy
segments, and one decision explained, checked and broken on purpose. Everything runs on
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

**3. Machine learning did not earn its complexity.** Gradient boosting, with and without
monotonic constraints, never passed the pre-registered rule (0 of 20). A plain logistic
regression on all raw features passed in 13 of 20 datasets, by about +0.015 Gini: a sign that
the information-value cut leaves a little on the table, worth revisiting before more
complex models.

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
- **Challengers.** Logistic regression on raw features and histogram gradient boosting
  (with and without monotonic constraints), recalibrated the same way. The acceptance rule
  is written to the decision log before any challenger is scored.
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

## Development

```bash
uv sync
uv run pytest            # 75 tests, ~98% coverage, no network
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
- IFRS Foundation (2014). *IFRS 9 Financial Instruments*. International Accounting
  Standards Board.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods. In *Advances in Large Margin Classifiers* (pp. 61–74).
  MIT Press.
- Siddiqi, N. (2017). *Intelligent Credit Scoring* (2nd ed.). Wiley.
- Thomas, L., Crook, J., & Edelman, D. (2017). *Credit Scoring and Its Applications*
  (2nd ed.). SIAM.

## License

MIT. Synthetic data only.
