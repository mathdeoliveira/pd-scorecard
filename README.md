# pd-scorecard

[![CI](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/mathdeoliveira/pd-scorecard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**An application PD model built the way a credit team needs it: validated out of time,
judged against machine learning, priced, and explained in plain language by AI that is
checked for every claim it makes.**

A probability-of-default model is only worth what it changes in the business: who gets
approved, at what price, with how much provision. This repository builds a scorecard end to
end on synthetic personal-loan data and measures exactly that, then adds an AI layer where
the market is actually using it today: turning the model's reason codes into explanations,
with a faithfulness check in front of every answer.

> 🇧🇷 **Resumo em português.** Modelo de PD de concessão (scorecard) de ponta a ponta, com
> dados **sintéticos** de empréstimo pessoal: binning monotônico com WoE/IV, regressão
> logística em pontos, calibração ancorada na tendência central, validação fora do tempo
> (Gini, KS, teste de Jeffreys, PSI), desafiantes de machine learning julgados por uma regra
> fixada antes, impacto no negócio (swap set, curva de estratégia, preço por rating) e
> explicações escritas por IA (Claude) a partir dos motivos do próprio modelo, com um
> verificador de fidelidade testado com erros plantados. Nenhum número vem de uma
> instituição real.

![strategy curve](docs/img/strategy_curve.png)

## What it does

| Question | Where | CLI |
|---|---|---|
| Which variables earn a place, and why were the others dropped? | `fit_scorecard`, decision log | `pdscore build --out out` |
| Does the model order risk out of time, better than the bureau score alone? | `validation`, paired bootstrap | `pdscore build` |
| Is the PD at the right level, grade by grade? | `calibration_table` (Jeffreys test) | `pdscore build` |
| Does machine learning beat it, by a rule fixed in advance? | `run_challengers` | `pdscore build` |
| What is it worth: approval, default rate, result, price? | `impact` | `pdscore build` |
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

Four pages on top of the same package: the model and its challengers, calibration and price by
grade, business impact with adjustable approval and economics, and one decision explained, checked
and broken on purpose. Everything runs on synthetic data generated on the fly.

| Model | Calibration and price |
|---|---|
| ![model page](docs/img/app_model.png) | ![calibration page](docs/img/app_calibration.png) |
| **Business impact** | **Explain a decision** |
| ![impact page](docs/img/app_impact.png) | ![explain page](docs/img/app_explain.png) |

## Results (synthetic data)

Full output: [`docs/results.md`](docs/results.md); selection trail:
[`docs/decisions.md`](docs/decisions.md). The study was repeated on 20 independent synthetic
datasets; medians and ranges below.

**1. The model orders risk better than the bureau score, every time.** Out-of-time Gini
0.34 (0.30 to 0.39) against 0.26 for the bureau score alone; the gain's 95% interval is
above zero on 20 of 20 datasets.

![Gini by vintage](docs/img/gini_by_vintage.png)

**2. Ordering well is not the same as being right.** The last six vintages run into a
synthetic downturn. The grade distribution barely moves (PSI 0.018), but in the seed-42 run
four of seven grades fail the Jeffreys test: the PD sits below the observed default rate,
and the break-even price of the riskiest grades comes out hundreds of basis points too low.
The synthetic data also carry the *true* PD, which shows the gap is the cycle and not noise.

![calibration by grade](docs/img/calibration_oot.png)

**3. Machine learning did not earn its complexity.** Gradient boosting, with and without
monotonic constraints, never passed the pre-registered rule (0 of 20). A plain logistic
regression on all raw features passed in 9 of 20 datasets, by about +0.013 Gini: a sign that
the information-value cut leaves a little on the table, worth revisiting before more
complex models.

**4. What it is worth (simulation).** Among booked loans, at 80% approval the default rate
of the approved goes from 8.9% (bureau ranking) to 8.1% (scorecard), median across datasets.
Holding the bureau ranking's default rate, the scorecard approves up to 88% instead of 80%.
Economics are illustrative (LGD 60%, net margin 20%).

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
- **Impact.** Strategy curve, swap set, approval at equal risk, one-period break-even rate
  and 12-month expected loss by grade.

## Synthetic data

`generate_applications` draws 72,000 personal-loan applications over 24 monthly vintages.
A latent credit quality drives bureau, registry, income and behaviour signals with noise;
the 12-month default comes from a known probability that is mostly additive, with a U-shaped
utilisation effect, one interaction and a shock no feature explains. The digital channel
grows over time and a downturn hits the last six vintages. A legacy policy (bureau cut-off
and two knock-outs) decides who is booked, and only booked loans have outcomes. Every
parameter is made up.

## Development

```bash
uv sync
uv run pytest            # 54 tests, ~98% coverage, no network
uv run ruff check . && uv run ruff format --check .
uv run mypy              # strict
uv run pre-commit install
```

## Limitations

- No reject inference: the model learns only from booked loans, as the legacy policy chose
  them.
- The PD is a 12-month application PD; no lifetime PD, LGD or EAD models.
- Economics are one-period simplifications with illustrative parameters.
- The faithfulness check is mechanical: it guarantees facts, numbers and direction, not tone
  or clarity, which still need human review.

## References

- Anderson, R. (2007). *The Credit Scoring Toolkit*. Oxford University Press.
- Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal
  Rating Systems* (Working Paper No. 14). Bank for International Settlements.
- Board of Governors of the Federal Reserve System (2026). *SR 26-2: Model Risk Management
  Guidance* (supersedes SR 11-7).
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
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods. In *Advances in Large Margin Classifiers* (pp. 61–74).
  MIT Press.
- Siddiqi, N. (2017). *Intelligent Credit Scoring* (2nd ed.). Wiley.
- Thomas, L., Crook, J., & Edelman, D. (2017). *Credit Scoring and Its Applications*
  (2nd ed.). SIAM.

## License

MIT. Synthetic data only.
