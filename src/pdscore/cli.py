"""Command line: ``pdscore build``, ``pdscore monitor``, ``pdscore explain`` and
``pdscore ai-eval``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

from pdscore.ai_eval import checker_sensitivity, evaluate, sample_cases
from pdscore.explain import decision_facts
from pdscore.faithfulness import check
from pdscore.features import catalog_markdown
from pdscore.llm import MODEL, ClaudeWriter, ReplayWriter, TemplateWriter, Writer
from pdscore.model_card import model_card
from pdscore.monitoring import monitor, monitoring_history, monitoring_markdown
from pdscore.pipeline import Study, run_study

RECORDS = Path("docs/ai/recorded")


def _writer(name: str, records: Path, record: bool) -> Writer:
    if name == "claude":
        return ClaudeWriter(record_dir=records if record else None)
    if name == "replay":
        return ReplayWriter(records)
    return TemplateWriter()


def _summary(study: Study) -> str:
    lines = ["sample   count  bad rate  mean PD   Gini [95% CI]           KS"]
    for m in study.metrics:
        lines.append(
            f"{m.sample:<7} {m.count:>6}  {m.bad_rate:7.2%}  {m.mean_pd:7.2%}   "
            f"{m.gini.estimate:.3f} [{m.gini.low:.3f}, {m.gini.high:.3f}]   {m.ks:.3f}"
        )
    g = study.gain_over_bureau
    lines.append(
        f"\nOOT Gini gain over the bureau score alone: {g.estimate:+.3f} "
        f"[{g.low:+.3f}, {g.high:+.3f}]"
    )
    lines.append(f"PSI of the grade distribution, development vs OOT: {study.psi_grade:.3f}")
    failing = study.calibration_oot.filter(~pl.col("passes"))["grade"].to_list()
    lines.append(f"Grades failing the Jeffreys test out of time: {', '.join(failing) or 'none'}")
    hl = study.hosmer_lemeshow
    lines.append(
        f"Hosmer-Lemeshow p-value: test {hl['test'].p_value:.3f}, out of time "
        f"{hl['oot'].p_value:.1e}"
    )
    for c in study.challengers:
        lines.append(
            f"Challenger {c.name}: OOT Gini {c.gini_oot:.3f}, "
            f"{'accepted' if c.accepted else 'rejected'}"
        )
    s = study.swap
    lines.append(
        f"\nAt {s.approval:.0%} approval: bad rate {s.bad_rate_old:.2%} -> {s.bad_rate_new:.2%}; "
        f"same risk reached at {study.same_risk_approval:.0%} approval (simulation)"
    )
    return "\n".join(lines)


def cmd_build(args: argparse.Namespace) -> int:
    study = run_study(n=args.n, seed=args.seed, with_challengers=not args.no_challengers)
    print(_summary(study))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        study.model.scorecard.table().write_csv(out / "scorecard.csv")
        study.calibration_oot.write_csv(out / "calibration_oot.csv")
        study.pricing_oot.write_csv(out / "pricing_oot.csv")
        study.curve.write_csv(out / "strategy_curve.csv")
        study.log.write(out / "decisions.md")
        (out / "model_card.md").write_text(model_card(study), encoding="utf-8")
        (out / "feature_catalog.md").write_text(catalog_markdown(study.features), encoding="utf-8")
        print(f"\nWrote scorecard, tables, decision log, model card and feature catalog to {out}")
    if args.mlflow:
        from pdscore.tracking import log_study

        run = log_study(study, args.mlflow)
        print(
            f"\nLogged to MLflow: run {run.run_id}, model {run.model_uri}, "
            f"{run.challenger_runs} challenger runs; serving parity max |diff| "
            f"{run.parity_max_abs_diff:.1e}"
        )
    return 0


def _month(text: str) -> date:
    try:
        year, month = (int(x) for x in text.split("-")[:2])
        return date(year, month, 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM, got {text!r}") from exc


def cmd_monitor(args: argparse.Namespace) -> int:
    study = run_study(n=args.n, seed=args.seed, with_challengers=False)
    if args.history:
        hist = monitoring_history(study)
        with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
            print(hist)
        return 0
    try:
        report = monitor(study, args.as_of)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    text = monitoring_markdown(report)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"monitoring_{args.as_of:%Y-%m}.md"
        path.write_text(text, encoding="utf-8")
        print(f"status {report.status}; wrote {path}")
    else:
        print(text)
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    study = run_study(n=args.n, seed=args.seed, with_challengers=False)
    row = study.data.filter(pl.col("application_id") == args.application_id)
    if row.height == 0:
        print(f"unknown application id: {args.application_id}", file=sys.stderr)
        return 2
    facts = decision_facts(study.model, row, cutoff_pd=args.cutoff, language=args.lang)
    result = _writer(args.writer, Path(args.records), args.record).write(facts)
    report = check(facts, result.explanation)
    print(json.dumps(result.explanation.model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(f"\nwriter: {result.source}; faithful: {report.passed}")
    for issue in report.issues:
        print(f"  - {issue.kind}: {issue.detail}")
    return 0 if report.passed else 1


def cmd_ai_eval(args: argparse.Namespace) -> int:
    study = run_study(n=args.n, seed=args.seed, with_challengers=False)
    cases = sample_cases(
        study.model,
        study.split.oot,
        per_grade=args.per_grade,
        cutoff_pd=args.cutoff,
        language=args.lang,
    )
    if args.writer == "claude" and not args.yes:
        print(
            f"This calls {MODEL} {len(cases)} times and is billed to your account. "
            "Re-run with --yes to confirm.",
            file=sys.stderr,
        )
        return 2
    report = evaluate(_writer(args.writer, Path(args.records), args.record), cases)
    print(f"writer: {report.writer}; cases: {len(report.cases)}; faithful: {report.pass_rate:.0%}")
    for kind, count in sorted(report.issue_counts().items()):
        print(f"  {kind}: {count}")
    if report.usage.input_tokens:
        print(
            f"tokens in/out: {report.usage.input_tokens}/{report.usage.output_tokens}; "
            f"estimated cost: USD {report.usage.cost_usd():.2f}"
        )
    print("\nPlanted errors caught by the faithfulness check:")
    print(checker_sensitivity(list(report.cases)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdscore", description=__doc__)
    parser.add_argument("--n", type=int, default=72_000, help="synthetic applications")
    parser.add_argument("--seed", type=int, default=42)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="fit, validate and measure impact")
    b.add_argument("--out", help="folder for the scorecard, tables and decision log")
    b.add_argument("--no-challengers", action="store_true")
    b.add_argument(
        "--mlflow",
        metavar="URI",
        help='log the run to MLflow, e.g. "sqlite:///mlflow.db" (needs the tracking extra)',
    )
    b.set_defaults(func=cmd_build)

    m = sub.add_parser("monitor", help="the monthly monitoring report of the live model")
    m.add_argument("--as-of", type=_month, default=date(2025, 1, 1), help="month, YYYY-MM")
    m.add_argument("--out", help="folder for monitoring_YYYY-MM.md")
    m.add_argument("--history", action="store_true", help="every trigger, month by month")
    m.set_defaults(func=cmd_monitor)

    for name, func, helptext in (
        ("explain", cmd_explain, "explain one decision"),
        ("ai-eval", cmd_ai_eval, "measure how faithful the explanations are"),
    ):
        p = sub.add_parser(name, help=helptext)
        if name == "explain":
            p.add_argument("application_id")
        else:
            p.add_argument("--per-grade", type=int, default=3)
            p.add_argument("--yes", action="store_true", help="confirm paid API calls")
        p.add_argument("--writer", choices=("template", "claude", "replay"), default="template")
        p.add_argument("--lang", choices=("en", "pt-BR"), default="en")
        p.add_argument("--cutoff", type=float, default=0.13, help="PD at or above which to decline")
        p.add_argument("--records", default=str(RECORDS), help="folder of recorded answers")
        p.add_argument("--record", action="store_true", help="save Claude's answers to --records")
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
