from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest

from pdscore import PDModel, Split
from pdscore.ai_eval import checker_sensitivity, evaluate, sample_cases
from pdscore.cli import main
from pdscore.explain import (
    DecisionFacts,
    StatedFactor,
    WrittenExplanation,
    decision_facts,
    format_value,
    template_explanation,
)
from pdscore.faithfulness import check, numbers_in
from pdscore.llm import (
    MODEL,
    ClaudeWriter,
    ExplanationError,
    ReplayWriter,
    TemplateWriter,
    Usage,
    WriterResult,
)


@pytest.fixture(scope="module")
def facts(model: PDModel, split: Split) -> DecisionFacts:
    cases = sample_cases(model, split.oot, per_grade=1)
    return next(c for c in cases if c.decision == "decline" and len(c.reasons) >= 2)


def test_reasons_follow_points_lost(model: PDModel, split: Split) -> None:
    for f in sample_cases(model, split.oot, per_grade=2):
        gaps = [r.points_below_best for r in f.reasons]
        assert gaps == sorted(gaps, reverse=True)
        assert all(g > 0 for g in gaps)
        assert len(f.reasons) <= 4
        assert all(s.effect == "decreases_risk" for s in f.strengths)
        assert not {r.feature for r in f.reasons} & {s.feature for s in f.strengths}
        row = split.oot.filter(pl.col("application_id") == f.application_id)
        assert f.score == int(model.scorecard.score(row)[0])


def test_decision_facts_needs_one_row(model: PDModel, split: Split) -> None:
    with pytest.raises(ValueError):
        decision_facts(model, split.oot.head(2))


def test_format_value() -> None:
    assert format_value("debt_to_income", 0.345, "en") == "34%"
    assert format_value("months_at_job", 8.0, "pt-BR") == "8 meses"
    assert format_value("employment", "self_employed", "pt-BR") == "autônomo"
    assert format_value("employment", "self_employed", "en") == "self employed"
    assert format_value("monthly_income", 4500.0, "pt-BR") == "R$ 4.500"
    assert format_value("bureau_score", None, "en") == "not available"
    assert format_value("bureau_score", 612, "en") == "612"


@pytest.mark.parametrize("language", ["en", "pt-BR"])
def test_template_is_faithful(model: PDModel, split: Split, language: str) -> None:
    cases = sample_cases(model, split.oot, per_grade=2, language=language)  # type: ignore[arg-type]
    report = evaluate(TemplateWriter(), cases)
    assert report.pass_rate == 1.0
    assert report.issue_counts() == {}


@pytest.mark.parametrize("language", ["en", "pt-BR"])
def test_checker_catches_every_planted_error(model: PDModel, split: Split, language: str) -> None:
    cases = sample_cases(model, split.oot, per_grade=2, language=language)  # type: ignore[arg-type]
    table = checker_sensitivity(list(evaluate(TemplateWriter(), cases).cases))
    assert table["planted"].min() > 0  # type: ignore[operator]
    assert table["detection_rate"].to_list() == [1.0] * table.height


def test_number_parsing_and_rounding(facts: DecisionFacts) -> None:
    assert numbers_in("PD de 24,2% e score 521.") == [24.2, 521.0]
    good = template_explanation(facts)
    rounded = good.model_copy(
        update={"summary": f"Score {facts.score}, about {round(facts.pd * 100)}%."}
    )
    assert check(facts, rounded).passed


def test_protected_terms_need_whole_words(facts: DecisionFacts) -> None:
    text = template_explanation(facts)
    safe = text.model_copy(
        update={"next_steps": "A capacidade de pagamento e a probabilidade pesam; average usage."}
    )
    assert check(facts, safe).passed
    flagged = text.model_copy(update={"next_steps": "Sua idade pesou."})
    assert check(facts, flagged).kinds() == {"protected_attribute"}


def test_strength_cited_as_risk_is_flagged(facts: DecisionFacts) -> None:
    if not facts.strengths:
        pytest.skip("case without strengths")
    text = template_explanation(facts)
    s = facts.strengths[0]
    wrong = text.model_copy(
        update={
            "strengths": [StatedFactor(feature=s.feature, effect="increases_risk", sentence="x")]
        }
    )
    assert "wrong_effect" in check(facts, wrong).kinds()


class _FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def _fake_client(response: Any) -> tuple[Any, _FakeMessages]:
    messages = _FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def _response(parsed: WrittenExplanation | None, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop,
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=1_000, output_tokens=500),
        model=MODEL,
    )


def test_claude_writer_request_and_recording(facts: DecisionFacts, tmp_path: Path) -> None:
    expected = template_explanation(facts)
    client, messages = _fake_client(_response(expected))
    writer = ClaudeWriter(client=cast(Any, client), record_dir=tmp_path)
    result = writer.write(facts)

    call = messages.calls[0]
    assert call["model"] == MODEL
    assert call["output_format"] is WrittenExplanation
    assert call["fallbacks"] == "default"
    assert json.loads(call["messages"][0]["content"])["application_id"] == facts.application_id
    assert "Every number you write must appear in the facts" in call["system"]
    assert result.explanation == expected
    assert result.usage.cost_usd() == pytest.approx((1_000 * 4 + 500 * 20) / 1e6)

    replayed = ReplayWriter(tmp_path).write(facts)
    assert replayed.explanation == expected
    assert replayed.source == "replay"
    assert replayed.usage == Usage(1_000, 500)


def test_claude_writer_refusal_and_empty(facts: DecisionFacts) -> None:
    client, _ = _fake_client(_response(None, stop="refusal"))
    with pytest.raises(ExplanationError):
        ClaudeWriter(client=cast(Any, client)).write(facts)
    client, _ = _fake_client(_response(None))
    with pytest.raises(ExplanationError):
        ClaudeWriter(client=cast(Any, client)).write(facts)


def test_replay_rejects_stale_or_missing_records(facts: DecisionFacts, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ReplayWriter(tmp_path).write(facts)
    from pdscore.llm import record

    path = record(WriterResult(template_explanation(facts), "claude"), facts, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["facts"]["score"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExplanationError):
        ReplayWriter(tmp_path).write(facts)


def test_evaluate_keeps_going_after_a_failure(facts: DecisionFacts) -> None:
    class Broken:
        name = "broken"

        def write(self, facts: DecisionFacts) -> WriterResult:
            raise RuntimeError("boom")

    report = evaluate(Broken(), [facts, facts])
    assert report.pass_rate == 0.0
    assert report.issue_counts() == {"error": 2}


def test_cli_explain_and_eval(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--n", "12000", "ai-eval", "--per-grade", "1"]) == 0
    out = capsys.readouterr().out
    assert "faithful: 100%" in out
    assert main(["--n", "12000", "ai-eval", "--writer", "claude"]) == 2
    assert main(["--n", "12000", "explain", "APP-000001", "--lang", "pt-BR"]) == 0
    assert main(["--n", "12000", "explain", "NOPE"]) == 2
