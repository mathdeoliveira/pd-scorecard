"""AI-written explanations with Claude, kept on a short leash.

The language model never sees raw data and never decides. It receives the facts from
:func:`pdscore.explain.decision_facts` (score, PD, grade, decision and the principal reasons
the scorecard computed) and writes them in plain language, in a fixed structure enforced by
structured outputs. Every answer then goes through :mod:`pdscore.faithfulness`.

Three writers share one interface:

* :class:`TemplateWriter`: deterministic text, no network. The default everywhere.
* :class:`ClaudeWriter`: calls the Claude API (needs the ``ai`` extra and credentials) and can
  record each answer to disk.
* :class:`ReplayWriter`: reads recorded answers, so the repository's examples and tests run
  without an API key and without cost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pdscore.explain import DecisionFacts, WrittenExplanation, template_explanation

if TYPE_CHECKING:
    import anthropic

MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
#: USD per million tokens (input, output) for cost estimates. Check current pricing.
PRICES: dict[str, tuple[float, float]] = {"claude-opus-5-5": (4.0, 20.0)}

SYSTEM_PROMPT = """\
You write the explanation of a credit decision that a scorecard has already made. You do \
not make, change or second-guess the decision.

You receive a JSON object with the facts. Write the explanation from those facts only.

Rules:
- `decision` must equal the decision in the facts.
- `reasons`: one entry for each item of `reasons` in the facts, in the same order, with the \
same `feature` key and effect "increases_risk". Say in plain words what the applicant's value \
means and why it raises the risk.
- `strengths`: one entry for each item of `strengths` in the facts, with effect \
"decreases_risk".
- Every number you write must appear in the facts. When in doubt, use words instead of \
numbers. Do not compute new numbers.
- Never mention personal characteristics such as gender, race, religion, age, nationality, \
marital status or disability.
- `summary`: at most two sentences with the decision, the score and the probability of \
default. After the first mention, say "chance of not paying" instead of "PD".
- `next_steps`: one or two sentences on what could change the outcome, based only on the \
reasons listed. No promises of approval.
- Short sentences, no jargon, for the applicant to read.
- Write in the language given by `language` in the facts ("pt-BR" is Brazilian Portuguese).\
"""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def cost_usd(self, model: str = MODEL) -> float:
        price_in, price_out = PRICES.get(model, (0.0, 0.0))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


@dataclass(frozen=True)
class WriterResult:
    explanation: WrittenExplanation
    source: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class Writer(Protocol):
    name: str

    def write(self, facts: DecisionFacts) -> WriterResult: ...


class ExplanationError(RuntimeError):
    """The model returned no usable explanation (a refusal or an empty answer)."""


class TemplateWriter:
    name = "template"

    def write(self, facts: DecisionFacts) -> WriterResult:
        return WriterResult(template_explanation(facts), source=self.name)


def facts_prompt(facts: DecisionFacts) -> str:
    return json.dumps(facts.model_dump(mode="json"), ensure_ascii=False, indent=2)


class ClaudeWriter:
    """Writes explanations with Claude through structured outputs.

    ``fallbacks="default"`` (server-side fallback, beta) lets the API answer with another
    model if the first one declines; a refusal that survives the fallback raises
    :class:`ExplanationError`.
    """

    name = "claude"

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = MODEL,
        effort: Effort = "medium",
        record_dir: Path | None = None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.record_dir = record_dir

    def write(self, facts: DecisionFacts) -> WriterResult:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16_000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": facts_prompt(facts)}],
            output_config={"effort": self.effort},
            output_format=WrittenExplanation,
        )
        if response.stop_reason == "refusal":
            raise ExplanationError(f"{facts.application_id}: the model declined")
        parsed = response.parsed_output
        if parsed is None:
            raise ExplanationError(f"{facts.application_id}: no structured output")
        usage = Usage(response.usage.input_tokens, response.usage.output_tokens)
        result = WriterResult(parsed, source=self.name, usage=usage, model=response.model)
        if self.record_dir is not None:
            record(result, facts, self.record_dir)
        return result


def record(result: WriterResult, facts: DecisionFacts, directory: Path) -> Path:
    """Save one answer with the facts it was written from."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{facts.application_id}_{facts.language}.json"
    payload: dict[str, Any] = {
        "facts": facts.model_dump(mode="json"),
        "explanation": result.explanation.model_dump(mode="json"),
        "model": result.model,
        "usage": {
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


class ReplayWriter:
    """Serves answers recorded by :class:`ClaudeWriter`; never calls the API."""

    name = "replay"

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def write(self, facts: DecisionFacts) -> WriterResult:
        path = self.directory / f"{facts.application_id}_{facts.language}.json"
        if not path.exists():
            raise FileNotFoundError(f"no recorded answer for {facts.application_id} at {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["facts"] != facts.model_dump(mode="json"):
            raise ExplanationError(
                f"{facts.application_id}: recorded facts differ from the current model; "
                "record again"
            )
        u = payload.get("usage", {})
        return WriterResult(
            WrittenExplanation.model_validate(payload["explanation"]),
            source=self.name,
            usage=Usage(int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))),
            model=str(payload.get("model", "")),
        )
