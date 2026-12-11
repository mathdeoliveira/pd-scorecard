"""Decision log: every modelling choice, with the evidence behind it.

The pipeline writes to the log as it goes (a variable dropped for low IV, a sign flipped,
the acceptance rule for challengers). The log is what a validator reads first, and it is
part of the model's documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Decision:
    id: str
    stage: str
    title: str
    rationale: str
    evidence: str = ""


@dataclass
class DecisionLog:
    entries: list[Decision] = field(default_factory=list)

    def add(self, stage: str, title: str, rationale: str, evidence: str = "") -> Decision:
        d = Decision(f"D{len(self.entries) + 1:02d}", stage, title, rationale, evidence)
        self.entries.append(d)
        return d

    def by_stage(self, stage: str) -> list[Decision]:
        return [d for d in self.entries if d.stage == stage]

    def to_markdown(self) -> str:
        lines = [
            "# Decision log",
            "",
            "| ID | Stage | Decision | Why | Evidence |",
            "|---|---|---|---|---|",
        ]
        for d in self.entries:
            cells = (d.id, d.stage, d.title, d.rationale, d.evidence or "-")
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
        return "\n".join(lines) + "\n"

    def write(self, path: Path) -> None:
        path.write_text(self.to_markdown(), encoding="utf-8")
