"""Application PD scorecard, end to end.

Monotonic WoE binning, a logistic scorecard with points, calibration to a central tendency,
out-of-time validation, machine-learning challengers judged by a pre-registered rule,
business impact, and reason codes that an AI writer turns into plain language under a
faithfulness check. All data are synthetic.
"""

from pdscore.ai_eval import EvalReport, checker_sensitivity, evaluate, sample_cases
from pdscore.binning import FeatureBinning, fit_binning
from pdscore.calibration import Calibration, MasterScale
from pdscore.challengers import AcceptanceRule, ChallengerResult, run_challengers
from pdscore.data import FEATURES, LegacyPolicy, Split, generate_applications, split_samples
from pdscore.decisions import Decision, DecisionLog
from pdscore.explain import DecisionFacts, WrittenExplanation, decision_facts, template_explanation
from pdscore.faithfulness import FaithfulnessReport, check
from pdscore.impact import ImpactParams, pricing_table, strategy_curve, swap_set
from pdscore.llm import ClaudeWriter, ReplayWriter, TemplateWriter
from pdscore.model import PDModel, build_model
from pdscore.pipeline import Study, run_study
from pdscore.scorecard import Scaling, Scorecard, fit_scorecard

__all__ = [
    "FEATURES",
    "AcceptanceRule",
    "Calibration",
    "ChallengerResult",
    "ClaudeWriter",
    "Decision",
    "DecisionFacts",
    "DecisionLog",
    "EvalReport",
    "FaithfulnessReport",
    "FeatureBinning",
    "ImpactParams",
    "LegacyPolicy",
    "MasterScale",
    "PDModel",
    "ReplayWriter",
    "Scaling",
    "Scorecard",
    "Split",
    "Study",
    "TemplateWriter",
    "WrittenExplanation",
    "build_model",
    "check",
    "checker_sensitivity",
    "decision_facts",
    "evaluate",
    "fit_binning",
    "fit_scorecard",
    "generate_applications",
    "pricing_table",
    "run_challengers",
    "run_study",
    "sample_cases",
    "split_samples",
    "strategy_curve",
    "swap_set",
    "template_explanation",
]

__version__ = "0.1.0"
