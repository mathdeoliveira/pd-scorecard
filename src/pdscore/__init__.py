"""Application PD scorecard, end to end.

The target chosen against five alternatives, monotonic WoE binning, a logistic scorecard
with points, calibration to a central tendency,
out-of-time validation, statistical tests (GLM, Hosmer-Lemeshow), LightGBM, XGBoost and
CatBoost challengers judged by a pre-registered rule, SHAP against reason codes, business
impact, a generated model card, the target in SQL, MLflow tracking, a monthly monitoring
report with triggers, and reason codes that
an AI writer turns into plain language under a faithfulness check. All data are synthetic.
"""

from pdscore.ai_eval import EvalReport, checker_sensitivity, evaluate, sample_cases
from pdscore.binning import FeatureBinning, fit_binning
from pdscore.calibration import Calibration, MasterScale
from pdscore.challengers import (
    AcceptanceRule,
    ChallengerResult,
    LightGBMChallenger,
    run_challengers,
)
from pdscore.data import FEATURES, LegacyPolicy, Split, generate_applications, split_samples
from pdscore.decisions import Decision, DecisionLog
from pdscore.explain import DecisionFacts, WrittenExplanation, decision_facts, template_explanation
from pdscore.explainability import ExplanationComparison, compare_explanations
from pdscore.faithfulness import FaithfulnessReport, check
from pdscore.glm import GLMReport, HosmerLemeshow, glm_report, hosmer_lemeshow
from pdscore.impact import ImpactParams, pricing_table, strategy_curve, swap_set
from pdscore.llm import ClaudeWriter, ReplayWriter, TemplateWriter
from pdscore.model import PDModel, build_model
from pdscore.model_card import model_card
from pdscore.monitoring import MonitoringReport, monitor, monitoring_history
from pdscore.pipeline import Study, run_study
from pdscore.scorecard import Scaling, Scorecard, fit_scorecard
from pdscore.target import TargetStudy, target_study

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
    "ExplanationComparison",
    "FaithfulnessReport",
    "FeatureBinning",
    "GLMReport",
    "HosmerLemeshow",
    "ImpactParams",
    "LegacyPolicy",
    "LightGBMChallenger",
    "MasterScale",
    "MonitoringReport",
    "PDModel",
    "ReplayWriter",
    "Scaling",
    "Scorecard",
    "Split",
    "Study",
    "TargetStudy",
    "TemplateWriter",
    "WrittenExplanation",
    "build_model",
    "check",
    "checker_sensitivity",
    "compare_explanations",
    "decision_facts",
    "evaluate",
    "fit_binning",
    "fit_scorecard",
    "generate_applications",
    "glm_report",
    "hosmer_lemeshow",
    "model_card",
    "monitor",
    "monitoring_history",
    "pricing_table",
    "run_challengers",
    "run_study",
    "sample_cases",
    "split_samples",
    "strategy_curve",
    "swap_set",
    "target_study",
    "template_explanation",
]

__version__ = "0.3.0"
