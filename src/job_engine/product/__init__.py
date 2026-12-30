"""Product UX: uncertainty calibration, human feedback, and the fictional demo."""

from job_engine.product.demo import seed_demo_workspace
from job_engine.product.feedback import FeedbackService
from job_engine.product.models import ConfidenceAssessment, DemoSummary, FeedbackAnalytics
from job_engine.product.uncertainty import assess_confidence

__all__ = [
    "ConfidenceAssessment",
    "DemoSummary",
    "FeedbackAnalytics",
    "FeedbackService",
    "assess_confidence",
    "seed_demo_workspace",
]
