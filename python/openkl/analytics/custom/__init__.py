"""Auditable CPU data workflows, exposed through ``DataFrame.custom``."""

from .quality import QualityFunctions
from .cleaning import CleaningFunctions
from .events import EventFunctions
from .comparison import ComparisonFunctions
from .features import FeatureFunctions
from .reports import ReportFunctions, WorkflowReport
from .pipeline import PipelineFunctions, CleaningPipeline
from .relationships import RelationshipFunctions
from .history import HistoryFunctions, WorkflowHistory
from .monitoring import MonitoringFunctions, BaselineMonitor
from .uncertainty import UncertaintyFunctions

__all__ = ["CustomAccessor", "CleaningPipeline", "WorkflowReport", "WorkflowHistory", "BaselineMonitor"]


class CustomAccessor(QualityFunctions, CleaningFunctions, EventFunctions, ComparisonFunctions,
                     FeatureFunctions, ReportFunctions, PipelineFunctions, RelationshipFunctions,
                     HistoryFunctions, MonitoringFunctions, UncertaintyFunctions):
    """Scalar-column workflows; row references are zero-based positions.

    Methods run eagerly on the CPU and do not import optional data libraries.
    """

    def __init__(self, frame):
        self._frame = frame
