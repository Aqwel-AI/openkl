"""Auditable CPU data workflows, exposed through ``DataFrame.custom``."""

from .quality import QualityFunctions
from .contract_evolution import ContractEvolutionFunctions
from .governance import GovernanceFunctions
from .cleaning import CleaningFunctions
from .events import EventFunctions
from .time_windows import TimeWindowFunctions
from .comparison import ComparisonFunctions
from .features import FeatureFunctions
from .reports import ReportFunctions, WorkflowReport
from .pipeline import PipelineFunctions, CleaningPipeline
from .relationships import RelationshipFunctions
from .history import HistoryFunctions, WorkflowHistory
from .monitoring import MonitoringFunctions, BaselineMonitor
from .historical import HistoricalFunctions
from .incremental import PartitionRollup
from .recipes import DatasetManifest, DatasetRecipe
from .migration import MigrationFunctions
from .metrics import MetricFunctions
from .matching import ApprovedMatches, MatchingFunctions, MatchReview
from .lineage import LineageFunctions
from .linkage import LinkageFunctions
from .uncertainty import UncertaintyFunctions
from .ml_features import MLFeatureFunctions, OpenKLFeatureTransformer
from .interop import InteropFunctions

__all__ = ["CustomAccessor", "CleaningPipeline", "WorkflowReport", "WorkflowHistory", "BaselineMonitor", "PartitionRollup", "ApprovedMatches", "MatchReview", "DatasetManifest", "DatasetRecipe", "OpenKLFeatureTransformer"]


class CustomAccessor(QualityFunctions, ContractEvolutionFunctions, CleaningFunctions, EventFunctions, ComparisonFunctions,
                     FeatureFunctions, ReportFunctions, PipelineFunctions, RelationshipFunctions,
                     HistoryFunctions, MonitoringFunctions, UncertaintyFunctions,
                     LineageFunctions, HistoricalFunctions, MatchingFunctions, MetricFunctions, MigrationFunctions,
                     GovernanceFunctions, LinkageFunctions, TimeWindowFunctions, MLFeatureFunctions,
                     InteropFunctions):
    """Scalar-column workflows; row references are zero-based positions.

    Core methods run eagerly on the CPU. Interoperability methods import
    optional libraries only when called.
    """

    def __init__(self, frame):
        self._frame = frame
