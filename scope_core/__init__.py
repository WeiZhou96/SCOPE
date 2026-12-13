"""Core code of SCOPE.

"Correspondence as supervision and as measurement: sparse vetted day-night pairs for all-day
object detection". The package contains the projection head, selective cross-illumination object
consistency (SCOC), pair validity, class-scale prototype propagation (CPP), the overall training
objective and the three-stage trainer, paired detection consistency (PDC), image-level pair
screening, and the detector interface with an RT-DETR adapter. Implementation details that the
paper does not state are marked as such in ``config.py``.
"""
from .config import ScopeConfig
from .cpp import PrototypeMemory, cpp_loss
from .interface import DetectorAdapter, MatchedObjects, StreamOutput, gather_matched
from .objective import ScopeAuxiliary, ScopeCriterion
from .pdc import PDCResult, evaluate_pdc, pdc_score, symmetric_factor_decomposition
from .projection import ProjectionHead
from .scoc import infonce_day_to_night, prediction_consistency, scoc_loss, symmetric_kl
from .trainer import ScopeTrainer
from .validity import ObservabilityCalibrator, ValidityEstimator, combine_validity

__version__ = "0.1.0"

__all__ = [
    "ScopeConfig", "PrototypeMemory", "cpp_loss", "DetectorAdapter", "MatchedObjects", "StreamOutput",
    "gather_matched", "ScopeAuxiliary", "ScopeCriterion", "PDCResult", "evaluate_pdc", "pdc_score",
    "symmetric_factor_decomposition", "ProjectionHead", "infonce_day_to_night", "prediction_consistency",
    "scoc_loss", "symmetric_kl", "ScopeTrainer", "ObservabilityCalibrator", "ValidityEstimator",
    "combine_validity",
]
