import warnings

from medmodels.medrecord import MedRecord
from medmodels.treatment_effect import TreatmentEffect

warnings.warn(
    "medmodels is deprecated and no longer maintained. "
    "Development has moved to https://github.com/medmodels",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "MedRecord",
    "TreatmentEffect",
]
