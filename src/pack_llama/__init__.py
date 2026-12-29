"""pack-llama: stock-compatible EXL3 quantization, optimal bit allocation, and verification."""

from .core.specs import (
    ArchTrait,
    DiagReport,
    GpuInfo,
    HostProfile,
    LayerGeometry,
    ModelTopology,
    RungPlan,
)

__version__ = "3.0.0"
__all__ = [
    "ArchTrait",
    "DiagReport",
    "GpuInfo",
    "HostProfile",
    "LayerGeometry",
    "ModelTopology",
    "RungPlan",
    "__version__",
]
