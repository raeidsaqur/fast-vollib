"""Torch neural surface models. Import a network for training or load an estimator for inference."""

from importlib import import_module
from typing import TYPE_CHECKING

from ..errors import SurfaceAlgorithmUnavailableError

if TYPE_CHECKING:
    from .fno import IVFNOEstimator, IVFNONetwork
    from .gno import OpDSGNOEstimator, OpDSGNONetwork
    from .hyperiv import HyperIVEstimator, HyperIVNetwork

__all__ = [
    "HyperIVEstimator",
    "HyperIVNetwork",
    "IVFNOEstimator",
    "IVFNONetwork",
    "OpDSGNOEstimator",
    "OpDSGNONetwork",
]

_MODULE = {
    "HyperIVEstimator": "hyperiv",
    "HyperIVNetwork": "hyperiv",
    "OpDSGNOEstimator": "gno",
    "OpDSGNONetwork": "gno",
    "IVFNOEstimator": "fno",
    "IVFNONetwork": "fno",
}


def __getattr__(name):
    if name not in _MODULE:
        raise AttributeError(name)
    try:
        module = import_module(f".{_MODULE[name]}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise SurfaceAlgorithmUnavailableError(
                "Install fast-vollib[torch] for neural surfaces."
            ) from exc
        raise
    return getattr(module, name)
