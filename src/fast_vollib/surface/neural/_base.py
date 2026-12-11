"""Checkpoint and host adapters shared by the optional Torch surface estimators."""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from ..errors import SurfaceAlgorithmUnavailableError, SurfaceValidationError
from ..observations import SurfaceObservations
from ..points import SurfacePoints
from ..prediction import SurfacePrediction

_FEATURES = ["forward_log_moneyness", "maturity_years", "annualized_decimal_black_iv"]
_FORMAT = "fast-vollib-neural-surface-v1"


def _device(device):
    try:
        dev = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise SurfaceAlgorithmUnavailableError(
            f"Invalid neural surface device: {device!r}."
        ) from exc
    if dev.type == "cpu" and dev.index is None:
        return dev
    if dev.type == "cuda" and torch.cuda.is_available():
        if dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        if dev.index < torch.cuda.device_count():
            return dev
    raise SurfaceAlgorithmUnavailableError(f"Unsupported neural surface device: {dev}.")


def _domain(bounds):
    try:
        values = np.asarray(bounds, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SurfaceValidationError("domain requires four numeric bounds.") from exc
    if values.shape != (4,) or not np.isfinite(values).all():
        raise SurfaceValidationError(
            "domain requires four finite (k_min, k_max, T_min, T_max) bounds."
        )
    low, high, first, last = values.tolist()
    if not low < high or not 0 < first < last:
        raise SurfaceValidationError(
            "domain requires increasing k and positive increasing maturities."
        )
    return (low, high, first, last)


def _inside(k, T, domain):
    low, high, first, last = domain
    return (low <= k) & (k <= high) & (first <= T) & (T <= last)


def _tensor_query(query: torch.Tensor, device: torch.device, domain: tuple):
    """Check the public rectangle on device before narrowing to model precision."""
    if (
        not isinstance(query, torch.Tensor)
        or query.layout != torch.strided
        or query.ndim != 2
        or query.shape[1] != 2
        or query.dtype not in (torch.float32, torch.float64)
    ):
        raise SurfaceValidationError("Expected a dense float32 or float64 tensor of shape (N, 2).")
    if query.device != device:
        raise SurfaceValidationError(f"Expected query on {device}, got {query.device}.")
    k, t = query.double().unbind(1)
    valid = _inside(k, t, domain)
    native = query.float()
    valid = valid & torch.isfinite(native).all(dim=1) & (native[:, 1] > 0)
    # Evaluate declined rows at a point inside the declared rectangle.
    k_mid = domain[0] * 0.5 + domain[1] * 0.5
    t_mid = domain[2] * 0.5 + domain[3] * 0.5
    safe = torch.stack(
        (torch.where(valid, native[:, 0], k_mid), torch.where(valid, native[:, 1], t_mid)), dim=1
    )
    return safe, valid


@dataclass(frozen=True)
class ContextCounts:
    """Counts of context rows, partitioned in missing/zero, domain and retained order."""

    missing_or_zero: int
    outside_domain: int
    retained: int


@dataclass(frozen=True)
class _PointwiseSurface:
    _predict: Callable
    domain: tuple
    device: torch.device

    def evaluate_tensor(self, query: torch.Tensor) -> torch.Tensor:
        """Query cached state on the model device with gradients for supported coordinates."""
        safe, valid = _tensor_query(query, self.device, self.domain)
        if safe.shape[0] == 0:
            return safe[:, 0]
        iv = self._predict(safe)
        return torch.where(valid & torch.isfinite(iv) & (iv > 0), iv, torch.nan)

    @torch.inference_mode()
    def evaluate(self, points: SurfacePoints, *, market=None) -> SurfacePrediction:
        if not isinstance(points, SurfacePoints):
            raise SurfaceValidationError("Expected SurfacePoints.")
        mask = _inside(points.k, points.T, self.domain)
        iv = np.full(points.n, np.nan)
        if np.any(mask):
            queries = np.column_stack((points.k[mask], points.T[mask]))
            tensor = torch.as_tensor(queries, device=self.device, dtype=torch.float32)
            iv[mask] = self._predict(tensor).cpu().numpy()
        return SurfacePrediction(points=points, iv=iv)


class NeuralEstimator:
    """Bind a private, frozen copy of an explicitly supplied trained network to quotes."""

    model_id: str
    network_type: type

    @torch.inference_mode(False)
    def __init__(self, network, *, domain, device="cpu"):
        self.domain = _domain(domain)
        self.device = _device(device)
        if not isinstance(network, self.network_type):
            raise SurfaceValidationError(f"{self.model_id} needs a {self.network_type.__name__}.")
        if any(p.dtype not in (torch.float32, torch.complex64) for p in network.parameters()):
            raise SurfaceValidationError("Neural surface weights require float32 precision.")
        self.network = copy.deepcopy(network).to(self.device).eval().requires_grad_(False)
        self.config = copy.deepcopy(network.config)

    def _context_domain_mask(self, triples):
        return torch.isfinite(triples[:, :2]).all(dim=1) & (triples[:, 1] > 0)

    def _condition(self, triples):
        raise NotImplementedError

    def _condition_surface(self, triples):
        return _PointwiseSurface(self._condition(triples), self.domain, self.device)

    # Cache ordinary frozen tensors so later queries can differentiate coordinates,
    # including when the caller conditioned inside inference_mode().
    @torch.inference_mode(False)
    @torch.no_grad()
    def condition_with_counts(self, context: SurfaceObservations, *, rng=None):
        """Condition once and report positive-IV support for the snapshot."""
        if not isinstance(context, SurfaceObservations):
            raise SurfaceValidationError("Expected SurfaceObservations.")
        if context.n == 0 or not (context.surface_id == context.surface_id[0]).all():
            raise SurfaceValidationError("Conditioning requires one nonempty snapshot.")
        columns = np.column_stack((context.k, context.T, context.iv))
        # Mark excluded coordinates before casting, preserving the public FP64
        # rectangle even if an outlying quote rounds onto an FP32 boundary.
        columns[~_inside(context.k, context.T, self.domain), :2] = np.nan
        triples = torch.as_tensor(columns, dtype=torch.float32, device=self.device)
        observed = torch.isfinite(triples[:, 2]) & (triples[:, 2] > 0)
        usable = triples[observed & self._context_domain_mask(triples)]
        retained = len(usable)
        if retained == 0:
            raise SurfaceValidationError(
                "Context has no usable positive IV inside the model domain."
            )
        n_observed = int(observed.sum().item())
        counts = ContextCounts(context.n - n_observed, n_observed - retained, retained)
        return self._condition_surface(usable), counts

    def condition(self, context: SurfaceObservations, *, rng=None):
        """Return a definite surface for one snapshot, keeping the weights fixed."""
        return self.condition_with_counts(context, rng=rng)[0]

    def save_checkpoint(self, path):
        """Atomically write the model manifest and state dictionary into one archive."""
        state = {k: v.detach().cpu() for k, v in self.network.state_dict().items()}
        buf = io.BytesIO()
        torch.save(state, buf)
        data = buf.getvalue()
        manifest = {
            "format": _FORMAT,
            "model": self.model_id,
            "implementation_version": 1,
            "preprocessing_version": 1,
            "features": _FEATURES,
            "precision": "float32",
            "domain": self.domain,
            "config": self.config,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        meta = json.dumps(manifest, allow_nan=False)
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with ZipFile(temp, "w") as archive:
                archive.writestr("manifest.json", meta)
                archive.writestr("weights.pt", data)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu"):
        """Load a local versioned checkpoint and check its declared financial conventions."""
        dev = _device(device)
        try:
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != ["manifest.json", "weights.pt"]:
                    raise ValueError("expected manifest.json and weights.pt")
                m = json.loads(archive.read("manifest.json"))
                if (
                    m["format"],
                    m["model"],
                    m["implementation_version"],
                    m["preprocessing_version"],
                    m["features"],
                    m["precision"],
                ) != (_FORMAT, cls.model_id, 1, 1, _FEATURES, "float32"):
                    raise ValueError(
                        "incompatible model, version, feature order, units or precision"
                    )
                bounds = _domain(m["domain"])
                data = archive.read("weights.pt")
            if hashlib.sha256(data).hexdigest() != m["sha256"]:
                raise ValueError("checkpoint weights digest mismatch")
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            # Shape-only construction preserves the caller's RNG and avoids a second
            # allocation of random weights just to replace them with saved tensors.
            with torch.device("meta"):
                network = cls.network_type(**m["config"]).float()
            expected = network.state_dict()
            if not isinstance(state, dict) or state.keys() != expected.keys():
                raise ValueError("unexpected parameter names")
            for k, ref in expected.items():
                tensor = state[k]
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.shape != ref.shape
                    or tensor.dtype != ref.dtype
                ):
                    raise ValueError(f"incompatible shape or dtype for {k}")
                if tensor.layout != torch.strided or not torch.isfinite(tensor).all():
                    raise ValueError(f"expected dense, finite checkpoint weights for {k}")
            network.load_state_dict(state, strict=True, assign=True)
            return cls(network, domain=bounds, device=dev)
        except (
            OSError,
            BadZipFile,
            KeyError,
            TypeError,
            ValueError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            raise SurfaceValidationError(f"Invalid {cls.model_id} checkpoint: {exc}") from exc
