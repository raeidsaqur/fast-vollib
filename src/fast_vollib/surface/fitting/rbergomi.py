"""Monte Carlo evaluation and fixed-forward-variance rough Bergomi calibration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares

from ..._random_api import namespace_of
from ...processes import ForwardVarianceCurve, RoughBergomi
from ..errors import (
    MissingMarketStateError,
    SurfaceCalibrationError,
    SurfaceDomainError,
    SurfaceValidationError,
)
from ..market import SurfaceMarket
from ..observations import SurfaceObservations
from ..points import SurfacePoints
from ..prediction import SurfacePrediction
from .heston import _black_call


@dataclass(frozen=True)
class RoughBergomiIVSurface:
    """European IVs from normalized bounded puts with antithetic sampling."""

    process: RoughBergomi
    seed: int = 0
    n_paths: int = 4096
    steps_per_year: int = 120
    torch_device: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.process, RoughBergomi):
            raise SurfaceValidationError("A RoughBergomi process is required.")
        if self.process.drift != 0 or (self.process.eta and self.process.rho > 0):
            raise SurfaceValidationError(
                "Normalized pricing requires zero drift and nonpositive leverage when eta is positive."
            )
        for n in (self.seed, self.n_paths, self.steps_per_year):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
                raise SurfaceValidationError("Seed and simulation budgets must be integers.")
        if (
            self.seed < 0
            or self.n_paths % 2
            or not 4 <= self.n_paths <= 262144
            or not 1 <= self.steps_per_year <= 1024
        ):
            raise SurfaceValidationError("Invalid seed, antithetic path count or step budget.")

    def normalized_puts(self, k: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return undiscounted puts per unit forward and pair-mean standard errors."""
        return self._quotes(k, T, self._prepared)

    def _steps(self, maturity: float) -> int:
        if not 0 < maturity <= 30:
            raise SurfaceDomainError("Supported maturities lie in (0, 30] years.")
        steps = max(2, int(np.ceil(maturity * self.steps_per_year)))
        initial = self.process.xi0
        extra = len(initial.end_times) if isinstance(initial, ForwardVarianceCurve) else 0
        if steps + extra > 512:
            raise SurfaceDomainError("Maturity exceeds the 512-step covariance budget.")
        return steps

    def _prepared(self, maturity: float, device: Any) -> Any:
        steps = self._steps(maturity)
        if device is None:
            grid = np.linspace(0.0, maturity, steps + 1)
        else:
            import torch

            grid = torch.linspace(0.0, maturity, steps + 1, device=device, dtype=torch.float64)
        return self.process._prepare(grid)

    def _quotes(
        self, k: np.ndarray, T: np.ndarray, prepare: Callable
    ) -> tuple[np.ndarray, np.ndarray]:
        k, T = np.asarray(k, dtype=float), np.asarray(T, dtype=float)
        if k.ndim != 1 or T.shape != k.shape or not np.isfinite(k).all() or np.any(np.abs(k) > 700):
            raise SurfaceDomainError("Provide finite aligned rows with representable strikes.")
        prices, errors = np.empty_like(k), np.empty_like(k)
        for maturity in np.unique(T):
            rows = T == maturity
            strikes = np.exp(k[rows])
            if self.torch_device is not None:
                import torch

                strikes = torch.as_tensor(strikes, device=self.torch_device)
            result = self._reduce(strikes, maturity, prepare(maturity, self.torch_device))
            if self.torch_device is not None:
                result = tuple(x.detach().cpu().numpy() for x in result)
            prices[rows], errors[rows] = result
        return prices, errors

    def _reduce(self, strikes: Any, maturity: float, prepared: Any) -> tuple[Any, Any]:
        xp = prepared.xp
        seed = [self.seed, np.float64(maturity).view(np.uint64).item()]
        if xp is np:
            rng = np.random.default_rng(seed)
        else:
            bits = np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)
            rng = xp.Generator(device=strikes.device).manual_seed(int(bits[0]))
        sums = xp.zeros_like(strikes)
        squares = xp.zeros_like(strikes)
        chunk = max(4, min(self.n_paths, 2 * (500000 // len(prepared.grid))))
        for start in range(0, self.n_paths, chunk):
            size = min(chunk, self.n_paths - start)
            terminal = prepared.draw(self.process, 1.0, size, rng, True, terminal=True)
            tile = max(1, 500000 // size)
            for j in range(0, len(strikes), tile):
                sl = slice(j, j + tile)
                payoff = (strikes[sl] - terminal[:, None]).clip(0, None)
                pairs = (payoff[: size // 2] + payoff[size // 2 :]) * 0.5
                sums[sl] = sums[sl] + pairs.sum(axis=0)
                squares[sl] = squares[sl] + (pairs * pairs).sum(axis=0)
        n = self.n_paths // 2
        return sums / n, xp.sqrt((squares - sums * sums / n).clip(0, None) / (n * (n - 1)))

    def torch_slice(self, k: Any, maturity: float) -> tuple[Any, Any, Any]:
        """Native normalized puts, pair-mean errors and Black IVs for one expiry.

        k is log strike over forward. Prices are undiscounted per unit forward.
        All outputs follow the input tensor's device.
        """
        import torch

        from ...jackel.differentiable import implied_volatility_autograd

        if (
            namespace_of(k) != "torch"
            or k.ndim != 1
            or k.dtype != torch.float64
            or not torch.all(k.isfinite() & (k.abs() <= 700))
        ):
            raise SurfaceDomainError("Provide a finite torch.float64 log-strike vector.")
        strikes = k.exp()
        put, se = self._reduce(strikes, maturity, self._prepared(maturity, k.device))
        calls = k > 0
        price = torch.where(calls, put + (1 - strikes), put)
        valid = (price > 3 * se) & (price > 0) & price.isfinite()
        iv = torch.full_like(k, float("nan"))
        if valid.any():
            iv[valid] = implied_volatility_autograd(
                price[valid],
                1.0,
                strikes[valid],
                maturity,
                0.0,
                calls[valid],
                model="black",
                on_error="ignore",
            )
        return put, se, iv

    def evaluate(
        self, points: SurfacePoints, *, market: SurfaceMarket | None = None
    ) -> SurfacePrediction:
        from ...implied_volatility import fast_implied_volatility_black

        if market is None:
            raise MissingMarketStateError(
                "Provide forwards and discount rates for the quote dates."
            )
        f = market.forward_at(points.T)
        d = market.discount_at(points.T)
        strikes = np.exp(points.k)
        if self.torch_device is not None:
            import torch

            iv = np.empty_like(points.k)
            for maturity in np.unique(points.T):
                rows = points.T == maturity
                k = torch.as_tensor(points.k[rows], device=self.torch_device)
                iv[rows] = self.torch_slice(k, maturity)[2].detach().cpu().numpy()
            return SurfacePrediction(points=points, iv=iv)
        puts, se = self.normalized_puts(points.k, points.T)
        price = np.where(strikes > 1, puts + (1 - strikes), puts)
        valid = np.isfinite(price) & (price > 3 * se) & (price > 0)
        iv = np.full_like(price, np.nan)
        if np.any(valid):
            iv[valid] = fast_implied_volatility_black(
                (price * d * f)[valid],
                f[valid],
                (f * strikes)[valid],
                market.rate_at(points.T)[valid],
                points.T[valid],
                np.where(strikes[valid] > 1, "c", "p"),
                on_error="ignore",
                return_as="numpy",
                backend="numpy",
            )
        return SurfacePrediction(points=points, iv=iv)


@dataclass(frozen=True)
class RoughBergomiFit:
    surface: RoughBergomiIVSurface
    objective: float
    validation_rmse: float
    observations: int
    status: int
    active_bounds: tuple[int, ...]


@dataclass(frozen=True)
class RoughBergomiCalibrator:
    """Fit H, eta and rho to normalized puts with a supplied variance curve."""

    xi0: float | ForwardVarianceCurve
    n_paths: int = 4096
    steps_per_year: int = 120
    seed: int = 0
    max_nfev: int = 100
    torch_device: str | None = None
    optimizer: str = "scipy"

    def __post_init__(self) -> None:
        if self.optimizer not in ("scipy", "torch"):
            raise SurfaceValidationError("Choose scipy or torch for the bounded fit.")
        if self.optimizer == "torch" and self.torch_device is None:
            raise SurfaceValidationError("The Torch optimizer requires an explicit torch_device.")
        if (
            isinstance(self.max_nfev, bool)
            or not isinstance(self.max_nfev, (int, np.integer))
            or self.max_nfev < 1
        ):
            raise SurfaceValidationError("max_nfev must be a positive integer.")

    def fit_with_diagnostics(
        self, observations: SurfaceObservations, *, rng: int | None = None
    ) -> RoughBergomiFit:
        weights = (
            np.ones_like(observations.iv) if observations.weight is None else observations.weight
        )
        valid = np.isfinite(observations.iv) & (weights > 0)
        k, T, iv = observations.k[valid], observations.T[valid], observations.iv[valid]
        if len(k) < 3 or len(np.unique(k)) < 2 or len(np.unique(T)) < 2:
            raise SurfaceCalibrationError(
                "Fit requires positive-weight quotes across strikes and maturities."
            )
        strikes = np.exp(k)
        # Homogeneity and put-call symmetry turn the put into a call with swapped inputs.
        target = _black_call(strikes, np.ones_like(k), T, iv)
        scale = np.sqrt(weights[valid] / np.sum(weights[valid]))

        def surface(x: np.ndarray) -> RoughBergomiIVSurface:
            return RoughBergomiIVSurface(
                RoughBergomi(x[0], x[1], x[2], self.xi0),
                self.seed if rng is None else rng,
                self.n_paths,
                self.steps_per_year,
                self.torch_device,
            )

        # Scoped to this fit: curve, step policy, dtype and device are fixed.
        @lru_cache(maxsize=max(2, 2 * len(np.unique(T))))
        def prepared(H: float, stochastic: bool, maturity: float) -> Any:
            return surface(np.array([H, float(stochastic), 0.0]))._prepared(
                maturity, self.torch_device
            )

        def residual(x: np.ndarray) -> np.ndarray:
            return scale * (
                surface(x)._quotes(
                    k, T, lambda maturity, device: prepared(x[0], x[1] != 0, maturity)
                )[0]
                - target
            )

        if self.optimizer == "torch":
            x, status, active, objective = self._torch_fit(k, T, target, scale, surface)
        else:
            result = least_squares(
                residual,
                [0.12, 1.0, -0.6],
                bounds=([0.01, 0.0, -0.999], [0.49, 5.0, 0.0]),
                max_nfev=self.max_nfev,
                diff_step=1e-4,
            )
            x, status, active, objective = (
                result.x,
                int(result.status),
                tuple(result.active_mask),
                float(2 * result.cost),
            )
        fitted = surface(x)
        validation = replace(fitted, seed=fitted.seed + 1).normalized_puts(k, T)[0]
        return RoughBergomiFit(
            fitted,
            objective,
            float(np.linalg.norm(scale * (validation - target))),
            len(k),
            status,
            active,
        )

    def _torch_fit(
        self, k: np.ndarray, T: np.ndarray, target: np.ndarray, scale: np.ndarray, surface: Callable
    ) -> tuple[np.ndarray, int, tuple[int, ...], float]:
        """Projected, damped Gauss–Newton with a three-column finite-difference Jacobian."""
        import torch

        def tensor(values: Any) -> Any:
            return torch.as_tensor(values, dtype=torch.float64, device=self.torch_device)

        groups = []
        for maturity in np.unique(T):
            rows = T == maturity
            groups.append(
                (maturity, tensor(np.exp(k[rows])), tensor(target[rows]), tensor(scale[rows]))
            )

        def evaluate(x: Any, factors: list[Any] | None = None) -> tuple[Any, list[Any]]:
            candidate = surface(x)
            if factors is None:
                # Always draw the joint drivers, including for the eta=0
                # boundary, to keep the finite-difference coupling continuous.
                stochastic = replace(candidate, process=replace(candidate.process, eta=1.0))
                factors = [stochastic._prepared(t, self.torch_device) for t, *_ in groups]
            residuals = [
                w * (candidate._reduce(strikes, t, prep)[0] - y)
                for (t, strikes, y, w), prep in zip(groups, factors)
            ]
            return torch.cat(residuals), factors

        lower = tensor([0.01, 0.0, -0.999])
        upper = tensor([0.49, 5.0, 0.0])
        x = tensor([0.12, 1.0, -0.6])
        r, factors = evaluate(x)
        nfev = 1
        damping = 1e-4
        status = 0
        with torch.no_grad():
            while nfev + 4 <= self.max_nfev:
                columns = []
                for i in range(3):
                    perturbed = x.clone()
                    delta = 1e-4 * x[i].abs().clamp_min(0.01)
                    delta = torch.where(x[i] + delta <= upper[i], delta, -delta)
                    perturbed[i] += delta
                    value, _ = evaluate(perturbed, None if i == 0 else factors)
                    columns.append((value - r) / delta)
                jac = torch.stack(columns, dim=1)
                grad = jac.T @ r
                nfev += 3
                if (x - (x - grad).clamp(lower, upper)).abs().max() <= 1e-8:
                    status = 1
                    break
                gram = jac.T @ jac
                scale_diag = gram.diag().clamp_min(1e-12)
                accepted = False
                while nfev < self.max_nfev and damping <= 1e12:
                    system = gram + torch.diag(damping * scale_diag)
                    step = torch.linalg.solve(system, grad)
                    trial = (x - step).clamp(lower, upper)
                    new_r, new_factors = evaluate(trial)
                    nfev += 1
                    if new_r.square().sum() < r.square().sum():
                        x, r, factors = trial, new_r, new_factors
                        damping = max(1e-12, damping * 0.3)
                        accepted = True
                        break
                    damping *= 10
                if not accepted:
                    break
        active = torch.where(x == lower, -1, (x == upper).int()).tolist()
        return x.detach().cpu().numpy(), status, tuple(active), float(r.square().sum())

    def fit(
        self, observations: SurfaceObservations, *, rng: int | None = None
    ) -> RoughBergomiIVSurface:
        result = self.fit_with_diagnostics(observations, rng=rng)
        if result.status <= 0:
            raise SurfaceCalibrationError("Rough Bergomi optimizer did not converge.")
        return result.surface
