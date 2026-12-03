# Copyright 2022-2026 IQM Quantum Computers Oyj
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Error suppression factor as a function of a common scaling of a set of noise mechanisms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import brentq
import sinter

from iqm.qecs.decoders import resolve_decoder
from iqm.qecs.error_model import Mechanism, NoiseModel, scale_noise_model_uniformly
from iqm.qecs.simulations.constants import DISTANCE, NOISE_MODEL
from iqm.qecs.simulations.lambda_simulation import LambdaSimulation, LambdaSimulationData

DEFAULT_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5)
"""Scales run when none are given: the measured device, and two steps either side of it."""


@dataclass
class NoiseScaleScanData:
    """Result of a :class:`NoiseScaleScan`: one suppression factor per scale, and the curve on them."""

    scales: np.ndarray
    """The scales run, in increasing order."""

    points: list[LambdaSimulationData]
    """The suppression factor at each scale, in the same order as :attr:`scales`."""

    degree: int = 2
    """Order of the polynomial fitted to the curve.

    Quadratic by default: the lowest order that carries the curvature of the crossing, rather than
    forcing a straight line through points that visibly bend.
    """

    def __post_init__(self) -> None:
        """Check there is one factor per scale, which every array here pairs by position.

        Raises:
            ValueError: If the counts disagree.

        """
        self.scales = np.asarray(self.scales, dtype=float)
        if self.scales.size != len(self.points):
            raise ValueError(
                f"Each scale carries one suppression factor, got {self.scales.size} scales and "
                f"{len(self.points)} factors."
            )

    @property
    def suppression_factors(self) -> np.ndarray:
        r""":math:`\Lambda` at each scale."""
        return np.array([point.suppression_factor for point in self.points])

    @property
    def suppression_factor_sigmas(self) -> np.ndarray:
        r"""Standard error of each :math:`\Lambda`."""
        return np.array([point.suppression_factor_sigma for point in self.points])

    @property
    def inverse_factors(self) -> np.ndarray:
        r""":math:`1/\Lambda` at each scale, ``nan`` where the factor is undefined."""
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1 / self.suppression_factors
        return np.where(self._usable, inverse, np.nan)

    @property
    def inverse_factor_sigmas(self) -> np.ndarray:
        r"""Standard error of :attr:`inverse_factors`.

        :math:`\mathrm{d}(1/\Lambda)/\mathrm{d}\Lambda = -1/\Lambda^2`, so the reciprocal carries
        :math:`\sigma(\Lambda) / \Lambda^2`.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            sigmas = self.suppression_factor_sigmas / self.suppression_factors**2
        return np.where(self._usable, sigmas, np.nan)

    @property
    def used_scales(self) -> list[float]:
        """The scales the curve is fitted on, which may be fewer than those run.

        A scale whose own suppression factor came out undefined, because no distance there counted
        errors, has no finite reciprocal and is left out.
        """
        return self.scales[self._usable].tolist()

    @property
    def fit(self) -> np.poly1d | None:
        r"""The weighted polynomial through :math:`1/\Lambda` against the scale.

        Returns:
            The polynomial, or ``None`` when fewer scales are usable than it has coefficients.

        """
        fitted = self._fit()
        return None if fitted is None else fitted[0]

    @property
    def fit_covariance(self) -> np.ndarray | None:
        """Covariance of the fitted coefficients, in the order :attr:`fit` holds them.

        Unscaled, so it is built from the per-point uncertainties rather than from the residual:
        the error bars come from Poisson counts and are trusted as given, and a fit with no spare
        degrees of freedom still gets a covariance instead of an undefined one.

        Returns:
            The matrix, or ``None`` when there is no fit.

        """
        fitted = self._fit()
        return None if fitted is None else fitted[1]

    @property
    def fit_sigmas(self) -> np.ndarray | None:
        """Standard error of each fitted coefficient, aligned with :attr:`fit` coefficients.

        :class:`numpy.poly1d` orders coefficients from the highest power down, so at degree one
        ``fit.coefficients[-2]`` is the slope and ``fit_sigmas[-2]`` is its uncertainty.

        Returns:
            One standard error per coefficient, or ``None`` when there is no fit.

        """
        covariance = self.fit_covariance
        return None if covariance is None else np.sqrt(np.diag(covariance))

    def fit_sigma_at(self, scale: float | np.ndarray) -> np.ndarray:
        r"""Evaluate the standard error of the fitted curve itself at *scale*.

        The coefficients are correlated, so the band around the curve is not read off
        :attr:`fit_sigmas` alone: it is :math:`\sigma^2(x) = \sum_{jk} x^{n-j} x^{n-k} C_{jk}` over
        the whole covariance matrix.

        Args:
            scale: Where to evaluate the band, a scalar or an array.

        Returns:
            The standard error there, all ``nan`` when there is no fit.

        """
        covariance = self.fit_covariance
        x = np.atleast_1d(np.asarray(scale, dtype=float))
        if covariance is None:
            return np.full(x.shape, np.nan)
        # One row per point, one column per coefficient: x^n, x^(n-1), ..., 1, as poly1d orders them.
        powers = np.vander(x, self.degree + 1)
        # Clipped at zero: the quadratic form is positive by construction, but an exact fit can put
        # it a rounding error below, and a nan band would be read as a missing one.
        variance = np.einsum("ij,jk,ik->i", powers, covariance, powers)
        return np.sqrt(np.maximum(variance, 0.0))

    @property
    def threshold_scale(self) -> float:
        r"""The scale at which the fit crosses :math:`1/\Lambda = 1`, the threshold of the device.

        Read it as how much the scanned mechanisms would have to be multiplied by for a larger patch
        to stop helping: above 1 the device has margin along them, below 1 it is already past
        threshold. Over one mechanism alone it is how far that one on its own could grow.

        Returns:
            The crossing, or ``nan`` when there is no fit or the scales run do not bracket one.

        """
        fit = self.fit
        if fit is None:
            return math.nan
        low, high = min(self.used_scales), max(self.used_scales)
        if (fit(low) - 1.0) * (fit(high) - 1.0) >= 0:
            return math.nan
        return float(brentq(lambda scale: fit(scale) - 1.0, low, high))

    @property
    def degrees_of_freedom(self) -> int:
        """Usable scales less the coefficients fitted to them, zero or negative when the fit is exact."""
        return len(self.used_scales) - (self.degree + 1)

    @property
    def chi_squared(self) -> float:
        """Weighted residual of the fit, ``nan`` when there is no fit.

        Judge it against :attr:`degrees_of_freedom`: much larger means the polynomial does not
        describe the points, much smaller means the uncertainties are overstated.
        """
        fit = self.fit
        if fit is None:
            return math.nan
        x, y, sigma = self._fit_arrays()
        return float(np.sum(((y - fit(x)) / sigma) ** 2))

    @property
    def reduced_chi_squared(self) -> float:
        """:attr:`chi_squared` per degree of freedom, the readable form of it.

        About 1 means the polynomial describes the points. Much above means it does not; much below
        means the per-point uncertainties are overstated.

        Returns:
            The ratio, or ``nan`` when there is no fit or no spare degrees of freedom, where the
            curve passes through every point and the residual tests nothing.

        """
        if self.degrees_of_freedom <= 0:
            return math.nan
        return self.chi_squared / self.degrees_of_freedom

    def summary(self) -> str:
        """Render the scan as text: one line per scale, then the crossing and the fit quality.

        Returns:
            The lines, newline separated, without a trailing newline.

        """
        lines = [
            f"s={scale:<5.2f} 1/Lambda = {inverse:.4f} +/- {sigma:.4f}"
            for scale, inverse, sigma in zip(self.scales, self.inverse_factors, self.inverse_factor_sigmas)
        ]
        crossing = self.threshold_scale
        if math.isnan(crossing):
            lines.append(f"no threshold crossing between s = {self.scales.min():.2f} and {self.scales.max():.2f}")
        else:
            lines.append(f"threshold at s = {crossing:.4f}")
        if self.fit is not None:
            lines.append(self._quality_line())
        return "\n".join(lines)

    def _quality_line(self) -> str:
        """Render how well the curve describes the points, as the ratio with the numbers behind it."""
        if self.degrees_of_freedom <= 0:
            return f"chi^2 = {self.chi_squared:.2f}   (exact fit, no spare dof)"
        return f"chi^2/dof = {self.reduced_chi_squared:.2f}   ({self.chi_squared:.2f} / {self.degrees_of_freedom})"

    def plot(self, *, title: str = "Inverse error suppression factor against a noise scale") -> Figure:
        r"""Plot :math:`1/\Lambda` against the scale, with the weighted fit and the threshold.

        The dashed horizontal line is break-even, :math:`1/\Lambda = 1`. Where the fit crosses it,
        a dotted vertical line marks the scale. The fit carries its one-sigma band, from
        :meth:`fit_sigma_at`, so the curve is never read as more certain than the points behind it,
        and its legend entry carries the reduced :math:`\chi^2` rather than the title doing so.

        Args:
            title: The title, used as given. The fit quality rides in the legend instead.

        Returns:
            The figure, already closed so a notebook does not draw it twice.

        """
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        x, y, sigma = self._fit_arrays()
        ax.errorbar(x, y, yerr=sigma, fmt="o", color="tab:blue", capsize=3, label="simulated")

        fit = self.fit
        if fit is not None:
            grid = np.linspace(0.0, self.scales.max() * 1.05, 300)
            band = self.fit_sigma_at(grid)
            ax.fill_between(grid, fit(grid) - band, fit(grid) + band, color="tab:blue", alpha=0.15, linewidth=0)
            ax.plot(grid, fit(grid), "-", color="tab:blue", label=self._fit_label())
        ax.axhline(1.0, linestyle="--", color="0.5", label=r"break-even, $\Lambda = 1$")

        crossing = self.threshold_scale
        if not math.isnan(crossing):
            ax.axvline(crossing, linestyle=":", color="0.5")
            ax.annotate(f"$s$ = {crossing:.3f}", xy=(crossing, 1.0), xytext=(8, -22), textcoords="offset points")

        ax.set_xlabel(r"Noise scale $s$   ($s = 1$: the measured device)")
        ax.set_ylabel(r"$1 / \Lambda$")
        ax.set_xlim(0.0, self.scales.max() * 1.05)
        ax.set_title(title)
        ax.legend(frameon=False)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def _fit_label(self) -> str:
        """Build the curve's legend entry: the polynomial fitted, and how well it describes the points.

        Three lines rather than one, so the polynomial does not stretch the legend box sideways.
        """
        quality = (
            f"$\\chi^2$/dof = {self.reduced_chi_squared:.2f}"
            if self.degrees_of_freedom > 0
            else "exact fit, no spare dof"
        )
        return f"weighted fit, deg {self.degree}:\n{self._polynomial()}\n{quality}"

    def _polynomial(self) -> str:
        """Render the fitted polynomial as mathtext, highest power first, e.g. ``0.42 . s^2 + 0.31 . s``.

        Signs are carried by the joiners rather than by the numbers, so the leading term reads
        without a ``+`` in front of it.
        """
        fit = self.fit
        if fit is None:
            return ""
        terms = []
        for index, (power, coefficient) in enumerate(zip(range(self.degree, -1, -1), fit.coefficients)):
            variable = "" if power == 0 else r" \cdot s" if power == 1 else rf" \cdot s^{{{power}}}"
            sign = "" if index == 0 else (" + " if coefficient >= 0 else " - ")
            terms.append(f"{sign}{abs(coefficient) if index else coefficient:.3g}{variable}")
        return f"${''.join(terms)}$"

    @property
    def _usable(self) -> np.ndarray:
        """Mask of the scales with a positive, finite factor and a finite uncertainty on it."""
        factors, sigmas = self.suppression_factors, self.suppression_factor_sigmas
        return (factors > 0) & np.isfinite(factors) & np.isfinite(sigmas)

    def _fit_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collect the scale, the reciprocal factor and its standard deviation, at the usable scales."""
        usable = self._usable
        return self.scales[usable], self.inverse_factors[usable], self.inverse_factor_sigmas[usable]

    def _fit(self) -> tuple[np.poly1d, np.ndarray] | None:
        """Fit the weighted polynomial and the covariance of its coefficients, ``None`` if unfittable."""
        x, y, sigma = self._fit_arrays()
        if x.size < self.degree + 1:
            return None
        coefficients, covariance = np.polyfit(x, y, self.degree, w=1 / sigma, cov="unscaled")
        return np.poly1d(coefficients), covariance


@dataclass
class NoiseScaleScan:
    """A :class:`LambdaSimulation` rerun with :attr:`mechanisms` scaled by a common factor.

    Each scale is one whole suppression factor. The base model is the one :attr:`simulation`
    already carries; it is read rather than modified, and each scale starts again from it rather
    than from the previous one.
    """

    simulation: LambdaSimulation
    """The simulation rerun at each scale. Only its noise model is replaced."""

    mechanisms: Sequence[Mechanism]
    """The mechanisms to scale, typically all of :attr:`~iqm.qecs.error_model.NoiseModel.mechanisms`.

    A mechanism the model carries but this omits stays at its measured value, which is how a scan
    holds part of the device fixed.
    """

    scales: Sequence[float] = DEFAULT_SCALES
    """Multipliers applied to each of :attr:`mechanisms`, sorted on construction."""

    degree: int = 2
    """Order of the polynomial fitted to the result, passed to :attr:`NoiseScaleScanData.degree`."""

    def __post_init__(self) -> None:
        """Sort the scales and check the scan describes a curve that can be fitted.

        Raises:
            ValueError: If no mechanism is given, if a scale is repeated, not positive, or shares a
                label with another, or if there are fewer scales than the polynomial has coefficients.

        """
        if not self.mechanisms:
            raise ValueError("A noise scan needs at least one mechanism to scale.")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError(f"Every scale multiplies a noise rate and has to be positive, got {list(self.scales)}.")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError(f"Each scale may appear once, got {sorted(self.scales)}.")
        # Distinct scales can still render to one label, and analyze reassembles by label, so two
        # points would silently merge into one.
        labels = [f"{scale:g}" for scale in self.scales]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Each scale needs its own label, but {sorted(self.scales)} render to {sorted(labels)}.")
        if len(self.scales) < self.degree + 1:
            raise ValueError(
                f"A degree {self.degree} fit has {self.degree + 1} coefficients and cannot be taken "
                f"on {len(self.scales)} scales."
            )
        self.scales = sorted(self.scales)

    @property
    def base_model(self) -> NoiseModel:
        """The operating point the scan is taken around, the model :attr:`simulation` carries.

        Raises:
            ValueError: If the simulation carries no model, which its own guard already rejects.

        """
        model = self.simulation.options.noise_model
        if model is None:
            raise ValueError("A noise scan perturbs a model, and this simulation carries none.")
        return model

    def models(self) -> list[NoiseModel]:
        """Build the perturbed model of each scale.

        Each model is labeled by its scale. The label is what a task carries in its metadata and
        therefore what :meth:`MemorySimulation.analyze` reassembles the model axis by, so two models
        sharing a label would collapse onto one point and silently lose the rest.

        Returns:
            One model per scale, in increasing order of scale, leaving :attr:`base_model` unchanged.

        """
        base = self.base_model
        models = []
        for scale in self.scales:
            model = scale_noise_model_uniformly(base, self.mechanisms, scale)
            model.label = f"{base.label} x{scale:g}"
            models.append(model)
        return models

    def simulations(self) -> list[LambdaSimulation]:
        """Build the simulation run at each scale.

        Returns:
            One simulation per scale, differing from :attr:`simulation` by the noise model alone.

        """
        return [self.simulation.with_noise_model(model) for model in self.models()]

    def run(
        self,
        *,
        num_workers: int = 4,
        max_shots: int = 2_000_000,
        max_errors: int = 40_000,
    ) -> NoiseScaleScanData:
        """Run every scale and collect the suppression factors into one curve.

        Every scale and distance goes into a single :func:`sinter.collect`, swept over the model and
        the distance together, rather than one collection per scale. Worker start-up is then paid
        once, and sinter balances the slow large-distance tasks against the fast small ones across
        the whole pool instead of within a scale.

        Args:
            num_workers: Worker processes passed to :func:`sinter.collect`.
            max_shots: Maximum shots per distance, at every scale.
            max_errors: Maximum logical errors per distance, at every scale.

        Returns:
            The factor at each scale, with the fit through them.

        """
        models = self.models()
        tasks = [
            memory.generate_task(code=memory.code)
            for model in models
            for memory in self.simulation.with_noise_model(model).memory_simulations
        ]
        decoder = resolve_decoder(self.simulation.options.decoder)
        stats = sinter.collect(
            num_workers=num_workers,
            max_shots=max_shots,
            max_errors=max_errors,
            tasks=tasks,
            custom_decoders={decoder.name: decoder},
        )
        # Any memory simulation analyzes the same: both axes come from each task's own metadata.
        data = self.simulation.memory_simulations[0].analyze(stats, [NOISE_MODEL.name, DISTANCE.name])
        points = [LambdaSimulationData(memory=data.select(NOISE_MODEL.name, model.label)) for model in models]
        return NoiseScaleScanData(scales=np.array(self.scales, dtype=float), points=points, degree=self.degree)
