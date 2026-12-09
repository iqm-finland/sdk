# Copyright 2022 IQM Quantum Computers Oyj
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

"""Zero-noise extrapolation: amplify the noise by global folding, then extrapolate to zero noise."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np

from iqm.pulse import Circuit

from .zne_modifiers import ACHIEVED_SCALE_FACTOR_KEY, fold_global_pulse
from .zne_processors import extrapolate_at_zero
from ..circuits import CircuitVariant, TargetCircuit
from ..technique import Estimation, TargetEstimate, Technique

if TYPE_CHECKING:
    from ..observables import ObservableSet

MIN_FIT_POINTS = 2
"""Fewest noise factors an extrapolation can be fitted through."""

LARGE_NOISE_FACTOR = 10
"""Noise factor past which :class:`ZNE` warns that the amplified circuits are likely to be pure noise."""


@dataclass(frozen=True, kw_only=True)
class NoiseAmplifiedVariant(CircuitVariant):
    """A target circuit with its noise amplified by global folding."""

    noise_factor: int | float
    """Noise factor the variant realizes, which the extrapolation is fitted against. A partial fold discretizes
    it, so it can differ from the factor :class:`ZNE` asked for."""


@dataclass(frozen=True)
class ZNE(Technique):
    """Configuration of zero-noise extrapolation: which noise factors are executed.

    Each factor is realized by folding the target, exactly for the odd integers and only approximately
    otherwise; see :func:`~iqm.error_reduction_tools.zne.zne_modifiers.fold_global_pulse`.
    """

    noise_factors: tuple[int | float, ...] = (1, 3, 5)
    """Noise factors to execute, in increasing order, starting at 1. Odd integers are realized exactly; the
    factor a variant actually realizes is recorded in :attr:`NoiseAmplifiedVariant.noise_factor`."""

    weight_by: Literal["two_qubit_gates", "all_gates"] = "two_qubit_gates"
    """Which gates a partial fold matches its fraction on, see
    :func:`~iqm.error_reduction_tools.zne.zne_modifiers.fold_global_pulse`. Unused when every noise factor is an
    odd integer."""

    def __post_init__(self) -> None:
        """Validate the noise factors and the weighting."""
        factors = tuple(self.noise_factors)
        if len(factors) < MIN_FIT_POINTS:
            raise ValueError(f"At least {MIN_FIT_POINTS} noise factors are needed for a fit, got {factors}.")
        if factors[0] != 1 or list(factors) != sorted(set(factors)):
            raise ValueError(f"Noise factors must start at 1 and strictly increase, got {factors}.")
        object.__setattr__(self, "noise_factors", factors)
        if self.weight_by not in ("two_qubit_gates", "all_gates"):
            raise ValueError(f"Unknown weight_by {self.weight_by!r}. Expected 'two_qubit_gates' or 'all_gates'.")

        if factors[-1] > LARGE_NOISE_FACTOR:
            warnings.warn(
                f"The largest noise factor is {factors[-1]:g}. Depending on the target circuit, this might "
                f"lead to pure noise. Check that this is intended.",
                stacklevel=2,
            )

    def build_variants(self, target: TargetCircuit, observables: ObservableSet) -> tuple[NoiseAmplifiedVariant, ...]:
        """Fold the target once per noise factor.

        Args:
            target: The target, without variants.
            observables: The observables. Folding does not depend on them.

        Returns:
            One variant per noise factor, variant 0 being the target itself, each carrying the factor it
            realizes rather than the one that was requested.

        Raises:
            ValueError: If two requested noise factors discretize onto the same realized factor.

        """
        variants = []
        for index, factor in enumerate(self.noise_factors):
            circuit, realized = _amplified(target.circuit, factor, self.weight_by)
            variants.append(
                NoiseAmplifiedVariant(
                    target_index=target.target_index,
                    variant_index=index,
                    circuit=circuit,
                    noise_factor=realized,
                )
            )
        _reject_collapsed_factors(
            self.noise_factors, [variant.noise_factor for variant in variants], target.target_index
        )
        return tuple(variants)


@dataclass(frozen=True)
class ZNEDiagnostics:
    """How the extrapolation of one target was obtained, per Pauli term."""

    variant_indices: tuple[int, ...]
    """Indices of the variants that were fitted."""

    noise_factors: np.ndarray
    """Noise factor of each fitted variant, shape ``(num_fitted,)``."""

    pauli_terms: tuple[str, ...]
    """Label of each Pauli term."""

    measured: np.ndarray
    """Measured value of each Pauli term at each fitted noise factor, shape ``(num_fitted, num_terms)``."""

    extrapolated: np.ndarray
    """Value of each Pauli term at zero noise, shape ``(num_terms,)``."""

    fit_parameters: tuple[tuple[float, ...], ...]
    """Fit parameters of each Pauli term, as :func:`~iqm.error_reduction_tools.zne.zne_processors.fit_curve` reads
    them."""

    extrapolation_type: Literal["Poly", "Exp"]
    """The fitted model."""

    degree: int | None
    """Polynomial degree, ``None`` for Richardson extrapolation or an exponential fit."""

    num_executed_factors: int
    """Number of executed noise factors, which can exceed the fitted ones."""


@dataclass(frozen=True)
class ZNEEstimation(Estimation):
    """Extrapolation settings of zero-noise extrapolation. Can be changed after execution.

    Every Pauli term is fitted separately against the noise factors, and the observables are combined from the values
    at zero noise.

    The fitted points are selected by variant index, which means the same thing for every target: variant ``i`` is
    the one built for :attr:`ZNE.noise_factors` ``[i]``. The factor that variant realized can differ from target to
    target, since a partial fold discretizes it against the gates of that particular circuit, and each target is
    fitted against its own realized factors.
    """

    extrapolation_type: Literal["Poly", "Exp"] = "Poly"
    """``"Poly"`` for a polynomial fit, ``"Exp"`` for ``a * exp(b * x)``."""

    degree: int | None = None
    """Degree of the polynomial. ``None`` uses one less than the number of fitted points (Richardson extrapolation).
    Must be ``None`` for an exponential fit."""

    variant_indices: Sequence[int] | None = None
    """Indices of the variants to fit, i.e. positions in :attr:`ZNE.noise_factors`, or ``None`` for all of them.
    ``(0, 1, 3)`` fits the first, second and fourth noise factors of every target."""

    def __post_init__(self) -> None:
        """Reject contradictory settings early."""
        if self.extrapolation_type not in ("Poly", "Exp"):
            raise ValueError(f"Unknown extrapolation_type {self.extrapolation_type!r}. Expected 'Poly' or 'Exp'.")
        if self.extrapolation_type == "Exp" and self.degree is not None:
            raise ValueError("An exponential fit has no degree. Set degree=None.")
        if self.degree is not None and self.degree < 1:
            raise ValueError(f"The degree must be at least 1, got {self.degree}.")
        if self.variant_indices is not None:
            selected = tuple(self.variant_indices)
            if any(isinstance(index, bool) or not isinstance(index, int) for index in selected):
                raise ValueError(f"Variant indices must be integers, got {selected}.")
            if any(index < 0 for index in selected):
                raise ValueError(f"Variant indices must not be negative, got {selected}.")
            if len(selected) < MIN_FIT_POINTS or len(set(selected)) != len(selected):
                raise ValueError(f"Select at least {MIN_FIT_POINTS} distinct variant indices, got {selected}.")
            object.__setattr__(self, "variant_indices", selected)

    def accepts(self, technique: Technique) -> bool:
        """Return whether the technique is :class:`ZNE`."""
        return isinstance(technique, ZNE)

    def estimate(self, target: TargetCircuit, term_values: np.ndarray, observables: ObservableSet) -> TargetEstimate:
        """Extrapolate every Pauli term to zero noise and combine them into the observables.

        Args:
            target: The planned target, whose variants are :class:`NoiseAmplifiedVariant`.
            term_values: Measured value of each Pauli term of each variant, shape ``(num_variants, num_terms)``.
            observables: The observables.

        Returns:
            The estimate, with :class:`ZNEDiagnostics`.

        Raises:
            ValueError: If a selected variant index is out of range for the target, if two variants realized
                the same noise factor, or if a polynomial degree is too high.

        """
        factors = [_noise_factor(variant) for variant in target.variants()]
        if self.variant_indices is None:
            selected = tuple(range(len(factors)))
        else:
            selected = tuple(self.variant_indices)
            out_of_range = [index for index in selected if index >= len(factors)]
            if out_of_range:
                raise ValueError(
                    f"Variant indices {out_of_range} are out of range. Target {target.target_index} has "
                    f"{len(factors)} variants, so the valid indices are 0 to {len(factors) - 1}."
                )
        x = np.asarray([factors[index] for index in selected], dtype=float)
        # A fit needs one point per noise factor. Two variants on the same factor are a repeated measurement,
        # which the fit would read as an extra degree of freedom it does not have.
        if len(set(x.tolist())) != len(x):
            raise ValueError(f"The fitted variants must realize distinct noise factors, got {x.tolist()}.")
        measured = np.asarray(term_values, dtype=float)[list(selected)]

        extrapolated = np.empty(observables.num_terms, dtype=float)
        parameters: list[tuple[float, ...]] = []
        for column in range(observables.num_terms):
            value, fit = extrapolate_at_zero(
                x.tolist(), measured[:, column].tolist(), extrapolation_type=self.extrapolation_type, degree=self.degree
            )
            extrapolated[column] = value
            parameters.append(tuple(fit))
        _warn_on_unphysical_terms(extrapolated, observables.pauli_terms)

        diagnostics = ZNEDiagnostics(
            variant_indices=selected,
            noise_factors=x,
            pauli_terms=observables.pauli_terms,
            measured=measured,
            extrapolated=extrapolated,
            fit_parameters=tuple(parameters),
            extrapolation_type=self.extrapolation_type,
            degree=self.degree,
            num_executed_factors=len(factors),
        )
        return TargetEstimate(values=observables.combine(extrapolated), diagnostics=diagnostics)


def _amplified(
    circuit: Circuit, noise_factor: int | float, weight_by: Literal["two_qubit_gates", "all_gates"]
) -> tuple[Circuit, int | float]:
    """Fold a circuit to the given noise factor, with the factor the fold realized."""
    if noise_factor == 1:
        return circuit, 1
    folded = fold_global_pulse(circuit, noise_factor, weight_by=weight_by, name=f"{circuit.name}_nf{noise_factor}")
    if not isinstance(folded, Circuit):
        raise TypeError(f"Folding returned a {type(folded).__name__}, not a Circuit.")
    return folded, (folded.metadata or {}).get(ACHIEVED_SCALE_FACTOR_KEY, noise_factor)


def _reject_collapsed_factors(
    requested: Sequence[int | float], realized: Sequence[int | float], target_index: int
) -> None:
    """Refuse noise factors that a partial fold discretized onto the same realized factor."""
    if len(set(realized)) == len(realized):
        return
    collapsed = sorted({value for value in realized if list(realized).count(value) > 1})
    mapping = ", ".join(f"{asked:g} -> {got:g}" for asked, got in zip(requested, realized))
    raise ValueError(
        f"Target {target_index}: partial folding discretized these noise factors onto the repeated realized "
        f"factors {collapsed}: {mapping}. Space the requested factors further apart, or split targets with "
        f"different gate counts into separate workflows."
    )


def _noise_factor(variant: CircuitVariant) -> int | float:
    """Read the noise factor of a variant built by :class:`ZNE`."""
    if not isinstance(variant, NoiseAmplifiedVariant):
        raise TypeError(f"Variant {variant.variant_index} is a {type(variant).__name__}, not a NoiseAmplifiedVariant.")
    return variant.noise_factor


def _warn_on_unphysical_terms(extrapolated: np.ndarray, labels: Sequence[str]) -> None:
    """Warn about Pauli terms extrapolated outside ``[-1, 1]``."""
    outside = [f"{label!r} = {value:+.4g}" for label, value in zip(labels, extrapolated) if abs(value) > 1.0]
    if outside:
        warnings.warn(
            f"These Pauli terms extrapolated outside [-1, 1], which a Pauli expectation value cannot be: "
            f"{', '.join(outside)}.",
            stacklevel=5,
        )
