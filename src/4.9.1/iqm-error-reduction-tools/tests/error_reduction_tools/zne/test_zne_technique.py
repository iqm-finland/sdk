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

from dataclasses import replace
import warnings

from iqm.error_reduction_tools.cdr import CDR
from iqm.error_reduction_tools.circuits import CircuitVariant, TargetCircuit
from iqm.error_reduction_tools.observables import ObservableSet
from iqm.error_reduction_tools.zne import (
    ACHIEVED_SCALE_FACTOR_KEY,
    ZNE,
    NoiseAmplifiedVariant,
    ZNEDiagnostics,
    ZNEEstimation,
)
import numpy as np
import pytest

from .helpers import PARTIAL_FOLD_WARNING, chain, cz_ladder, fold
from ..builders import bell_circuit

OBSERVABLES = ObservableSet.build(["ZZ", [(0.5, "ZI"), (0.5, "IZ"), (1.0, "II")]])


def _target(noise_factors, target_circuit=None, target_index=0, **settings):
    target = TargetCircuit(target_index=target_index, circuit=target_circuit or bell_circuit())
    variants = _build_quietly(ZNE(noise_factors=noise_factors, **settings), target)
    return replace(target, circuit_variants=variants)


def _gates(circuit):
    return [operation for operation in circuit.instructions if operation.name != "measure"]


def _build_quietly(technique, target):
    """Build the variants, ignoring the warning a partial fold raises."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=PARTIAL_FOLD_WARNING)
        return technique.build_variants(target, OBSERVABLES)


def _operations(target_circuit):
    """Name, locus and rounded prx arguments of every operation, in order."""
    return [
        (
            operation.name,
            operation.locus,
            round(operation.args.get("angle", 0.0), 12),
            round(operation.args.get("phase", 0.0), 12),
        )
        for operation in target_circuit.instructions
    ]


class TestZNE:
    @pytest.mark.parametrize(
        ("factors", "message"),
        [
            ((1,), "At least 2"),
            ((3, 5), "start at 1"),
            ((1, 5, 3), "strictly increase"),
            ((1, 1), "strictly increase"),
        ],
    )
    def test_invalid_noise_factors_are_rejected(self, factors, message):
        """Test that too few, repeated, unordered or not starting at 1 noise factors are rejected."""
        with pytest.raises(ValueError, match=message):
            ZNE(noise_factors=factors)

    def test_an_unknown_weighting_is_rejected_at_construction(self):
        """Test that weight_by is checked when ZNE is built, not when the first fold runs."""
        with pytest.raises(ValueError, match="Unknown weight_by 'all gates'"):
            ZNE(weight_by="all gates")

    def test_each_variant_repeats_every_gate_noise_factor_times(self):
        """Test that each variant executes every gate of the target noise factor times."""
        target = _target((1, 3, 7))
        body = len(_gates(bell_circuit()))
        variants = target.variants()
        assert all(isinstance(variant, NoiseAmplifiedVariant) for variant in variants)
        assert [variant.noise_factor for variant in variants] == [1, 3, 7]
        assert [len(_gates(variant.circuit)) for variant in variants] == [body, 3 * body, 7 * body]
        assert variants[0].circuit == target.circuit
        # Budgets are left to the workflow.
        assert all(variant.shots is None and variant.num_instances is None for variant in variants)

    @pytest.mark.parametrize("factors", [(1, 3, 5), (1, 2, 4), (1, 1 + 2 / 3, 3)])
    def test_the_variants_are_the_circuits_folding_produces(self, factors):
        """Test that each variant is exactly what fold_global_pulse makes of the target at that factor."""
        target_circuit = chain()
        target = TargetCircuit(target_index=0, circuit=target_circuit)

        variants = _build_quietly(ZNE(noise_factors=factors), target)

        assert len(variants) == len(factors)
        for variant, factor in zip(variants, factors):
            # Noise factor 1 is the target itself, so there is nothing for folding to produce.
            expected = target_circuit if factor == 1 else fold(target_circuit, factor)
            assert _operations(variant.circuit) == _operations(expected)
            realized = (expected.metadata or {}).get(ACHIEVED_SCALE_FACTOR_KEY, 1)
            assert variant.noise_factor == pytest.approx(realized)

    def test_a_variant_carries_the_noise_factor_its_partial_fold_realized(self):
        """Test that a non-odd-integer noise factor is recorded as the factor the fold realized."""
        target = TargetCircuit(target_index=0, circuit=bell_circuit())
        body = len(_gates(bell_circuit()))

        variants = _build_quietly(ZNE(noise_factors=(1, 2), weight_by="all_gates"), target)

        assert [variant.noise_factor for variant in variants] == [1, 2.0]
        assert [len(_gates(variant.circuit)) for variant in variants] == [body, 2 * body]

    def test_a_discretized_factor_is_recorded_as_the_one_it_landed_on(self):
        """Test that a request the fold cannot reach is recorded as what it reached instead."""
        target = TargetCircuit(target_index=0, circuit=bell_circuit())

        # bell has a single cz gate, so weighting by two-qubit gates can only fold all of it or none of it.
        variants = _build_quietly(ZNE(noise_factors=(1, 2)), target)

        assert [variant.noise_factor for variant in variants] == [1, 3.0]

    def test_noise_factors_that_collapse_onto_the_same_realized_factor_are_rejected(self):
        """Test that requests discretized onto one realized factor are refused before execution."""
        target = TargetCircuit(target_index=0, circuit=bell_circuit())

        with pytest.raises(ValueError, match="discretized these noise factors onto the repeated realized factors"):
            _build_quietly(ZNE(noise_factors=(1, 1.2, 1.5)), target)

    def test_the_collision_error_names_the_target_the_factors_and_a_remedy(self):
        """Test that the error carries what the user needs: which target, which requests, what to do."""
        # Four cz gates fold in quarters, so the reachable factors are 1, 1.5, 2, 2.5, ... Both 2 and 2.2
        # round onto 2.0, while 1 stays distinct.
        target = TargetCircuit(target_index=3, circuit=cz_ladder(4))

        with pytest.raises(ValueError) as caught:
            _build_quietly(ZNE(noise_factors=(1, 2, 2.2)), target)

        message = str(caught.value)
        assert "Target 3" in message
        assert "2.2 -> 2" in message
        assert "[2.0]" in message
        assert "separate workflows" in message

    @pytest.mark.parametrize("factors", [(1, 3, 11), (1, 25), (1, 3, 10.5)])
    def test_a_noise_factor_past_the_useful_range_warns(self, factors):
        """Test that a very large noise factor warns that the amplified circuit is likely to be pure noise."""
        with pytest.warns(UserWarning, match="might lead to pure noise"):
            ZNE(noise_factors=factors)

    @pytest.mark.parametrize("factors", [(1, 3, 5), (1, 3, 7, 9), (1, 3, 10)])
    def test_a_noise_factor_within_the_useful_range_does_not_warn(self, factors):
        """Test that the warning is reserved for factors past the threshold."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ZNE(noise_factors=factors)

        assert [str(warning.message) for warning in caught] == []

    def test_a_target_already_carrying_a_scale_factor_does_not_mislabel_variant_zero(self):
        """Test that noise factor 1 is recorded as 1 even when the target carries a folded circuit's metadata."""
        circuit = replace(bell_circuit(), metadata={ACHIEVED_SCALE_FACTOR_KEY: 5.0})
        target = TargetCircuit(target_index=0, circuit=circuit)

        variants = ZNE(noise_factors=(1, 3)).build_variants(target, OBSERVABLES)

        assert [variant.noise_factor for variant in variants] == [1, 3.0]


class TestZNEEstimation:
    @pytest.mark.parametrize(
        ("estimation", "curve"),
        [
            (ZNEEstimation(degree=1), lambda x, a: a - 0.05 * x),
            (ZNEEstimation(), lambda x, a: a - 0.1 * x + 0.01 * x**2),
            (ZNEEstimation(extrapolation_type="Exp"), lambda x, a: a * np.exp(-0.2 * x)),
        ],
    )
    @pytest.mark.parametrize("at_zero", [(0.9, -0.3, 0.6), (0.4, 0.2, -0.8)])
    def test_data_on_the_model_extrapolates_to_its_value_at_zero(self, estimation, curve, at_zero):
        """Test that data lying on the fitted model extrapolates to its value at zero."""
        target = _target((1, 3, 5))
        x = np.array([1.0, 3.0, 5.0])
        measured = np.stack([curve(x, a) for a in at_zero], axis=1)
        estimate = estimation.estimate(target, measured, OBSERVABLES)
        assert estimate.values.shape == (2,)
        assert estimate.values.dtype == np.float64
        np.testing.assert_allclose(estimate.diagnostics.extrapolated, at_zero, atol=1e-6)
        expected = OBSERVABLES.combine(np.array(at_zero))
        np.testing.assert_allclose(estimate.values, expected, atol=1e-6)

    def test_selected_variant_indices_ignore_the_others(self):
        """Test that only the variants at the selected indices are fitted."""
        target = _target((1, 3, 5, 7))
        measured = np.array([[0.8, 0.8, 0.8], [0.6, 0.6, 0.6], [0.4, 0.4, 0.4], [-5.0, -5.0, -5.0]])
        estimate = ZNEEstimation(degree=1, variant_indices=(0, 1, 2)).estimate(target, measured, OBSERVABLES)
        diagnostics = estimate.diagnostics
        assert isinstance(diagnostics, ZNEDiagnostics)
        assert diagnostics.variant_indices == (0, 1, 2)
        assert diagnostics.num_executed_factors == 4
        np.testing.assert_allclose(diagnostics.extrapolated, [0.9, 0.9, 0.9])

    def test_a_non_contiguous_selection_picks_exactly_those_variants(self):
        """Test that the indices select positionally, skipping the ones left out."""
        target = _target((1, 3, 5, 7))
        measured = np.array([[0.8, 0.8, 0.8], [-5.0, -5.0, -5.0], [0.4, 0.4, 0.4], [0.2, 0.2, 0.2]])

        estimate = ZNEEstimation(degree=1, variant_indices=(0, 2, 3)).estimate(target, measured, OBSERVABLES)

        assert estimate.diagnostics.variant_indices == (0, 2, 3)
        np.testing.assert_allclose(estimate.diagnostics.noise_factors, [1.0, 5.0, 7.0])

    def test_an_out_of_range_variant_index_and_excess_degree_are_rejected(self):
        """Test that an index past the last variant and a too high degree are rejected."""
        target = _target((1, 3))
        measured = np.zeros((2, 3))
        with pytest.raises(ValueError, match=r"Variant indices \[5\] are out of range. Target 0 has 2 variants"):
            ZNEEstimation(variant_indices=(0, 5)).estimate(target, measured, OBSERVABLES)
        with pytest.raises(ValueError, match="degree of the polynomial is too high"):
            ZNEEstimation(degree=2).estimate(target, measured, OBSERVABLES)

    def test_unphysical_extrapolation_warns(self):
        """Test that a Pauli term extrapolated outside [-1, 1] warns."""
        measured = np.array([[0.9, 0.0, 0.0], [0.5, 0.0, 0.0]])
        with pytest.warns(UserWarning, match="'ZZ' = \\+1.1"):
            ZNEEstimation(degree=1).estimate(_target((1, 3)), measured, OBSERVABLES)

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"extrapolation_type": "Exp", "degree": 1}, "no degree"),
            ({"variant_indices": (0, 0)}, "distinct variant indices"),
            ({"variant_indices": (0,)}, "at least 2 distinct variant indices"),
            ({"variant_indices": (0, 1.0)}, "must be integers"),
            ({"variant_indices": (0, True)}, "must be integers"),
            ({"variant_indices": (0, -1)}, "must not be negative"),
            ({"extrapolation_type": "Linear"}, "Unknown extrapolation_type 'Linear'"),
            ({"degree": 0}, "degree must be at least 1, got 0"),
        ],
    )
    def test_invalid_settings_are_rejected(self, settings, message):
        """Test that contradictory or unknown settings are rejected."""
        with pytest.raises(ValueError, match=message):
            ZNEEstimation(**settings)

    def test_one_selection_serves_targets_that_realized_different_factors(self):
        """Test the case variant indices exist for: targets of different depth under one ZNE and one selection.

        Three cz gates discretize scale factor 2 onto 1 + 2*2/3, four cz gates onto exactly 2.0, so no
        selection by realized factor value could name both. By index, (0, 1) names both.
        """
        shallow = _target((1, 2, 3), cz_ladder(3), target_index=0)
        deep = _target((1, 2, 3), cz_ladder(4), target_index=1)
        assert [variant.noise_factor for variant in shallow.variants()] == [1, pytest.approx(1 + 4 / 3), 3]
        assert [variant.noise_factor for variant in deep.variants()] == [1, pytest.approx(2.0), 3]

        # Selecting a strict subset, so an ignored selection would fit variant 2 as well and be caught.
        estimation = ZNEEstimation(degree=1, variant_indices=(0, 1))
        measured = np.array([[0.8, 0.8, 0.8], [0.6, 0.6, 0.6], [-5.0, -5.0, -5.0]])
        shallow_estimate = estimation.estimate(shallow, measured, OBSERVABLES)
        deep_estimate = estimation.estimate(deep, measured, OBSERVABLES)

        # One selection, but each target is fitted against the factors its own folds realized.
        np.testing.assert_allclose(shallow_estimate.diagnostics.noise_factors, [1.0, 1 + 4 / 3])
        np.testing.assert_allclose(deep_estimate.diagnostics.noise_factors, [1.0, 2.0])
        assert shallow_estimate.diagnostics.variant_indices == deep_estimate.diagnostics.variant_indices == (0, 1)

    def test_variants_realizing_the_same_noise_factor_are_rejected(self):
        """Test that two variants on one noise factor are refused rather than fitted as two points."""
        variants = tuple(
            NoiseAmplifiedVariant(target_index=0, variant_index=index, circuit=bell_circuit(), noise_factor=1)
            for index in range(2)
        )
        target = TargetCircuit(target_index=0, circuit=bell_circuit(), circuit_variants=variants)

        with pytest.raises(ValueError, match="distinct noise factors"):
            ZNEEstimation().estimate(target, np.zeros((2, 3)), OBSERVABLES)

    def test_variants_not_built_by_zne_are_rejected(self):
        """Test that variants not built by ZNE are rejected."""
        variants = tuple(CircuitVariant(target_index=0, variant_index=i, circuit=bell_circuit()) for i in range(2))
        target = TargetCircuit(target_index=0, circuit=bell_circuit(), circuit_variants=variants)
        with pytest.raises(TypeError, match="not a NoiseAmplifiedVariant"):
            ZNEEstimation().estimate(target, np.zeros((2, 3)), OBSERVABLES)

    def test_accepts_only_zne(self):
        """Test that ZNEEstimation accepts ZNE and not CDR."""
        assert ZNEEstimation().accepts(ZNE())
        assert not ZNEEstimation().accepts(CDR())
