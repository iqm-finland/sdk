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

"""Helpers shared by the ZNE tests: the chain circuit, the partial-fold warning, and a folder that mutes it."""

import math
import warnings

from iqm.error_reduction_tools.zne.zne_modifiers import fold_global_pulse

from iqm.pulse import Circuit as PulseCircuit
from iqm.pulse import CircuitOperation

PARTIAL_FOLD_WARNING = r"Scale factor \S+ is not an odd integer"
"""Start of the warning a partial fold raises, as a pattern over the scale factor it names.

Defined once so that rewording the warning breaks one constant rather than every test that mutes it.
"""


def fold(circuit, scale_factor, **kwargs):
    """Fold without asserting on the partial-fold warning, which its own tests cover.

    Only that warning is muted, so anything else a fold raises still surfaces.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=PARTIAL_FOLD_WARNING)
        return fold_global_pulse(circuit, scale_factor, **kwargs)


def chain_operations():
    """Three cz gates on three distinct loci, so what each fold reaches is identifiable per locus.

    Shared, because the FOLD_PLANS table in test_zne_modifiers indexes into exactly this list, and
    test_zne_technique checks its variants against the folds of the same circuit.
    """
    return [
        CircuitOperation(name="prx", locus=("QB1",), args={"angle": math.pi / 2, "phase": 0.0}),
        CircuitOperation(name="cz", locus=("QB1", "QB2"), args={}),
        CircuitOperation(name="prx", locus=("QB2",), args={"angle": math.pi / 3, "phase": 0.2}),
        CircuitOperation(name="cz", locus=("QB2", "QB3"), args={}),
        CircuitOperation(name="prx", locus=("QB3",), args={"angle": math.pi / 4, "phase": 0.5}),
        CircuitOperation(name="cz", locus=("QB3", "QB4"), args={}),
        CircuitOperation(name="prx", locus=("QB4",), args={"angle": math.pi / 5, "phase": 0.8}),
        CircuitOperation(name="measure", locus=("QB1",), args={"key": "m_0"}),
    ]


def chain():
    """The chain circuit of :func:`chain_operations`."""
    return PulseCircuit(name="chain", instructions=tuple(chain_operations()))


def cz_ladder(num_cz, name=None):
    """A circuit with `num_cz` cz gates, measuring QB1 and QB2 whatever the count.

    The two qubits are fixed so that circuits of different depth share one ObservableSet and can be
    planned in a single workflow. The cz count is what sets the factors a partial fold can reach: with
    `weight_by="two_qubit_gates"`, scale factor 2 realizes 1 + 2*2/3 on three cz gates but exactly 2.0 on
    four, which is the case variant-index selection exists to serve.
    """
    gates = [CircuitOperation(name="prx", locus=("QB1",), args={"angle": math.pi / 2, "phase": 0.0})]
    for index in range(num_cz):
        gates.append(CircuitOperation(name="cz", locus=("QB1", "QB2"), args={}))
        gates.append(CircuitOperation(name="prx", locus=("QB2",), args={"angle": math.pi / 4, "phase": 0.1 * index}))
    measurements = [
        CircuitOperation(name="measure", locus=("QB1",), args={"key": "m_2_0_0"}),
        CircuitOperation(name="measure", locus=("QB2",), args={"key": "m_2_0_1"}),
    ]
    return PulseCircuit(name=name or f"ladder_{num_cz}cz", instructions=tuple(gates + measurements))
