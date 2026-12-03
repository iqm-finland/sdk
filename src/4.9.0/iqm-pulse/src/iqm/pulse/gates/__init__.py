# Copyright 2024 IQM Quantum Computers Oyj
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

"""Implementations of quantum gates.

The :class:`.GateImplementation` subclasses in this subpackage construct :class:`.TimeBox` instances to
implement specific native gates, using the calibration data that the class has been initialized with.
Each GateImplementation instance encapsulates the calibration data for a specific implementation of a specific
native gate acting on a specific locus.

Several different implementations and calibration schemes can be supported for a given gate,
each represented by its own GateImplementation subclass.
Likewise, a single GateImplementation subclass can be sometimes used to implement several different gates
through different calibration data.
"""

__all__ = [
    "CLIFFORDS_TO_EULER_DECOMPOSITION",
    "CZ_CRF",
    "DEFAULT_INTEGRATION_KEY",
    "DEFAULT_TIME_TRACE_KEY",
    "LRU_F0G1",
    "MOVE_CRF_CRF",
    "MOVE_SLEPIAN_CRF",
    "MOVE_TGSS_CRF",
    "RESET_FEEDBACK_KEY",
    "RESET_MEASUREMENT_KEY",
    "TWO_QUBIT_UNITARIES",
    "XYGATE_UNITARIES",
    "Barrier",
    "CCPRX_Composite",
    "CCPRX_Composite_DRAGCosineRiseFall",
    "CCPRX_Composite_DRAGGaussian",
    "CCRZ_Composite",
    "CZ_CRF_ACStarkCRF",
    "CZ_GaussianSmoothedSquare",
    "CZ_Slepian",
    "CZ_Slepian_ACStarkCRF",
    "CZ_Slepian_CRF",
    "CZ_TruncatedGaussianSmoothedSquare",
    "Constant_PRX_with_smooth_rise_fall",
    "CouplerFluxPulseQubitACStarkPulseGate",
    "CouplerMOVE_CRF",
    "CouplerMOVE_CRF_CRF",
    "Delay",
    "Fast_Measure_Constant",
    "FluxMultiplexer_SampleLinear",
    "FluxPulseGate",
    "FluxPulseGate_CRF_CRF",
    "FluxPulseGate_TGSS_CRF",
    "FluxPulse_SmoothConstant_SmoothConstant",
    "Measure_Constant",
    "Measure_Constant_Qnd",
    "Measure_CosineRiseFall",
    "Measure_Factorizable",
    "Measure_SuperGaussianRiseFall",
    "MoveMarker",
    "Move_Measure_Composite",
    "NoAcquisition_Measure_Constant",
    "PRX_Cosine",
    "PRX_CustomWaveforms",
    "PRX_CustomWaveformsSX",
    "PRX_DRAGCosineRiseFall",
    "PRX_DRAGCosineRiseFallSX",
    "PRX_DRAGGaussian",
    "PRX_DRAGGaussianSX",
    "PRX_FastDrag",
    "PRX_FastDragSX",
    "PRX_HdDrag",
    "PRX_HdDragSX",
    "PRX_ModulatedDRAGCosineRiseFall",
    "PRX_Samples",
    "ProbePulse_CustomWaveforms",
    "PrxGateImplementation",
    "QBBias_Fast_Measure_Constant",
    "QBBias_Measure_Constant",
    "QBBias_Probe_Constant",
    "RZ_ACStarkShift_CosineRiseFall",
    "RZ_ACStarkShift_smoothConstant",
    "RZ_PRX_Composite",
    "RZ_Virtual",
    "Reset_Conditional",
    "Reset_F0G1_Composite",
    "Reset_Wait",
    "SXGate",
    "ScaledWaveformCancellation",
    "Shelved_Measure_Constant",
    "Shelved_Measure_CustomWaveforms",
    "TripleFluxPulseGate",
    "TripleFluxPulseGate_CRF_CRF_CRF",
    "TripleFluxPulseGate_Slepian_CRF_CRF",
    "TwoQubitGate",
    "UGate",
    "XYGate",
    "apply_move_gate_phase_corrections",
    "expose_implementation",
    "get_implementation_class",
    "get_unitary_prx",
    "get_unitary_rz",
    "get_unitary_u",
    "multiplex",
    "register_implementation",
    "register_operation",
    "round_to_granularity",
    "split_flat_top_part_into_granular_parts",
]

import copy

from iqm.pulse.gate_implementation import CompositeGate, GateImplementation
from iqm.pulse.quantum_ops import QuantumOp

from .barrier import Barrier
from .conditional import (
    CCPRX_Composite,
    CCPRX_Composite_DRAGCosineRiseFall,
    CCPRX_Composite_DRAGGaussian,
    CCVirtualRZ_Composite,
)
from .coupler_move import CouplerMOVE_CRF, CouplerMOVE_CRF_CRF
from .cz import (
    CZ_CRF,
    CouplerFluxPulseQubitACStarkPulseGate,
    CZ_CRF_ACStarkCRF,
    CZ_GaussianSmoothedSquare,
    CZ_Slepian,
    CZ_Slepian_ACStarkCRF,
    CZ_Slepian_CRF,
    CZ_TruncatedGaussianSmoothedSquare,
    FluxPulse_SmoothConstant_SmoothConstant,
    FluxPulseGate,
    FluxPulseGate_CRF_CRF,
    FluxPulseGate_TGSS_CRF,
    TripleFluxPulseGate,
    TripleFluxPulseGate_CRF_CRF_CRF,
    TripleFluxPulseGate_Slepian_CRF_CRF,
    round_to_granularity,
    split_flat_top_part_into_granular_parts,
)
from .default_gates import _implementation_library, _quantum_ops_library
from .delay import Delay
from .drive_crosstalk_cancellation import ScaledWaveformCancellation
from .enums import TWO_QUBIT_UNITARIES, XYGATE_UNITARIES, TwoQubitGate, XYGate
from .flux_multiplexer import FluxMultiplexer_SampleLinear
from .lru import LRU_F0G1
from .measure import (
    DEFAULT_INTEGRATION_KEY,
    DEFAULT_TIME_TRACE_KEY,
    DDROP_Measure_Reset_Constant,
    Fast_Measure_Constant,
    Measure_Constant,
    Measure_Constant_Qnd,
    Measure_CosineRiseFall,
    Measure_Factorizable,
    Measure_SuperGaussianRiseFall,
    Move_Measure_Composite,
    NoAcquisition_Measure_Constant,
    ProbePulse_CustomWaveforms,
    QBBias_Fast_Measure_Constant,
    QBBias_Measure_Constant,
    QBBias_Probe_Constant,
    Shelved_Measure_Constant,
    Shelved_Measure_CustomWaveforms,
    multiplex,
)
from .move import MOVE_CRF_CRF, MOVE_SLEPIAN_CRF, MOVE_TGSS_CRF, MoveMarker, apply_move_gate_phase_corrections
from .prx import (
    Constant_PRX_with_smooth_rise_fall,
    PRX_Cosine,
    PRX_CustomWaveforms,
    PRX_CustomWaveformsSX,
    PRX_DRAGCosineRiseFall,
    PRX_DRAGCosineRiseFallSX,
    PRX_DRAGGaussian,
    PRX_DRAGGaussianSX,
    PRX_FastDrag,
    PRX_FastDragSX,
    PRX_HdDrag,
    PRX_HdDragSX,
    PRX_ModulatedDRAGCosineRiseFall,
    PRX_Samples,
    PrxGateImplementation,
    get_unitary_prx,
)
from .reset import RESET_FEEDBACK_KEY, RESET_MEASUREMENT_KEY, Reset_Conditional, Reset_F0G1_Composite, Reset_Wait
from .rz import (
    RZ_ACStarkShift_CosineRiseFall,
    RZ_ACStarkShift_smoothConstant,
    RZ_PRX_Composite,
    RZ_Virtual,
    get_unitary_rz,
)
from .sx import SXGate
from .u import CLIFFORDS_TO_EULER_DECOMPOSITION, UGate, get_unitary_u

_exposed_implementations: dict[str, type[GateImplementation]] = {
    cls.__name__: cls
    for cls in (
        Barrier,
        Constant_PRX_with_smooth_rise_fall,
        PRX_DRAGGaussian,
        PRX_DRAGCosineRiseFall,
        PRX_DRAGGaussianSX,
        PRX_DRAGCosineRiseFallSX,
        PRX_FastDragSX,
        PRX_FastDrag,
        PRX_HdDrag,
        PRX_HdDragSX,
        PRX_Samples,
        SXGate,
        UGate,
        RZ_PRX_Composite,
        RZ_Virtual,
        CZ_CRF_ACStarkCRF,
        CZ_Slepian_ACStarkCRF,
        CZ_GaussianSmoothedSquare,
        CZ_Slepian,
        CZ_Slepian_CRF,
        CZ_CRF,
        FluxPulse_SmoothConstant_SmoothConstant,
        CZ_TruncatedGaussianSmoothedSquare,
        FluxPulseGate_TGSS_CRF,
        FluxPulseGate_CRF_CRF,
        Measure_Constant,
        Measure_Constant_Qnd,
        Measure_CosineRiseFall,
        Measure_SuperGaussianRiseFall,
        Fast_Measure_Constant,
        Shelved_Measure_Constant,
        QBBias_Measure_Constant,
        QBBias_Fast_Measure_Constant,
        PRX_ModulatedDRAGCosineRiseFall,
        MOVE_CRF_CRF,
        MOVE_SLEPIAN_CRF,
        MOVE_TGSS_CRF,
        CouplerMOVE_CRF,
        CouplerMOVE_CRF_CRF,
        RZ_ACStarkShift_CosineRiseFall,
        RZ_ACStarkShift_smoothConstant,
        CCPRX_Composite,
        CCPRX_Composite_DRAGCosineRiseFall,
        CCPRX_Composite_DRAGGaussian,
        Reset_Conditional,
        Reset_F0G1_Composite,
        LRU_F0G1,
        TripleFluxPulseGate_CRF_CRF_CRF,
        TripleFluxPulseGate_Slepian_CRF_CRF,
        Move_Measure_Composite,
        DDROP_Measure_Reset_Constant,
        ScaledWaveformCancellation,
    )
}
"""These GateImplementations can be referred to in the configuration YAML."""


def get_implementation_class(class_name: str) -> type[GateImplementation] | None:
    """Get gate implementation class by class name."""
    return _exposed_implementations.get(class_name)


def expose_implementation(implementation: type[GateImplementation], overwrite: bool = False) -> None:
    """Add the given gate implementation to the list of known implementations.

    Args:
        implementation: GateImplementation to add so that it can be found with :func:`.get_implementation_class`.
        overwrite: If True, does not raise an error if implementation already exists.

    """
    name = implementation.__name__
    if name in _exposed_implementations and not overwrite and _exposed_implementations[name] is not implementation:
        raise ValueError(f"GateImplementation '{name}' has already been defined.")
    _exposed_implementations[name] = implementation


def _validate_implementation(
    op_name: str,
    impl_name: str,
    impl_class_name: str,
) -> None:
    """Check that canonical implementation names cannot be overridden.

    Args:
        op_name: Name of the operation.
        impl_name: Name of the new implementation.
        impl_class_name: Name of the GateImplementation class it maps to.

    Raises:
        ValueError: A canonical implementation name is being redefined.

    """
    default_implementations = _implementation_library.get(op_name, {})

    # check if the implementation name is canonical for this op
    if (impl_class := default_implementations.get(impl_name)) is not None:  # noqa: SIM102
        if impl_class_name != impl_class.__name__:
            raise ValueError(
                f"'{op_name}': '{impl_name}' is a reserved implementation name that refers to "
                f"'{impl_class.__name__}', and cannot be overridden. "
                "Consider renaming your implementation."
            )


def register_operation(
    operations: dict[str, QuantumOp],
    op: QuantumOp,
    overwrite: bool = False,
) -> None:
    """Register a new QuantumOp to the given operations table.

    Args:
        operations: Known operations, to which the new operation is added.
        op: Definition for the new operation.
        overwrite: If True, allows replacing an existing operation in ``operations``.

    Raises:
        ValueError: ``op.name`` exists in ``operations`` and ``overwrite==False``.
        ValueError: ``op.name`` is the name of a canonical operation in iqm-pulse.

    """
    if op.name in operations and not overwrite:
        raise ValueError(f"'{op.name}' already registered.")
    if op.name in _quantum_ops_library:
        raise ValueError(f"'{op.name}' conflicts with a canonical operation in iqm-pulse. Use a different name.")

    # make a deep copy since the dicts inside QuantumOp are mutable
    operations[op.name] = copy.deepcopy(op)


def register_implementation(
    operations: dict[str, QuantumOp],
    op_name: str,
    impl_name: str,
    impl_class: type[GateImplementation],
    *,
    set_as_default: bool = False,
    overwrite: bool = False,
) -> None:
    """Register a new GateImplementation.

    Args:
        operations: Known operations, to which the new implementation is added.
        op_name: Name of the operation under which the implementation is registered.
        impl_name: Name of the implementation to register.
        impl_class: Implementation class to register.
        set_as_default: Whether to set as the default implementation for ``op_name``.
        overwrite: If True, allows replacing an existing implementation.

    Raises:
        ValueError: ``op_name`` does not exist in ``operations``.
        ValueError: The implementation exists and ``overwrite==False``.


    """
    if (op := operations.get(op_name)) is None:
        raise ValueError(f"Operation '{op_name}' is not known, register it first.")

    # Check for CompositeGate dependencies
    if issubclass(impl_class, CompositeGate):
        missing_gates = [gate for gate in impl_class.registered_gates if gate not in operations]
        if missing_gates:
            raise ValueError(
                f"Cannot register '{impl_name}' for '{op_name}': "
                f"Missing required constituent gates {missing_gates} in operations."
            )

    # canonical implementation names must not be overridden
    _validate_implementation(op_name, impl_name, impl_class.__name__)

    # only overwrite existing implementations with permission
    if (old_class := op.implementations.get(impl_name)) is not None and not overwrite:
        if old_class is not impl_class:
            # cannot change an existing implementation name
            raise ValueError(f"'{op_name}' already has an implementation named '{impl_name}'.")
    else:
        # add the new implementation
        op.implementations[impl_name] = impl_class

    if set_as_default or not op.default_implementation:
        op.set_default_implementation(impl_name)

    if get_implementation_class(impl_class.__name__) is None:
        expose_implementation(impl_class, overwrite=overwrite)
