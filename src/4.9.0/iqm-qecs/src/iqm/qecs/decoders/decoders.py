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

"""Decoder methods to simplify swapping decoders during analysis."""

from abc import abstractmethod
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

import sinter
import stim


class DecoderType(StrEnum):
    """Supported decoder backends."""

    PYMATCHING = "pymatching"
    """Minimum-weight perfect matching decoder."""

    CHROMOBIUS = "chromobius"
    """Matching-based Chromobius color-code decoder."""

    TESSERACT = "tesseract"
    """Search-based Tesseract decoder."""

    BPLSD = "bplsd"
    """Belief-propagation decoder with localized statistics decoding."""


class Decoder(sinter.Decoder):
    """Abstract base class for QEC decoders."""

    name: str
    """Human-readable name of the decoder."""

    @property
    @abstractmethod
    def config(self) -> dict[str, Any]:
        """Return the current decoder configuration as a dictionary."""

    @abstractmethod
    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Create a compiled decoder pre-configured for the given detector error model.

        Args:
            dem: The detector error model to compile for.

        Returns:
            A :class:`sinter.CompiledDecoder` whose :meth:`decode_shots_bit_packed`
            method performs the actual decoding.

        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"


class PyMatchingDecoder(Decoder):
    """Minimum-weight perfect matching decoder using pymatching (:cite:`Higgott2021Pymatching`).

    Delegates to :class:`sinter._decoding._decoding_pymatching.PyMatchingDecoder`
    for the actual compiled decoder.

    Args:
        correlated_decoding: Whether to enable correlated decoding in pymatching.

    """

    name = "pymatching"
    """Decoder name, ``"correlated_pymatching"`` when correlated decoding is enabled."""

    def __init__(self, *, correlated_decoding: bool = False) -> None:
        self.correlated_decoding = correlated_decoding
        self.name = "correlated_pymatching" if correlated_decoding else "pymatching"

    @property
    def config(self) -> dict[str, Any]:
        """Return the decoder configuration."""
        return {"correlated_decoding": self.correlated_decoding}

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Compile pymatching for the given detector error model.

        Args:
            dem: The detector error model to compile for.

        Returns:
            A compiled pymatching decoder.

        """
        from sinter._decoding._decoding_pymatching import PyMatchingDecoder as _SinterPyMatching  # noqa: PLC0415

        delegate = _SinterPyMatching(use_correlated_decoding=self.correlated_decoding)
        return delegate.compile_decoder_for_dem(dem=dem)


class ChromobiusDecoder(Decoder):
    """Chromobius, a möbius color code decoder (:cite:`Gidney2023Chromobius`)."""

    name = "chromobius"

    @property
    def config(self) -> dict[str, Any]:
        """Return the decoder configuration.

        Returns:
            Empty dictionary (chromobius has no configurable parameters).

        """
        return {}

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Compile chromobius for the given detector error model.

        Args:
            dem: The detector error model to compile for.

        Returns:
            A compiled chromobius decoder.

        Raises:
            ImportError: If ``chromobius`` is not installed.

        """
        try:
            import chromobius  # type: ignore[import-untyped]  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "chromobius is required for decoding. Install it with: pip install iqm-qecs[decoders]"
            ) from e

        return chromobius.sinter_decoders()["chromobius"].compile_decoder_for_dem(dem=dem)


class TesseractDecoder(Decoder):
    """Most-Likely Error Tesseract decoder (:cite:`Beni2025Tesseract`).

    Tesseract conducts a search through a graph on the set of all subsets of
    errors to find the lowest cost subset of errors consistent with the input
    syndrome.

    Delegates to :class:`tesseract_decoder.TesseractSinterDecoder` for the
    actual decoding.

    **Warning:** Can be significantly slower than matching-based decoders.

    Args:
        det_beam: Beam search cutoff. Specifies a threshold for the number of
            "residual detection events" a node can have before it is pruned
            from the search. A lower value makes the search more aggressive.
        no_revisit_dets: When ``True``, activates a heuristic to prevent
            revisiting nodes with the same set of leftover detection events.
        beam_climbing: When ``True``, enables "beam climbing" — the decoder
            tries different ``det_beam`` values (up to a maximum) to find a
            good decoding path.
        merge_errors: When ``True``, merges error channels with identical
            syndrome patterns before decoding.
        pqlimit: Limit on the number of nodes in the priority queue, used
            to constrain memory usage.
        num_det_orders: Number of detection event orderings to try.
        det_order_method: Method for ordering detection events. Pass a value
            from :class:`tesseract_decoder.utils.DetOrder` or ``None`` for the
            default.
        seed: Random seed for reproducibility.

    """

    name = "tesseract"

    def __init__(
        self,
        *,
        det_beam: int = 5,
        no_revisit_dets: bool = True,
        beam_climbing: bool = False,
        merge_errors: bool = False,
        pqlimit: int | None = 200000,
        num_det_orders: int | None = None,
        det_order_method: Any = None,
        seed: int | None = None,
    ) -> None:
        self.det_beam = det_beam
        self.no_revisit_dets = no_revisit_dets
        self.beam_climbing = beam_climbing
        self.merge_errors = merge_errors
        self.pqlimit = pqlimit
        self.num_det_orders = num_det_orders
        self.det_order_method = det_order_method
        self.seed = seed

    @property
    def config(self) -> dict[str, Any]:
        """Return the decoder configuration.

        Returns:
            Dictionary with the current decoder settings. ``None``-valued
            entries are omitted so that upstream defaults are used.

        """
        cfg: dict[str, Any] = {
            "det_beam": self.det_beam,
            "no_revisit_dets": self.no_revisit_dets,
            "beam_climbing": self.beam_climbing,
            "merge_errors": self.merge_errors,
        }
        if self.pqlimit is not None:
            cfg["pqlimit"] = self.pqlimit
        if self.num_det_orders is not None:
            cfg["num_det_orders"] = self.num_det_orders
        if self.det_order_method is not None:
            cfg["det_order_method"] = self.det_order_method
        if self.seed is not None:
            cfg["seed"] = self.seed
        return cfg

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Compile tesseract for the given detector error model.

        Args:
            dem: The detector error model to compile for.

        Returns:
            A compiled tesseract decoder.

        Raises:
            ImportError: If ``tesseract_decoder`` is not installed.

        """
        try:
            from tesseract_decoder import TesseractSinterDecoder  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "tesseract is required for decoding. Install it with: pip install iqm-qecs[decoders]"
            ) from e

        return TesseractSinterDecoder(**self.config).compile_decoder_for_dem(dem=dem)


class BPLSDDecoder(Decoder):
    """Belief-propagation with localized statistics decoding (:cite:`Hillmann2025BPLSD`).

    Runs iterative belief propagation (BP). On failure to converge (e.g. due to
    trapping sets), a post-processing step is performed using localized statistics decoding (LSD).
    LSD exploits error factorization to parallelize matrix inversion on subsets of the parity matrix H
    in order to find a set of errors fulfilling `s = He`.

    Delegates to :class:`stimbposd.sinter_bp_lsd.SinterDecoder_BPLSD` for the
    actual decoding.

    Args:
        max_bp_iters: The maximum number of iterations for the decoding algorithm, by default 30.
        bp_method: The belief propagation method used. Must be one of {'product_sum', 'minimum_sum'},
            by default 'product_sum'.
        lsd_order: The order of the LSD algorithm applied to each cluster.
            Must be greater than or equal to 0, by default 0.
        lsd_method: The LSD method of the LSD algorithm applied to each cluster.
            Must be one of {'LSD_0', 'LSD_E', 'LSD_CS'}. By default 'lsd_0'.
        bits_per_step: Specifies the number of bits added to the cluster in each step of the LSD algorithm.
            The default value is `1`.
        always_run_lsd: If True, LSD is always executed regardless of BP convergence.
            By default False.

    """

    name = "bplsd"

    def __init__(
        self,
        *,
        max_bp_iters: int = 30,
        bp_method: str = "product_sum",
        lsd_order: int = 0,
        lsd_method: str | int = "lsd_0",
        bits_per_step: int = 1,
        always_run_lsd: bool = False,
        **bplsd_kwargs: Any,
    ) -> None:
        self.max_bp_iters = max_bp_iters
        self.bp_method = bp_method
        self.lsd_order = lsd_order
        self.lsd_method = lsd_method
        self.bits_per_step = bits_per_step
        self.always_run_lsd = always_run_lsd
        self.bplsd_kwargs = bplsd_kwargs

    @property
    def config(self) -> dict[str, Any]:
        """Return the decoder configuration."""
        return {
            "max_bp_iters": self.max_bp_iters,
            "bp_method": self.bp_method,
            "lsd_order": self.lsd_order,
            "lsd_method": self.lsd_method,
            "bits_per_step": self.bits_per_step,
            "always_run_lsd": self.always_run_lsd,
            "bplsd_kwargs": self.bplsd_kwargs,
        }

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Compile BP+LSD for the given detector error model.

        Args:
            dem: The detector error model to compile for.

        Returns:
            A compiled BP+LSD decoder.

        Raises:
            ImportError: If ``stimbposd`` is not installed.

        """
        try:
            from stimbposd.sinter_bp_lsd import SinterDecoder_BPLSD  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "stimbposd is required for BPLSD decoding. Install it with: pip install iqm-qecs[decoders]"
            ) from e

        return SinterDecoder_BPLSD(**self.config).compile_decoder_for_dem(dem=dem)


_DECODER_TYPE_MAP: dict[DecoderType, type[Decoder]] = {
    DecoderType.PYMATCHING: PyMatchingDecoder,
    DecoderType.CHROMOBIUS: ChromobiusDecoder,
    DecoderType.TESSERACT: TesseractDecoder,
    DecoderType.BPLSD: BPLSDDecoder,
}


def resolve_decoder(decoder: "Decoder | DecoderType | str | None") -> Decoder:
    """Resolve a decoder name into a ``Decoder`` instance.

    Args:
        decoder: A ``Decoder`` instance, a ``DecoderType`` enum member, a string matching
            a ``DecoderType`` value (e.g. ``"pymatching"``), or ``None``.
            If a ``DecoderType`` or matching string is given, the corresponding decoder is
            instantiated with default settings. If ``None``, defaults to ``PyMatchingDecoder()``.

    Returns:
        A ``Decoder`` instance.

    Raises:
        ValueError: If a string does not match any ``DecoderType`` value, or no decoder is
            registered for the ``DecoderType``.
        TypeError: If ``decoder`` is of an unsupported type.

    """
    if decoder is None:
        return PyMatchingDecoder()
    if isinstance(decoder, Decoder):
        return decoder
    if isinstance(decoder, str):
        try:
            decoder = DecoderType(decoder)
        except ValueError:
            raise ValueError(
                f"Unknown decoder type string: {decoder!r}. Valid values: {[e.value for e in DecoderType]}"
            )
    if isinstance(decoder, DecoderType):
        cls = _DECODER_TYPE_MAP.get(decoder)
        if cls is None:
            raise ValueError(f"No decoder registered for type: {decoder}")
        return cls()
    raise TypeError(f"Expected a Decoder instance, DecoderType, or str, got {type(decoder).__name__}")


def get_decoder_instances(
    decoders: Sequence[str | DecoderType],
    custom_decoders: dict[str, Decoder] | None,
) -> dict[str, Decoder]:
    """Resolve decoder names into a mapping from display name to ``Decoder`` instance.

    Args:
        decoders: Decoder name strings or ``DecoderType`` enum members to resolve. Names are
            resolved against ``custom_decoders`` first, then against built-in decoders via
            :func:`resolve_decoder`. An empty sequence means no decoding is requested.
        custom_decoders: Optional mapping from decoder name to a custom ``Decoder`` instance,
            checked before falling back to a built-in decoder for a given name.

    Returns:
        Mapping from display name to resolved ``Decoder`` instance, in the same order as
        ``decoders``. Empty if ``decoders`` is empty.

    """
    if custom_decoders is None:
        custom_decoders = {}

    resolved_decoders: dict[str, Decoder] = {}
    for decoder_name in decoders:
        decoder = custom_decoders.get(decoder_name)
        if decoder is None:
            decoder = resolve_decoder(decoder_name)
        resolved_decoders[decoder_name] = decoder

    return resolved_decoders
