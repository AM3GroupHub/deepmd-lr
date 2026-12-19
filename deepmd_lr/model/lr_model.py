# SPDX-License-Identifier: MIT
"""The ``dp_lr`` model type: a DPA4C energy model with a long-range term.

The term hangs off the top-level model because it needs absolute coordinates
and the cell, which DeePMD-kit's atomic-model contract does not provide:
``forward_common_atomic`` sees extended coordinates and a neighbour list, and
on the graph route geometry enters ONLY through ``edge_vec``. The cell is
available one level up, at ``call_common(coord, atype, box, ...)``.

Nor is its energy added to the atomic output. There, force and virial come
from ``edge_force_virial``, the derivative with respect to ``edge_vec``; the
reciprocal-space energy does not depend on ``edge_vec``, so it would shift the
energy with exactly zero force and virial, and the model would quietly stop
being conservative. The long-range branch takes its own derivatives instead:
with respect to the coordinates (force) and to a symmetric strain applied to
coordinates and cell together (virial), in DeePMD-kit's convention read off
``edge_force_virial``: ``force = -dE/dr`` and ``virial = -dE/de`` for
``r -> (I + e) r``.

The charge head reads the descriptor features the energy head has already
computed (``_capturing_backbone``), so a frame runs the descriptor once. A
second pass, ``_predict_charges``, runs only when the energy path did not go
through the graph lower and so left nothing to capture.

The backward runs once as well. What the charges put into the energy does
depend on ``edge_vec``, so the graph lower leaves its own backward to this
branch (``_deferring_backward``), which differentiates the short-range energy
and the long-range one together: one pass through the descriptor for the
short-range force and the charge response, in training and in inference.
"""

import contextlib
import copy
import json
import math
import os
import warnings
from collections.abc import (
    Callable,
    Iterator,
)
from numbers import Real
from typing import (
    Any,
    NamedTuple,
)

import numpy as np
import torch
from deepmd.dpmodel.model.model_factory import (
    get_model_components,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
)
from deepmd.dpmodel.utils.neighbor_graph.csr import (
    build_edge_csr,
)
from deepmd.dpmodel.utils.neighbor_graph.derivatives import (
    edge_force_virial,
)
from deepmd.pt_expt.descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.fitting import (
    BaseFitting,
)
from deepmd.pt_expt.kernels.utils import (
    cuda_infer_level,
)
from deepmd.pt_expt.model.edge_transform_output import (
    fit_output_to_model_output_graph,
)
from deepmd.pt_expt.model.ener_model import (
    EnergyModel,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)

from deepmd_lr.born import (
    born_charges,
    dipole_born_response,
    screening_factor,
)
from deepmd_lr.charge_shield import (
    clamp_windows,
    uniform_windows,
)
from deepmd_lr.charge_shield import (
    envelope as shield_envelope,
)
from deepmd_lr.compress import (
    FOLDED_ATTR,
    folded_charge_spin,
)
from deepmd_lr.edge_scatter import (
    scatter_edge_gradient,
)
from deepmd_lr.fitting.charge import (
    charge_mask,
    check_charge_filter,
    filter_charges,
    filter_slope,
    project_to_total_charge,
    projection_shift,
    resolve_charge_spin,
)
from deepmd_lr.fitting.moment_table import (
    MomentTable,
)
from deepmd_lr.fitting.multipole import (
    cartesian_features,
    contract,
    equivariant_channels,
    state_source,
)
from deepmd_lr.fitting.polarizability import (
    polarizability_from,
)
from deepmd_lr.hessian import (
    RowPasses,
    current_step,
    hessian_rows,
    sample_rows,
)
from deepmd_lr.lr.induced import (
    induced_dipoles,
    long_range_field,
)
from deepmd_lr.lr.multipole import (
    build_term,
    isolated_multipole_term_for,
    system_term,
)
from deepmd_lr.lr.term import (
    LongRangeTerm,
)
from deepmd_lr.neighbors import (
    build_neighbor_graph_fast,
)

#: The ``model.type`` that selects this class, and the tag written into
#: checkpoints so a serialized model round-trips back to this class rather
#: than to a plain ``EnergyModel``.
MODEL_TYPE = "dp_lr"

#: Wire tag of the atomic model this class wraps. ``DPAtomicModel.serialize``
#: emits ``type: "standard"`` and its ``deserialize`` pops that key without a
#: default, so the round-trip has to put it back (see :meth:`deserialize`).
_ATOMIC_MODEL_TYPE = "standard"
#: Wire key for the atomic model's own type when it is not that one.
_WRAPPED_TYPE_KEY = "atomic_model_type"

#: Key of the optional long-range block in the model config.
LONG_RANGE_KEY = "long_range"

#: Key of the long-range sum's settings inside that block, whatever `method`
#: evaluates it.
RECIPROCAL_KEY = "reciprocal"

#: The old name of that key, still accepted in configs and checkpoints.
_LEGACY_RECIPROCAL_KEY = "pme"

#: Raised wherever compression is asked for, or found, without the compiled
#: kernel. The wording carries the consequence, because the alternative is a
#: model that says it is compressed and runs at the old speed.
_NO_KERNEL = (
    "compression needs the compiled operator "
    "`torch.ops.deepmd.dpa4c_graph_compress`, which is not loaded. The PyPI "
    "deepmd-kit wheel does not ship it: build deepmd-kit 3.2.1 from source "
    "with DP_VARIANT=cuda and run in that environment. Without the kernel the "
    "tables are built and then silently ignored -- `DescrptDPA4C.call_graph` "
    "falls back to the uncompressed math, so nothing gets faster."
)

#: Raised where a compressed descriptor of several blocks would be evaluated
#: on a neighbour graph: DeePMD-kit's operator there compiles one block.
_NO_GRAPH_KERNEL = (
    "DeePMD-kit's compressed kernel serves a DPA4C of several blocks on its "
    "export route only (`dp compress`, LAMMPS). In this engine the tables "
    "would be built and the uncompressed equations run, so nothing gets "
    "faster. Run this model uncompressed here."
)

#: The model key of this package's own short-contact term, removed with the
#: move to DeePMD-kit 3.2.1, whose bridging covers DPA4C as well.
_RETIRED_ZBL_KEY = "zbl"

_NO_ZBL = (
    "the `zbl` block is gone: DeePMD-kit's own short-contact treatment now "
    'covers DPA4C, so set `bridging_method` ("zbl" or "nlh") on the model '
    "instead and train with it. The charges of an atom in a short contact "
    "are still switched off (`long_range.charge_shield`). A model trained "
    "with a `zbl` block is unchanged where it was fitted: remove the block "
    "to run it without a short-contact term."
)

#: Raised for a bridged long-range model that has no window for its charges.
_NO_SHIELD_WINDOW = (
    "`bridging_clamp: null` leaves the model without data edges, and they "
    "are where the charges of atoms in a short contact are switched off. "
    "Keep the clamp, or give the window yourself: "
    "`long_range.charge_shield: [r_lo, r_hi]` in angstrom."
)

#: Raised when Hessian rows are asked of a branch that is not a pseudo-head.
_HESSIAN_ROWS_BRANCH = (
    "Hessian supervision (`start_pref_h`/`limit_pref_h` in `ener_lr`) is "
    "accepted only in the loss of a `same_as` pseudo-head of the main branch, "
    'e.g. `"hess": {"same_as": "main"}` with the Hessian-labelled systems as '
    "its data: only that branch loads the (3N)^2 label and computes rows "
    "(docs/hessian.md). This branch is not one"
)

#: Raised when DeePMD-kit's own Hessian meets a term it would leave out, from
#: whichever side comes second.
_NO_HESSIAN = (
    "DeePMD-kit's Hessian (`enable_hessian`) evaluates the atomic model "
    "directly, past where the long-range term is added, so it would "
    "silently leave it out. Use `model.hessian(...)` for "
    "the whole model's Hessian, and the `ener_lr` loss with `start_pref_h` "
    "and `hessian_rows` to train on Hessians"
)


@contextlib.contextmanager
def _hooked(obj: Any, name: str, replacement: Any) -> Iterator[None]:
    """Replace the method ``obj.name`` by ``replacement`` for one pass.

    Undone by deleting, unless the object carried its own attribute:
    assigning the original back would leave a bound method in the instance
    dict, shadowing the class attribute and holding the instance.
    """
    had_own = name in obj.__dict__
    original = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if had_own:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


def _leading(rows: torch.Tensor | None, n: int) -> torch.Tensor | None:
    """The first ``n`` rows, or None for None."""
    return None if rows is None else rows[:n]


#: The energy fitting nets a ``dp_lr`` model accepts: DeePMD-kit's standard
#: one, and the one it pairs with the DPA4 descriptor. Both are invariant
#: per-atom energy heads.
_ENERGY_FITTINGS = ("ener", "dpa4_ener", "sezm_ener")


def _learned(atomic_model: Any) -> Any:
    """``atomic_model`` itself, or the learned child (the one with the
    descriptor) of DeePMD-kit's bridged composition
    ``[learned, inner_potential]``."""
    children = getattr(atomic_model, "models", None)
    if children is None:
        return atomic_model
    return next(child for child in children if hasattr(child, "descriptor"))


def backbone(model: Any) -> Any:
    """The learned atomic model of ``model``: the one with the descriptor,
    also under DeePMD-kit's bridging (``bridging_method``)."""
    return _learned(model.atomic_model)


def message_blocks(model: Any) -> int | None:
    """The number of blocks of the descriptor that read their neighbours'
    states: every interaction block of a DPA4, every block after the first
    of a DPA4C. 0 for a descriptor without message passing, None for one
    this module cannot tell."""
    descriptor = backbone(model).descriptor
    if not descriptor.has_message_passing():
        return 0
    name = type(descriptor).__name__
    if name == "DescrptDPA4":
        return len(descriptor.l_schedule)
    if name == "DescrptDPA4C":
        return int(descriptor.n_blocks) - 1
    return None


def receptive_hops(model: Any) -> int | None:
    """How many neighbour shells an atom's descriptor output reaches, in
    units of the cutoff; None for a descriptor this module cannot tell.

    A DPA4C of one block scans the edges into an atom once: one hop, and
    everything an atom carries (energy, raw charge) depends on its own
    neighbours only; each further block reads the neighbours' states, one
    more shell. DPA4 passes messages in every interaction block, and its
    environment seed has already folded one shell into the state the first
    block reads. DeePMD-kit's bridging changes none of this: its contact
    clamp acts on each pair separately.
    """
    blocks = message_blocks(model)
    if not blocks:  # no message passing (one hop), or unknown
        return 1 if blocks == 0 else None
    descriptor = backbone(model).descriptor
    if type(descriptor).__name__ == "DescrptDPA4C":
        return blocks + 1
    return blocks + int(bool(descriptor.use_env_seed))


def require_one_hop(model: Any, what: str) -> None:
    """Refuse ``what`` on a message-passing descriptor.

    Partitions with a halo of one cutoff assume that an atom's output depends
    on the edges into that atom alone. On a descriptor that passes messages
    they would return wrong numbers without an error anywhere.
    """
    hops = receptive_hops(model)
    if hops == 1:
        return
    name = type(backbone(model).descriptor).__name__
    reach = "an unknown number of" if hops is None else str(hops)
    raise NotImplementedError(
        f"{what} is not available on {name}: it passes messages, so an "
        f"atom's energy and charge reach {reach} neighbour shells, and this "
        "path assumes one. Energies, forces, virials and charges on one "
        "device are exact for any depth."
    )


#: Key in ``long_range``: the radii ``[r_lo, r_hi]`` in angstrom across which
#: an atom's charge is switched off at a short contact.
CHARGE_SHIELD_KEY = "charge_shield"

#: Key in ``long_range``: the head giving every atom a dipole (and a
#: quadrupole) beside its charge.
MULTIPOLE_KEY = "multipole_net"

#: Key in ``long_range``: the head giving every atom a polarizability, and
#: with it a dipole induced by the long-range field.
INDUCED_KEY = "induced_dipole"

#: Key in ``long_range``: true freezes the short-range model, so that only the
#: charge head trains.
CHARGE_HEAD_ONLY_KEY = "train_charge_head_only"


def _bridged(data: dict) -> bool:
    """Whether the config asks for DeePMD-kit's short-contact bridging."""
    return str(data.get("bridging_method") or "none").lower() != "none"


def _bridged_atomic_model(data: dict) -> Any:
    """DeePMD-kit's bridged composition ``[learned, inner_potential]`` for a
    ``dp_lr`` config with ``bridging_method``, built by DeePMD-kit itself.

    Its own expansion and linear-model builder do the work, on the config a
    ``standard`` model would have: the analytical pair term, the contact
    clamp in the descriptor, the composition's statistics and exclusions are
    all theirs.
    """
    from deepmd.pt_expt.model.get_model import get_linear_model
    from deepmd.utils.bridging import expand_bridging_method

    ours = (LONG_RANGE_KEY, _RETIRED_ZBL_KEY, "type")
    plain = {key: value for key, value in data.items() if key not in ours}
    return get_linear_model(
        expand_bridging_method({**plain, "type": "standard"})
    ).atomic_model


def _kernel_available() -> bool:
    """Whether ``deepmd::dpa4c_graph_compress`` is registered in this process."""
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        op_available,
    )

    return bool(op_available())


def require_graph_kernel(model: Any) -> None:
    """Refuse a model whose compressed descriptor DeePMD-kit's neighbour-graph
    operator would not evaluate: a DPA4C of several blocks, which then runs
    its uncompressed equations without saying so."""
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        graph_operator_eligible,
    )

    descriptor = backbone(model).descriptor
    if (
        hasattr(descriptor, "compress")  # DPA4C; DPA4 has no compressed form
        and int(getattr(descriptor, "n_blocks", 1)) > 1
        and not graph_operator_eligible(descriptor)
    ):
        raise NotImplementedError(_NO_GRAPH_KERNEL)


def _strip_comments(block: dict) -> dict:
    """Drop DeePMD-kit's ``_comment`` annotation keys from a config block.

    ``dp train`` normalizes them away, but a raw config read straight from
    JSON (``deepmd-lr graft-short-range``, a hand-built ``get_model`` call)
    still carries them, and the long-range term refuses unknown keys.
    """
    return {k: v for k, v in block.items() if not k.startswith("_comment")}


def _symmetric_strain(dtype, device, batch: tuple[int, ...] = ()):
    """A strain leaf ``eps`` and the transform ``I + sym(eps)`` it defines.

    ``eps`` is the leaf a virial differentiates with respect to; only its
    symmetric part acts, so a rotation cannot masquerade as stress. ``batch``
    prepends frame axes: ``()`` for one ``(3, 3)`` strain, ``(nf,)`` for one per
    frame.
    """
    eps = torch.zeros((*batch, 3, 3), dtype=dtype, device=device, requires_grad=True)
    identity = torch.eye(3, dtype=dtype, device=device).expand(*batch, 3, 3)
    return eps, identity + 0.5 * (eps + eps.transpose(-1, -2))


def _run_backbone(model, graph, atype_flat, charge_spin):
    """Run ``model``'s descriptor on ``graph``: ``(features, rot_mat)``.

    The charge head must see the SAME frame conditioning as the energy head,
    or the two descriptor passes disagree about what system they are
    describing. Gated on the descriptor's own capability, exactly as
    ``DPAtomicModel.forward_atomic_graph`` gates it -- only the DPA4 family
    accepts the keyword, and ``dp_lr`` allows any descriptor.
    """
    descriptor = backbone(model).descriptor
    kwargs = (
        {"charge_spin": charge_spin} if backbone(model).supports_charge_spin else {}
    )
    return descriptor.call_graph(
        graph,
        atype_flat,
        type_embedding=descriptor.graph_type_embedding_table(),
        **kwargs,
    )


def _is_compressed(model) -> bool:
    """Whether ``model``'s descriptor is running from compressed tables."""
    return bool(getattr(backbone(model).descriptor, "compress", False))


class _Charges(NamedTuple):
    """The charges of one evaluation, ``(nf, nloc)`` each, and the shift."""

    #: On the frame's total charge: what the long-range term sums.
    projected: torch.Tensor
    #: The charge head's output.
    raw: torch.Tensor
    #: ``(nf,)``, what the projection added to every atom that carries weight.
    shift: torch.Tensor
    #: The short-contact envelope the projection was weighted with, a
    #: function of the edge vectors, or None.
    envelope: torch.Tensor | None = None
    #: Atomic dipoles ``(nf, nloc, 3)`` and quadrupoles ``(nf, nloc, 3, 3)``
    #: of a model with a multipole head, already weighted by the mask and the
    #: envelope; None without one (and the quadrupole below ``lmax`` 2).
    dipole: torch.Tensor | None = None
    quadrupole: torch.Tensor | None = None
    #: Atomic polarizabilities ``(nf, nloc)`` or ``(nf, nloc, 3, 3)`` of a
    #: model with induced dipoles, weighted as the moments are; else None.
    polarizability: torch.Tensor | None = None

    @property
    def moments(self) -> dict[str, torch.Tensor]:
        """The moments beyond the charge, as the keywords a term takes."""
        pairs = (("dipole", self.dipole), ("quadrupole", self.quadrupole))
        return {name: value for name, value in pairs if value is not None}


class _Strained(NamedTuple):
    """The leaves one long-range evaluation differentiates against, and the
    geometry they define."""

    #: ``(nf, nloc, 3)`` coordinate leaf: the force is ``-dE/d(leaf)``.
    leaf: torch.Tensor
    #: ``(nf, 3, 3)`` strain leaf: the virial is ``-dE/d(eps)``.
    eps: torch.Tensor
    #: ``I + sym(eps)``, per frame.
    strain: torch.Tensor
    #: The leaf coordinates and the cell (None: no cell) under ``strain``.
    coord: torch.Tensor
    box: torch.Tensor | None
    #: The unstrained cell, ``(nf, 3, 3)``, detached.
    base_box: torch.Tensor | None


def _strained_geometry(
    coord: torch.Tensor, box: torch.Tensor | None, nf: int, nloc: int
) -> _Strained:
    """Fresh leaves for coordinates and a per-frame symmetric strain.

    The trainer passes coordinates as ``(nf, nloc * 3)`` and the cell as
    ``(nf, 9)``, eager callers ``(nf, nloc, 3)`` and ``(nf, 3, 3)``; both are
    normalized. Detaching the geometry is safe for training: the energy still
    depends on the parameters through the charge head, so ``create_graph``
    keeps the force differentiable in them. The strain is symmetrized so a
    rotation cannot leak into the virial. With no cell only the coordinates
    are strained, which gives the pair virial ``sum_ij r_ij (x) f_ij`` --
    what DeePMD-kit's own energy model returns for a ``box=None`` frame, so
    the total stays consistent with the short-range part.
    """
    base_box = None if box is None else box.detach().reshape(nf, 3, 3)
    eps, strain = _symmetric_strain(coord.dtype, coord.device, batch=(nf,))
    leaf = coord.detach().reshape(nf, nloc, 3).clone().requires_grad_(True)
    # Row vectors: r' = r (I + eps)^T, and the cell rows transform alike.
    return _Strained(
        leaf=leaf,
        eps=eps,
        strain=strain,
        coord=torch.bmm(leaf, strain.transpose(-1, -2)),
        box=(
            None if base_box is None else torch.bmm(base_box, strain.transpose(-1, -2))
        ),
        base_box=base_box,
    )


@contextlib.contextmanager
def _restored_on_failure(descriptor: Any) -> Iterator[None]:
    """Put back the buffers and attributes upstream's ``enable_compression``
    registers or replaces if the body raises, keeping the original objects
    so shared references survive a failed compression."""
    buffers = descriptor._buffers.copy()
    nonpersistent = descriptor._non_persistent_buffers_set.copy()
    was_compressed = descriptor.compress
    had_scalars = hasattr(descriptor, "_compression_scalars")
    scalars = getattr(descriptor, "_compression_scalars", None)
    had_folded = FOLDED_ATTR in descriptor.__dict__
    folded = descriptor.__dict__.get(FOLDED_ATTR)
    try:
        yield
    except BaseException:
        descriptor._buffers.clear()
        descriptor._buffers.update(buffers)
        descriptor._non_persistent_buffers_set.clear()
        descriptor._non_persistent_buffers_set.update(nonpersistent)
        descriptor.compress = was_compressed
        if had_scalars:
            descriptor._compression_scalars = scalars
        elif hasattr(descriptor, "_compression_scalars"):
            del descriptor._compression_scalars
        if had_folded:
            setattr(descriptor, FOLDED_ATTR, folded)
        else:
            descriptor.__dict__.pop(FOLDED_ATTR, None)
        raise


@BaseModel.register(MODEL_TYPE)
class LongRangeEnergyModel(EnergyModel):
    """Energy model that carries an explicit long-range electrostatic term.

    Reached from an input file through ``model.type: "dp_lr"``. The generic
    dispatch in ``deepmd.dpmodel.model.model_factory.get_model`` ends with
    ``base_model.get_class_by_type(model_type).get_model(data)``, so a
    plugin-registered type needs no change to DeePMD-kit itself.
    """

    def __init__(
        self,
        *args: Any,
        charge_fitting: Any = None,
        long_range_energy: LongRangeTerm | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Registered as submodules so they move with `.to(device)`, appear in
        # `state_dict()`, and are picked up by the optimizer.
        self.charge_fitting = charge_fitting
        self.long_range_energy = long_range_energy
        #: The head giving every atom a dipole (and a quadrupole) beside its
        #: charge (``long_range.multipole_net``), or None.
        self.multipole_fitting = None
        #: The head giving every atom a polarizability, and with it a dipole
        #: induced by the long-range field (``long_range.induced_dipole``),
        #: or None.
        self.induced_fitting = None
        #: The radial table a compressed DPA4C's moments come from, built on
        #: first use (not a module: it is a function of the weights).
        self._moment_table = None
        #: Also return Born effective charge tensors from `forward`. Off by
        #: default because it costs an extra backward pass per call, and only
        #: a field simulation needs them. Set it on the model, not in the
        #: config -- a field is a property of the simulation, not the model.
        self.compute_born = False
        #: High-frequency dielectric constant of the medium. Reported charges
        #: and Born tensors are multiplied by sqrt(eps_inf), the factor that
        #: turns the model's Coulomb charges into screened ones; the energy
        #: and forces are untouched. 1.0 is vacuum. See `deepmd_lr.born`.
        self.eps_inf = 1.0
        #: ``(c_t, delta)`` from ``long_range.charge_filter``, or None: part of
        #: the model, applied in training and simulation, and saved.
        self.trained_charge_filter: tuple[float, float] | None = None
        #: A simulation-time override of it: ``(c_t, delta)``, ``False`` for
        #: off, or None to use the model's own. Never saved; refused in
        #: training, where only the model's own filter applies.
        self.charge_filter: Any = None
        #: True on the non-base members of a `same_as` group, whose
        #: `atomic_model` is the base's very object. A plain bool, not a
        #: module: see `deepmd_lr.same_as`.
        self._same_as_link = False
        #: How many `_capturing_backbone` contexts are open. The graph lower
        #: is allowed only inside one -- that is where the long-range term
        #: gets added -- and captures nest, so this is a count, not a flag.
        self._capture_depth = 0
        #: The radii ``(r_lo, r_hi)`` in angstrom across which an atom's
        #: charge is switched off at a short contact, or None: then the
        #: windows of DeePMD-kit's contact clamp apply where the model has
        #: one (``bridging_method``), and nothing where it has none. See
        #: :meth:`set_charge_shield`.
        self.charge_shield: tuple[float, float] | None = None
        #: Set while a caller has asked the graph lower to leave the energy's
        #: backward to it (:meth:`_deferring_backward`): the lower then fills
        #: this with what that backward needs. None otherwise.
        self._deferred: dict | None = None
        #: Rows of the Hessian to report per step, ``hessian_rows`` (the
        #: passes that build them), for a Hessian loss; 0 for none. Set by
        #: the ``ener_lr`` loss when it supervises Hessians, never saved, and
        #: refused on anything but a ``same_as`` pseudo-head.
        self.hessian_rows = 0
        #: Seed of those rows (``hessian_row_seed`` of the loss): the rows of
        #: a training step are then a function of the seed and the step, and
        #: an evaluation's are fixed. None draws from the global generator.
        self.hessian_row_seed: int | None = None

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        # The moment table is derived from descriptor weights, not a buffer.
        # This hook also runs when a parent module loads the model's state.
        self._moment_table = None
        super()._load_from_state_dict(*args, **kwargs)

    @property
    def effective_charge_filter(self) -> tuple[float, float] | None:
        """The filter applied now: the simulation-time override if one is set
        (``False`` switching the model's own off), else the model's own."""
        if self.charge_filter is None:
            return self.trained_charge_filter
        return check_charge_filter(self.charge_filter)

    @property
    def _compressed_charge_spin(self) -> tuple[float, float] | None:
        """The (charge, multiplicity) folded into the compressed tables, or None.

        The compressed kernel ignores the runtime condition, so a forward with
        a different one is refused (`resolve_charge_spin`). Read from the
        descriptor, which records it whichever method folded the tables --
        this class's `enable_compression`, upstream's, or a later
        `apply_charge_state` (see `deepmd_lr.compress`).
        """
        return folded_charge_spin(backbone(self).descriptor)

    @_compressed_charge_spin.setter
    def _compressed_charge_spin(self, value: tuple[float, float] | None) -> None:
        setattr(backbone(self).descriptor, FOLDED_ATTR, value)

    def change_out_bias(
        self, merged: Any, bias_adjust_mode: str = "change-by-statistic"
    ) -> None:
        """Refit the per-type energy offsets, once per `same_as` group.

        Every member of such a group shares one ``atomic_model``, so
        ``out_bias`` is one tensor -- but DeePMD-kit loops over branch keys and
        would apply the same delta to it once per branch. ``"change-by-statistic"``
        *adds*, so with two branches the offsets would land at twice the
        correction. The base branch owns the update; the links stand down.

        The delta is the same for every member whatever its long-range
        method, because the regression subtracts the **atomic** model's
        prediction, which is short-range only.
        """
        if self._same_as_link:
            return
        super().change_out_bias(merged, bias_adjust_mode=bias_adjust_mode)

    @property
    def has_long_range(self) -> bool:
        """Whether a long-range term is configured. Without one this model is
        exactly the standard energy model."""
        return self.charge_fitting is not None and self.long_range_energy is not None

    @property
    def has_multipoles(self) -> bool:
        """Whether the atoms carry dipoles (and quadrupoles) in the
        long-range term."""
        return self.multipole_fitting is not None

    @property
    def has_induced(self) -> bool:
        """Whether the atoms carry dipoles induced by the long-range field."""
        return self.induced_fitting is not None

    @property
    def equivariant_lmax(self) -> int:
        """The highest degree of the descriptor's equivariant features a head
        reads: the multipole head's moments and an anisotropic
        polarizability's ``l = 2`` part; 0 for none."""
        heads = (self.multipole_fitting, self.induced_fitting)
        return max((int(head.lmax) for head in heads if head is not None), default=0)

    def long_range_energy_for(
        self,
        cell: Any,
        pbc: Any,
        settings: dict[str, Any] | None = None,
        *,
        multipoles: bool | None = None,
    ) -> torch.nn.Module | None:
        """A long-range term built for one system; this model's own is left
        as it is.

        The system's ``pbc`` picks the 3D, the slab or the isolated sum, and
        its cell the PME mesh (:func:`~deepmd_lr.lr.term.system_reciprocal`).
        The term holds no weights, so every system can have one of its own:
        that is how evaluators and calculators share a model without
        disturbing each other. A model without a long-range block gives None.

        The settings adapted are ``settings``, checked as
        :meth:`set_long_range` checks them, or by default the model's as they
        were before any :meth:`adapt_long_range`. Adapting its current ones
        instead would leave one large cell's mesh behind for every smaller
        one after it: the rule never lowers a mesh.

        ``multipoles`` asks for the term that takes dipoles, on its finer
        mesh; by default when the model has a multipole head. The MD engine
        asks for it for induced dipoles too, which it sums on the mesh.
        """
        if not self.has_long_range:
            if settings is not None:
                self._checked_long_range(settings)  # raises: no block
            return None
        if settings is not None:
            base = self._checked_long_range(settings)
        elif getattr(self, "_reciprocal_base", None) is not None:
            base = self._reciprocal_base
        else:
            base = self.long_range_energy.serialize()
        if multipoles is None:
            multipoles = self.has_multipoles
        return system_term(base, cell, pbc, multipoles)

    def adapt_long_range(self, cell: Any, pbc: Any) -> bool:
        """Install the term :meth:`long_range_energy_for` builds for this
        system; returns whether it changed.

        The ASE calculator does this before each frame, because it runs the
        model's own forward. The GPU evaluator builds a term of its own and
        never changes the model. An explicit :meth:`set_long_range` is a new
        starting point for both.
        """
        term = self.long_range_energy_for(cell, pbc)
        if term is None or term.serialize() == self.long_range_energy.serialize():
            return False
        if getattr(self, "_reciprocal_base", None) is None:
            self._reciprocal_base = self.long_range_energy.serialize()
        self._install_long_range(term.serialize())
        return True

    def set_long_range(self, settings: dict[str, Any]) -> None:
        """Swap the long-range term for one built from ``settings``.

        The term contributes no ``state_dict`` entry, so how the sum is taken
        is not a property of the checkpoint: a model trained on slabs can be
        asked for bulk or isolated energies by rebinding this attribute.

        ``settings`` **replaces** the reciprocal block rather than merging into
        it: the isolated term refuses any periodic setting actually set, so
        folding a ``pme`` block into ``method: "isolated"`` would raise.
        ``alpha`` is inherited and may not change -- the descriptor learned
        the ``erfc(alpha r)/r`` remainder of *that* split.

        The new settings are also what :meth:`long_range_energy_for` and
        :meth:`adapt_long_range` adapt from.
        """
        self._install_long_range(settings)
        self._reciprocal_base = None

    def _checked_long_range(self, settings: dict[str, Any]) -> dict[str, Any]:
        """``settings`` with this model's alpha, which they may not change."""
        if not self.has_long_range:
            raise ValueError(
                "this model has no `long_range` block, so there is no "
                "long-range term to set. Train with `type: dp_lr` and a "
                "`long_range` section to get one."
            )
        current = self.long_range_energy.serialize()
        settings = {"alpha": current["alpha"], **settings}
        if float(settings["alpha"]) != float(current["alpha"]):
            raise ValueError(
                f"alpha is fixed at {current['alpha']} by training and cannot "
                f"be changed here, got {settings['alpha']}. It sets where "
                "Coulomb is split, and the network learned the short-ranged "
                "remainder of *that* split; moving it silently invalidates "
                "every weight in the model."
            )
        return settings

    def _install_long_range(self, settings: dict[str, Any]) -> None:
        """The swap itself, leaving :meth:`adapt_long_range`'s base alone."""
        settings = self._checked_long_range(settings)
        self.long_range_energy = build_term(settings, self.has_multipoles)
        # Keep the recorded config in step: a model re-serialised after a swap
        # describes the term it has, not the one it was trained with.
        script = getattr(self, "model_def_script", None)
        if not script:
            return
        recorded = json.loads(script)
        block = recorded.get(LONG_RANGE_KEY)
        if block is None:
            return
        block.pop(_LEGACY_RECIPROCAL_KEY, None)
        block[RECIPROCAL_KEY] = self.long_range_energy.serialize()
        self.model_def_script = json.dumps(recorded)

    @classmethod
    def get_model(cls, model_params: dict) -> "LongRangeEnergyModel":
        """Build the model from a normalized ``model`` config section.

        Mirrors ``deepmd.dpmodel.model.model_factory.get_standard_model``
        rather than calling it, because that function looks the model class up
        by *fitting* type and would hand back a plain ``EnergyModel``. The
        descriptor and fitting construction itself is reused verbatim through
        :func:`get_model_components`, which owns the ``ntypes`` / ``type_map``
        / ``dim_descrpt`` injection that is easy to get subtly wrong.
        """
        data = copy.deepcopy(model_params)
        data.pop("type", None)
        if data.get(_RETIRED_ZBL_KEY) is not None:
            raise ValueError(_NO_ZBL)

        fitting_type = str((data.get("fitting_net") or {}).get("type", "ener"))
        if fitting_type not in _ENERGY_FITTINGS:
            raise ValueError(
                f"The '{MODEL_TYPE}' model is an energy model and requires "
                f"fitting_net.type {' or '.join(map(repr, _ENERGY_FITTINGS))}, "
                f"got '{fitting_type}'. A long-range electrostatic term is only "
                "defined as an energy contribution."
            )
        if not _bridged(data):
            descriptor, fitting, _ = get_model_components(
                data,
                descriptor_base=BaseDescriptor,
                fitting_base=BaseFitting,
                backend_name="pt_expt",
            )
            base = {
                "descriptor": descriptor,
                "fitting": fitting,
                "type_map": data["type_map"],
                "atom_exclude_types": data.get("atom_exclude_types", []),
                "pair_exclude_types": data.get("pair_exclude_types", []),
            }
        else:
            base = {"atomic_model_": _bridged_atomic_model(data)}
            descriptor = _learned(base["atomic_model_"]).descriptor

        charge_fitting, long_range_energy, trained_filter = cls._build_long_range(
            data, descriptor
        )
        model = cls(
            **base, charge_fitting=charge_fitting, long_range_energy=long_range_energy
        )
        model.trained_charge_filter = trained_filter
        model.multipole_fitting = cls._build_multipole(data, descriptor)
        model.induced_fitting = cls._build_induced(data, descriptor)
        block = data.get(LONG_RANGE_KEY) or {}
        if charge_fitting is not None:
            model.set_charge_shield(block.get(CHARGE_SHIELD_KEY))
            if _bridged(data) and not model.has_charge_envelope:
                raise ValueError(_NO_SHIELD_WINDOW)
        if block.get(CHARGE_HEAD_ONLY_KEY):
            # Every weight of the short-range model, whatever its descriptor
            # and fitting net make of their own `trainable` key (DeePMD-kit's
            # `dpa4_ener` net trains with it false).
            model.atomic_model.requires_grad_(False)
        model.model_def_script = json.dumps(model_params)
        return model

    @classmethod
    def _build_long_range(
        cls, data: dict, descriptor: Any
    ) -> tuple[Any, LongRangeTerm | None, tuple[float, float] | None]:
        """The charge head, the long-range term and the trained charge filter
        from ``long_range``; all None without the block."""
        block = data.get(LONG_RANGE_KEY)
        if not block:
            return None, None, None
        block = _strip_comments(block)

        charge_net = cls._head_settings(block.get("charge_net", {}), data, descriptor)
        charge_fitting = BaseFitting.get_class_by_type("charge")(**charge_net)

        settings = block.get(RECIPROCAL_KEY, block.get(_LEGACY_RECIPROCAL_KEY, {}))
        long_range_energy = build_term(
            _strip_comments(copy.deepcopy(settings)),
            block.get(MULTIPOLE_KEY) is not None,
        )
        trained_filter = check_charge_filter(block.get("charge_filter"))
        return charge_fitting, long_range_energy, trained_filter

    @staticmethod
    def _head_settings(raw: dict, data: dict, descriptor: Any) -> dict:
        """The keywords of a head on ``descriptor`` from its input block."""
        settings = _strip_comments(copy.deepcopy(raw))
        settings.pop("type", None)
        settings["ntypes"] = descriptor.get_ntypes()
        settings["dim_descrpt"] = descriptor.get_dim_out()
        settings["mixed_types"] = descriptor.mixed_types()
        settings["type_map"] = copy.deepcopy(data["type_map"])
        return settings

    @classmethod
    def _build_multipole(cls, data: dict, descriptor: Any) -> Any:
        """The multipole head of ``long_range.multipole_net``, or None."""
        settings = (data.get(LONG_RANGE_KEY) or {}).get(MULTIPOLE_KEY)
        if settings is None:
            return None
        settings = cls._head_settings(settings, data, descriptor)
        settings["channels"] = equivariant_channels(
            descriptor, int(settings.get("lmax", 1))
        )
        return BaseFitting.get_class_by_type("multipole")(**settings)

    @classmethod
    def _build_induced(cls, data: dict, descriptor: Any) -> Any:
        """The polarizability head of ``long_range.induced_dipole``, or None."""
        settings = (data.get(LONG_RANGE_KEY) or {}).get(INDUCED_KEY)
        if settings is None:
            return None
        settings = cls._head_settings(settings, data, descriptor)
        if settings.get("anisotropic", True):
            settings["channels"] = equivariant_channels(descriptor, 2)[1]
        return BaseFitting.get_class_by_type("polarizability")(**settings)

    def _predict_charges(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor,
        charge_spin: torch.Tensor | None,
        mask: torch.Tensor | None,
        strain: torch.Tensor | None = None,
        *,
        return_raw: bool = False,
    ) -> "torch.Tensor | _Charges":
        """Per-atom charges from a second backbone pass, projected onto the
        frame's total charge (a per-frame reduction the head, seeing a flat
        node axis, cannot express).

        ``strain`` is a per-frame ``(nf, 3, 3)`` matrix, ``I + sym(eps)``,
        applied to the edge vectors AFTER the graph is built.
        """
        descriptor = backbone(self).descriptor
        self._refuse_compressed_fallback()
        graph = build_neighbor_graph_fast(coord, atype, box, descriptor.get_rcut())
        if strain is not None:
            # The virial needs d(charge)/d(strain). Through a strained cell
            # that derivative would run through the box, which of DeePMD-kit's
            # neighbour builders only the dense O(N^2) one carries (`nv`
            # returns 6.7e-13 for it, silently; the dense build cost 63 GB and
            # 3 s per training step at 6520 atoms). An edge vector
            # ``coord[j] + S @ box - coord[i]`` transforms as a whole by
            # ``(I + eps)^T``, so straining the finished edges is identical and
            # keeps the O(N) builder; the partitioned path relies on the same.
            # Frames occupy contiguous node blocks of ``nloc`` and an edge
            # never crosses frames, so its destination picks the strain;
            # dummy edges are zero and stay zero.
            nloc = coord.shape[1]
            frame_of_edge = graph.edge_index[1] // nloc
            graph.edge_vec = torch.einsum(
                "eab,eb->ea", strain[frame_of_edge], graph.edge_vec
            )
        gg, rot_mat = _run_backbone(self, graph, atype.reshape(-1), charge_spin)
        return self._charges_from_features(
            gg,
            rot_mat,
            atype,
            charge_spin,
            mask,
            (graph.edge_index, graph.edge_vec, graph.edge_mask),
            return_raw=return_raw,
        )

    def _refuse_compressed_fallback(self) -> None:
        """Refuse the second backbone pass on a compressed model.

        At ``DP_CUDA_INFER=1`` the compressed branch lives inside
        ``call_graph``, so the energy pass is always captured. Reaching the
        fallback means the capture was bypassed, and it would run the slow
        math on a graph with no CSR views while the model claims otherwise.
        """
        if _is_compressed(self):
            raise RuntimeError(
                "the fallback charge pass was reached on a compressed model: "
                "the shared-backbone capture was not taken, and compressed "
                "evaluation supports only the captured route. The usual cause "
                "is DP_CUDA_INFER changed after compression; it must be exactly "
                "1 (2 selects a fused kernel that bypasses "
                "`descriptor.call_graph`)."
            )

    @contextlib.contextmanager
    def _capturing_backbone(self, atype: torch.Tensor | None = None) -> Any:
        """Yield a dict that fills with the descriptor's output as it runs.

        The tensors the charge head needs are local to DeePMD-kit's
        ``forward_common_lower_graph``, which makes its own ``edge_vec`` leaf
        and hands it to the descriptor, so ``descriptor.call_graph`` is
        wrapped for the duration of one forward and restored afterwards,
        exception or not. Yields an empty dict when there is no long-range
        term to feed.

        While a capture is open the graph lower is permitted
        (``_capture_depth``): whoever holds this context adds the long-range
        term afterwards -- ``forward`` here, or the partitioned driver. Any
        other caller of the lower would silently report the short-range
        energy alone.
        """
        captured: dict = {}
        if not self.has_long_range:
            yield captured
            return

        descriptor = backbone(self).descriptor
        unhooked = descriptor.call_graph

        def capture(graph: Any, atype_flat: Any, *args: Any, **kwargs: Any) -> Any:
            out = unhooked(graph, atype_flat, *args, **kwargs)
            # Only the FIRST call is the energy head's. A later one is the
            # fallback re-running the backbone, and must not overwrite this.
            if "features" not in captured:
                captured.update(
                    features=out[0],
                    rot_mat=out[1],
                    edge_vec=graph.edge_vec,
                    edge_index=graph.edge_index,
                    edge_mask=graph.edge_mask,
                    n_node=graph.n_node,
                )
                if self.equivariant_lmax and "equivariant" not in captured:
                    # The compressed kernel ran: it keeps its moments on the
                    # device, so the head's come from the radial table.
                    if self._moment_table is None:
                        self._moment_table = MomentTable(
                            descriptor, self.equivariant_lmax
                        )
                    captured["equivariant"] = self._moment_table(
                        graph, atype_flat, self._compressed_charge_spin,
                        type_source=atype,
                    )  # fmt: skip
            return out

        self._capture_depth += 1
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(_hooked(descriptor, "call_graph", capture))
                if self.equivariant_lmax:
                    source = state_source(descriptor)
                    unhooked_state = getattr(descriptor, source.method)

                    def capture_state(*args: Any, **kwargs: Any) -> Any:
                        out = unhooked_state(*args, **kwargs)
                        # The features of every degree, which `call_graph` drops.
                        captured.setdefault("equivariant", out[source.position])
                        return out

                    stack.enter_context(
                        _hooked(descriptor, source.method, capture_state)
                    )
                yield captured
        finally:
            self._capture_depth -= 1

    @contextlib.contextmanager
    def _fitting_owned_nodes(self, n_owned: int) -> Iterator[None]:
        """Evaluate the energy head on the leading ``n_owned`` nodes alone.

        Pad the result with zeros for ghosts, whose energies the lower's
        reduction excludes. The descriptor still covers every node because
        message passing reads ghost states; only the fitting work is reduced.
        """
        fitting = backbone(self).fitting_net
        unhooked = fitting.call_graph

        def owned(
            descriptor: torch.Tensor,
            atype: torch.Tensor,
            gr: torch.Tensor | None = None,
            g2: Any = None,
            h2: Any = None,
            fparam: torch.Tensor | None = None,
            aparam: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            n_node = descriptor.shape[0]
            if n_owned >= n_node:
                return unhooked(
                    descriptor, atype, gr=gr, g2=g2, h2=h2, fparam=fparam, aparam=aparam
                )
            out = unhooked(
                descriptor[:n_owned],
                atype[:n_owned],
                gr=_leading(gr, n_owned),
                g2=g2,
                h2=h2,
                fparam=_leading(fparam, n_owned),
                aparam=_leading(aparam, n_owned),
            )
            return {
                key: torch.cat(
                    [value, value.new_zeros((n_node - n_owned, *value.shape[1:]))]
                )
                for key, value in out.items()
            }

        with _hooked(fitting, "call_graph", owned):
            yield

    @contextlib.contextmanager
    def _deferring_backward(self) -> Iterator[dict]:
        """Ask the graph lower to leave the energy's backward to the caller.

        ``_lower_deferred`` fills the yielded dict with the attached reduced
        energy, its graph and node capacity. The caller adds the long-range
        response and differentiates once onto ``graph.edge_vec``, then uses
        ``scatter_edge_gradient`` for forces and virials.

        An empty dict means the lower was not reached or could not defer
        (an atomic virial or a spin); its own derivatives then apply.
        """
        deferred: dict = {}
        previous, self._deferred = self._deferred, deferred
        try:
            yield deferred
        finally:
            self._deferred = previous

    def _reduce_only_def(self) -> FittingOutputDef:
        """The atomic output definition with nothing left to differentiate,
        so that DeePMD-kit's own transform reduces the outputs per frame
        (ghost rows and all) and stops there."""
        return FittingOutputDef(
            [
                OutputVariableDef(
                    var.name,
                    var.shape,
                    reducible=var.reducible,
                    atomic=var.atomic,
                    category=var.category,
                    magnetic=var.magnetic,
                    intensive=var.intensive,
                )
                for var in self.atomic_output_def().get_data().values()
            ]
        )

    def _lower_deferred(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        destination_order: torch.Tensor | None,
        destination_row_ptr: torch.Tensor | None,
        source_order: torch.Tensor | None,
        source_row_ptr: torch.Tensor | None,
        destination_sorted: bool,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """The graph lower without its backward: the atomic model on a graph
        whose ``edge_vec`` is a fresh leaf, as DeePMD-kit's lower makes it,
        and DeePMD-kit's transform for the per-frame energy. The force and
        the virial it returns are zero; :attr:`_deferred` receives what the
        caller needs to compute them together with its own terms."""
        leaf = edge_vec.detach().requires_grad_(True)
        graph = NeighborGraph(
            n_node=n_node,
            edge_index=edge_index,
            edge_vec=leaf,
            edge_mask=edge_mask,
            n_local=n_local,
            destination_order=destination_order,
            destination_row_ptr=destination_row_ptr,
            source_order=source_order,
            source_row_ptr=source_row_ptr,
            destination_sorted=destination_sorted,
        )
        atomic_ret = self.atomic_model.forward_common_atomic_graph(
            graph,
            atype,
            fparam=kwargs.get("fparam"),
            aparam=kwargs.get("aparam"),
            charge_spin=kwargs.get("charge_spin"),
            comm_dict=kwargs.get("comm_dict"),
        )
        n_cap, nf = atype.shape[0], n_node.shape[0]
        result = fit_output_to_model_output_graph(
            atomic_ret,
            self._reduce_only_def(),
            graph,
            create_graph=self.training,
            mask=atomic_ret["mask"] if "mask" in atomic_ret else None,
            node_capacity=n_cap,
            n_local=n_local,
        )
        result["energy_derv_r"] = leaf.new_zeros((n_cap, 1, 3))
        result["energy_derv_c_redu"] = leaf.new_zeros((nf, 1, 9))
        self._deferred.update(energy=result["energy_redu"], graph=graph, n_cap=n_cap)
        return result

    @staticmethod
    def _usable(captured: dict) -> dict | None:
        """The capture, if it can actually carry the charge response.

        An ``edge_vec`` without ``requires_grad`` means the energy path did
        not route through the graph lower, so there is nothing to
        differentiate and the backbone has to be run again.
        """
        if captured and captured["edge_vec"].requires_grad:
            return captured
        return None

    def raw_charges(
        self, features: torch.Tensor, rot_mat: torch.Tensor | None, atype_flat: Any
    ) -> torch.Tensor:
        """The charge head's output for every node, ``(N,)``, from an
        already-computed descriptor output: raw, before the projection onto
        the total charge."""
        return self.charge_fitting.call_graph(features, atype_flat, gr=rot_mat)[
            "charge"
        ].reshape(-1)

    def charge_envelope(
        self,
        atype_flat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        """The short-contact envelope of every node, ``(N,)``, on the graph
        the charges were computed on; None for a model without one.

        It enters the charges as the projection's weight, ``q_i = w_i (raw_i
        + shift)``: an atom in contact carries no charge at all, whatever
        offset the head's raw output has, and the others share the deficit.
        Being a function of the edges into each node only, it is as local as
        the raw charges, so the charge-response force and the Born tensor
        differentiate it per node and per partition the same way.

        The windows are those of :meth:`charge_windows`.
        """
        windows = self.charge_windows(edge_vec.device)
        if windows is None:
            return None
        # Outside training one kernel each way: forces, virials and Born
        # tensors need the first derivative only (a Hessian switches the
        # kernel off, see `deepmd_lr.hessian.kernels_off`).
        return shield_envelope(
            atype_flat,
            edge_index,
            edge_vec,
            edge_mask,
            *windows,
            fused=not self.training,
        )

    def charge_windows(
        self, device: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The window of every pair of types across which a charge is
        switched off: ``(n_type, n_type)`` tables of its lower and upper end
        in angstrom, or None for a model without a short-contact envelope.

        ``long_range.charge_shield`` where given, else the windows of
        DeePMD-kit's contact clamp (:mod:`deepmd_lr.charge_shield`), which
        follow the data edges a training run records.
        """
        if self.charge_shield is not None:
            return uniform_windows(
                len(self.get_type_map()), *self.charge_shield, device=device
            )
        clamp = getattr(backbone(self).descriptor, "contact_clamp", None)
        return None if clamp is None else clamp_windows(clamp)

    @property
    def has_charge_envelope(self) -> bool:
        """Whether the charges are weighted by a short-contact envelope:
        ``long_range.charge_shield``, or the contact clamp of a model with
        DeePMD-kit's bridging."""
        return (
            self.charge_shield is not None
            or getattr(backbone(self).descriptor, "contact_clamp", None) is not None
        )

    def set_charge_shield(self, radii: Any) -> None:
        """Switch an atom's charge off at a short contact, between the radii
        ``[r_lo, r_hi]`` in angstrom, the same for every pair; None goes back
        to the default.

        The default follows the energy: a model with DeePMD-kit's bridging
        (``bridging_method``) shields its charges across each pair's clamp
        window, where the descriptor reads a frozen separation; a model
        without it shields nothing. Either way the weight is the envelope of
        :mod:`deepmd_lr.charge_shield` and enters the total-charge
        projection. No weights, no ``state_dict`` entry.
        """
        if radii is None:
            self.charge_shield = None
            return
        try:
            r_lo, r_hi = (float(r) for r in radii)
        except (TypeError, ValueError):
            raise ValueError(
                f"charge_shield must be [r_lo, r_hi] in angstrom, got {radii!r}"
            ) from None
        if not (math.isfinite(r_lo) and math.isfinite(r_hi) and 0.0 <= r_lo < r_hi):
            raise ValueError(
                f"charge_shield needs 0 <= r_lo < r_hi, got [{r_lo}, {r_hi}]"
            )
        rcut = float(self.get_rcut())
        if r_hi > rcut:
            raise ValueError(
                f"charge_shield ends at {r_hi:g} A, beyond the cutoff {rcut:g} A"
            )
        self.charge_shield = (r_lo, r_hi)

    def _charges_from_features(
        self,
        features: torch.Tensor,
        rot_mat: torch.Tensor | None,
        atype: torch.Tensor,
        charge_spin: torch.Tensor | None,
        mask: torch.Tensor | None,
        edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        return_raw: bool = False,
        equivariant: torch.Tensor | None = None,
    ) -> "torch.Tensor | _Charges":
        """Projected charges ``(nf, nloc)`` from an already-computed
        descriptor output on the graph ``edges = (edge_index, edge_vec,
        edge_mask)``; with ``return_raw`` a :class:`_Charges` with the raw
        and the local ones too. Without ``charge_spin`` every frame is
        neutral.
        """
        nf, nloc = atype.shape[0], atype.shape[1]
        atype_flat = atype.reshape(-1)
        raw = self.raw_charges(features, rot_mat, atype_flat).reshape(nf, nloc)
        total = charge_spin[:, 0].to(raw.dtype) if charge_spin is not None else 0.0
        envelope = self.charge_envelope(atype_flat, *edges)
        if envelope is not None:
            envelope = envelope.to(raw.dtype).reshape(nf, nloc)
        weight = mask
        if envelope is not None:
            weight = envelope if mask is None else envelope * mask.to(raw.dtype)
        projected = project_to_total_charge(raw, total, mask=weight)
        if not return_raw:
            return projected
        shift = projection_shift(projected, raw, weight)
        dipole, quadrupole = self._moments(features, atype, equivariant, weight)
        polarizability = self._polarizability(features, atype, equivariant, weight)
        return _Charges(
            projected, raw, shift, envelope, dipole, quadrupole, polarizability
        )

    def _polarizability(
        self,
        features: torch.Tensor,
        atype: torch.Tensor,
        equivariant: torch.Tensor | None,
        weight: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Atomic polarizabilities ``(nf, nloc)``, or ``(nf, nloc, 3, 3)`` for
        an anisotropic head, weighted as the charges are (mask and
        short-contact envelope); None without induced dipoles."""
        if self.induced_fitting is None:
            return None
        alpha = self.raw_polarizability(features, equivariant, atype.reshape(-1))
        nf, nloc = atype.shape[0], atype.shape[1]
        alpha = alpha.reshape(nf, nloc, *alpha.shape[1:])
        if weight is not None:
            alpha = alpha * weight.to(alpha.dtype).reshape(
                nf, nloc, *([1] * (alpha.dim() - 2))
            )
        return alpha

    def raw_polarizability(
        self,
        features: torch.Tensor,
        equivariant: torch.Tensor | None,
        atype_flat: torch.Tensor,
    ) -> torch.Tensor:
        """The induced-dipole head's polarizabilities ``(N,)``, or ``(N, 3,
        3)`` for an anisotropic head, on the flat node axis, before the mask
        and the envelope weigh them."""
        head = self.induced_fitting
        tensors = None
        if head.anisotropic:
            if equivariant is None:
                raise NotImplementedError(
                    "an anisotropic polarizability needs the descriptor's "
                    "equivariant node state, which only the shared backbone "
                    "capture carries; this evaluation took a path without it"
                )
            _, tensors = cartesian_features(backbone(self).descriptor, equivariant, 2)
        coefficient = head.call_graph(features, atype_flat)[head.var_name]
        return polarizability_from(
            coefficient, tensors, head.alpha_scale, head.positive
        )

    def _moments(
        self,
        features: torch.Tensor,
        atype: torch.Tensor,
        equivariant: torch.Tensor | None,
        weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Atomic dipoles ``(nf, nloc, 3)`` and quadrupoles ``(nf, nloc, 3,
        3)`` from the descriptor's ``equivariant`` node state, weighted as the
        charges are (mask and short-contact envelope, ``(nf, nloc)``); both
        None without a multipole head."""
        head = self.multipole_fitting
        if head is None:
            return None, None
        if equivariant is None:
            raise NotImplementedError(
                "the multipole head needs the descriptor's equivariant node "
                "state, which only the shared backbone capture carries; this "
                "evaluation took a path without it"
            )
        dipole, quadrupole = self.raw_moments(features, equivariant, atype.reshape(-1))
        nf = atype.shape[0]
        dipole = dipole.reshape(nf, -1, 3)
        if weight is not None:
            dipole = dipole * weight.to(dipole.dtype)[..., None]
        if quadrupole is not None:
            quadrupole = quadrupole.reshape(nf, -1, 3, 3)
            if weight is not None:
                quadrupole = quadrupole * weight.to(quadrupole.dtype)[..., None, None]
        return dipole, quadrupole

    def raw_moments(
        self,
        features: torch.Tensor,
        equivariant: torch.Tensor,
        atype_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The multipole head's dipoles ``(N, 3)`` and quadrupoles ``(N, 3,
        3)`` (None below ``lmax`` 2) on the flat node axis, before the mask
        and the envelope weigh them."""
        head = self.multipole_fitting
        coefficient = head.call_graph(features, atype_flat)[head.var_name]
        vectors, tensors = cartesian_features(
            backbone(self).descriptor, equivariant, head.lmax
        )
        return contract(coefficient, vectors, tensors)

    def _long_range(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor,
        charge_spin: torch.Tensor | None,
        do_atomic_virial: bool,
        shared: dict | None = None,
        deferred: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """Long-range energy with its own force and virial.

        The derivatives are taken here rather than inherited because the
        energy is not a function of ``edge_vec``; see the module docstring.
        ``shared`` is the captured backbone (:meth:`_capturing_backbone`), or
        None to run it again (:meth:`_direct_long_range`).

        ``deferred`` is what the graph lower left when it skipped its own
        backward (:meth:`_deferring_backward`): the short-range energy is
        then differentiated here, in the same backward as the charge
        response, and the force and virial returned are the two terms'
        together, the lower's own being zero.
        """
        if do_atomic_virial:
            # The k-space energy is collective: there is no per-atom virial
            # to attribute, so refuse rather than invent one.
            raise NotImplementedError(
                "do_atomic_virial is not supported with a long-range term: "
                "the reciprocal-space energy is collective and admits no "
                "meaningful per-atom virial decomposition."
            )
        nf, nloc = atype.shape[0], atype.shape[1]
        geometry = _strained_geometry(coord, box, nf, nloc)
        # The frame picks the sum: with no cell, the isolated one at this
        # model's alpha, whatever method the periodic frames use.
        term = (
            self.long_range_energy
            if geometry.base_box is not None
            else isolated_multipole_term_for(self.long_range_energy)
        )
        mask = charge_mask(self, atype)
        filtered = self._charge_filter_for(charge_spin, mask)
        args = (term, geometry, atype, charge_spin, mask, filtered)
        if shared is not None:
            result = self._shared_long_range(shared, *args, deferred=deferred)
        else:
            result = self._direct_long_range(*args, deferred=deferred)
        atom_energy = result["atom_energy"]
        out = {
            "atom_energy": atom_energy,
            "energy": atom_energy.sum(dim=1),
            "force": result["force"],
            # (nf, 9), DeePMD-kit's `energy_derv_c_redu` layout.
            "virial": result["virial"],
            # Reported as screened charges, sqrt(eps_inf) q; the energy used
            # the model's own charges, which it was trained with.
            "charge": result["charge"] * screening_factor(self.eps_inf),
            "charge_projection_shift": result["shift"],
        }
        if result["born"] is not None:
            out["born_charge"] = result["born"]
        # Screened like the charges: sqrt(eps_inf) times the model's own.
        for key in ("dipole", "quadrupole", "induced_dipole"):
            if result.get(key) is not None:
                out[key] = result[key] * screening_factor(self.eps_inf)
        # The model's own, unscreened: what the induced energy was taken with.
        for key in ("polarizability", "field"):
            if result.get(key) is not None:
                out[key] = result[key]
        return out

    def _charge_filter_for(
        self,
        charge_spin: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> Callable[[_Charges], torch.Tensor]:
        """Filter the projected charges, retaining their envelope for the
        fallback; return them unchanged without a filter."""
        if self.training and self.charge_filter is not None:
            raise RuntimeError(
                "a simulation-time charge_filter override is set; clear it "
                "(model.charge_filter = None) before training. A filter meant "
                "for training belongs in the config, long_range.charge_filter"
            )
        charge_filter = self.effective_charge_filter
        if charge_filter is None:
            return lambda charges: charges.projected
        total = charge_spin[:, 0] if charge_spin is not None else 0.0
        return lambda charges: filter_charges(
            charges.projected,
            total,
            charge_filter,
            mask=mask,
            fallback_weight=(
                None
                if charges.envelope is None or charge_spin is None
                else charges.envelope * mask
            ),
        )

    def _shared_long_range(
        self,
        shared: dict,
        term: LongRangeTerm,
        geometry: _Strained,
        atype: torch.Tensor,
        charge_spin: torch.Tensor | None,
        mask: torch.Tensor,
        filtered: Callable[[_Charges], torch.Tensor],
        deferred: dict | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """The long-range energy and its derivatives on the captured backbone.

        DeePMD-kit detaches ``edge_vec`` into its own leaf before the backbone
        runs, so the captured features depend on that leaf alone, not on
        ``geometry``'s. The charge response is therefore taken with respect to
        ``edge_vec`` and converted by DeePMD-kit's ``edge_force_virial``,
        exactly as the short-range energy's is; ``geometry``'s leaves carry
        the sum's explicit geometry dependence. The energy head's backward
        sets ``retain_graph=True``, which keeps the captured graph traversable
        here.

        With ``deferred`` the lower has not differentiated the short-range
        energy: it joins the sum here, one backward reaches the descriptor
        for both, and the force and virial of the edge gradient are the
        short-range term's and the charge response's together.
        """
        nf, nloc = atype.shape[0], atype.shape[1]
        create_graph = self.training
        charges = self._charges_from_features(
            shared["features"],
            shared["rot_mat"],
            atype,
            charge_spin,
            mask,
            (shared["edge_index"], shared["edge_vec"], shared["edge_mask"]),
            return_raw=True,
            equivariant=shared.get("equivariant"),
        )
        charge = filtered(charges)
        atom_energy = term(
            geometry.coord, charge, geometry.box, mask=mask, **charges.moments
        )
        field = induced = None
        if self.has_induced:
            # The field of the moments the energy above was summed with, and
            # every atom's linear response to it (`deepmd_lr.lr.induced`).
            field = long_range_field(
                term, geometry.coord, charge, geometry.box, mask, **charges.moments
            )
            induced, response = induced_dipoles(field, charges.polarizability)
            atom_energy = atom_energy + response.unsqueeze(-1).to(atom_energy.dtype)
        edge_vec = shared["edge_vec"]
        total = atom_energy.sum()
        if deferred:
            # The lower's leaf is the one the capture saw; the energies hang
            # off nothing else.
            edge_vec = deferred["graph"].edge_vec
            total = total + deferred["energy"].sum()
        grad_coord, grad_eps, g_e = torch.autograd.grad(
            total,
            [geometry.leaf, geometry.eps, edge_vec],
            create_graph=create_graph,
            retain_graph=True,
        )
        if deferred:
            response_force, response_virial = scatter_edge_gradient(
                g_e, deferred["graph"], deferred["n_cap"], differentiable=create_graph
            )
        else:
            response_force, _atom_virial, response_virial = edge_force_virial(
                g_e,
                edge_vec,
                shared["edge_index"],
                shared["edge_mask"],
                shared["n_node"],
            )
        born = None
        if self.compute_born:
            slope = None
            if self.effective_charge_filter is not None:
                # Each atom's charge derivative through the filter, at the
                # total it restored (`filter_slope`).
                slope = filter_slope(
                    charges.projected,
                    charge_spin[:, 0] if charge_spin is not None else 0.0,
                    self.effective_charge_filter,
                    mask,
                ).reshape(-1)
            # The Born tensor differentiates the LOCAL charges, not the
            # projected ones. The projection's shift is a global mean, which
            # couples every atom to every other one and would put unbounded
            # distant terms into a quantity that must be local -- see
            # `deepmd_lr/born.py` -- so it is held fixed in the positions: the
            # raw charges themselves without an envelope, ``w (raw + shift)``
            # with one.
            envelope = shift = None
            if charges.envelope is not None:
                envelope = charges.envelope.reshape(-1)
                shift = charges.shift[:, None].expand(nf, nloc).reshape(-1)
            # A second, cheaper VJP over the tape the gradient above left
            # alive; one pass covers every edge (`deepmd_lr.born`).
            born = born_charges(
                charge,
                charges.raw.reshape(-1),
                edge_vec,
                shared["edge_index"],
                shared["edge_mask"],
                create_graph=create_graph,
                eps_inf=self.eps_inf,
                dipole=(
                    None if charges.dipole is None else charges.dipole.reshape(-1, 3)
                ),
                weight=slope,
                envelope=envelope,
                shift=shift,
            )
        if born is not None and induced is not None:
            # The induced dipoles move with every atom: through the field's
            # own geometry (the coordinate leaf) and through the charges,
            # moments and polarizabilities (the edge vectors).
            born = born + screening_factor(self.eps_inf) * dipole_born_response(
                induced.reshape(-1, 3),
                edge_vec,
                shared["edge_index"],
                shared["edge_mask"],
                nf * nloc,
                create_graph,
                coord=geometry.leaf,
            ).reshape(nf, nloc, 3, 3).to(born.dtype)
            if not create_graph:
                born = born.detach()
        virial = (-grad_eps).reshape(nf, 3, 3) + response_virial.reshape(nf, 3, 3)
        if self.has_multipoles or self.has_induced:
            # With moments that are tensors, neither half is invariant under
            # a rotation on its own: turning the atoms at fixed dipoles
            # changes the energy, and so does turning the dipoles. The strain
            # is symmetric and drops the first half's antisymmetric part, the
            # edge sum keeps the second's; they cancel in the true virial,
            # which is the symmetric part of what is here.
            virial = 0.5 * (virial + virial.transpose(-1, -2))
        return {
            "atom_energy": atom_energy,
            "charge": charge,
            "shift": charges.shift,
            "force": -grad_coord + response_force.reshape(nf, nloc, 3),
            "virial": virial.reshape(nf, 9),
            "born": born,
            "dipole": charges.dipole,
            "quadrupole": charges.quadrupole,
            "induced_dipole": induced,
            "polarizability": charges.polarizability,
            "field": field,
        }

    def _direct_long_range(
        self,
        term: LongRangeTerm,
        geometry: _Strained,
        atype: torch.Tensor,
        charge_spin: torch.Tensor | None,
        mask: torch.Tensor,
        filtered: Callable[[_Charges], torch.Tensor],
        deferred: dict | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """The long-range energy and its derivatives from a second backbone
        pass on a graph strained with ``geometry``, for when the energy path
        did not go through the graph lower and nothing was captured. A lower
        that deferred its backward and still left no capture gets its
        short-range force and virial here, from a backward of its own."""
        self._refuse_compressed_fallback()
        if self.has_multipoles or self.has_induced:
            raise NotImplementedError(
                "a model with a multipole head or induced dipoles needs the "
                "shared backbone capture, but this forward took the fallback "
                "path, so the descriptor's equivariant node state was not "
                "captured"
            )
        if self.compute_born:
            # No captured `edge_vec`, so no cheap route to Z. Notably taken
            # under DP_CUDA_INFER >= 2, whose fused kernel bypasses
            # `descriptor.call_graph`.
            raise NotImplementedError(
                "Born effective charges need the shared backbone capture, "
                "but this forward took the fallback path, so no edge graph "
                "was captured. The usual cause is DP_CUDA_INFER >= 2 "
                "selecting a fused energy/force kernel; unset it (or set "
                "it below 2) for field simulations."
            )
        charges = self._predict_charges(
            geometry.leaf,
            atype,
            geometry.base_box,
            charge_spin,
            mask,
            strain=geometry.strain,
            return_raw=True,
        )
        charge = filtered(charges)
        atom_energy = term(geometry.coord, charge, geometry.box, mask=mask)
        grad_coord, grad_eps = torch.autograd.grad(
            atom_energy.sum(),
            [geometry.leaf, geometry.eps],
            create_graph=self.training,
        )
        nf, nloc = atype.shape[0], atype.shape[1]
        force, virial = -grad_coord, (-grad_eps).reshape(nf, 3, 3)
        if deferred:
            (g_e,) = torch.autograd.grad(
                deferred["energy"].sum(),
                deferred["graph"].edge_vec,
                create_graph=self.training,
            )
            short_force, short_virial = scatter_edge_gradient(
                g_e, deferred["graph"], deferred["n_cap"], differentiable=self.training
            )
            force = force + short_force.reshape(nf, nloc, 3)
            virial = virial + short_virial.reshape(nf, 3, 3)
        return {
            "atom_energy": atom_energy,
            "charge": charge,
            "shift": charges.shift,
            "force": force,
            "virial": virial.reshape(nf, 9),
            "born": None,
        }

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Short-range DPA4C energy plus the long-range electrostatic term.

        The backbone runs once, inside ``super().forward()``, and the charge
        head reads its output (a second descriptor pass was 18% of the forward
        at 6520 atoms).
        """
        if box is not None and not bool(box.detach().any()):
            # DeePMD-kit's data system hands non-periodic (`nopbc`) frames to
            # training as an all-zero box with `find_box = 0`, and the pt_expt
            # trainer passes it on. No real cell is all zeros: it means none,
            # which the short-range model and an `isolated` term both need.
            box = None
        if self.has_long_range:
            charge_spin = resolve_charge_spin(self, charge_spin, atype.shape[0], coord)
        elif self._compressed_charge_spin is not None:
            # Check only, so the short-range model passes its input on exactly
            # as the standard one does: the kernel reads the folded state, and
            # a different request would be silently dropped.
            resolve_charge_spin(self, charge_spin, atype.shape[0], coord)
        if (
            self.has_long_range
            and box is not None
            and not self.long_range_energy.needs_cell
        ):
            raise ValueError(
                "this model's long-range term is method 'isolated', which sums "
                "no periodic images, but the frame has a cell. A model trained "
                "with method 'isolated' runs on systems with no periodic axis."
            )
        with (
            self._capturing_backbone(atype) as captured,
            (
                self._deferring_backward()
                if self.has_long_range
                else contextlib.nullcontext(None)
            ) as deferred,
        ):
            short_range = super().forward(
                coord,
                atype,
                box=box,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                **kwargs,
            )
        if not self.has_long_range:
            out = short_range
        else:
            long_range = self._long_range(
                coord,
                atype,
                box,
                charge_spin,
                do_atomic_virial,
                shared=self._usable(captured),
                deferred=deferred or None,
            )
            out = self._combine(short_range, long_range)
        if self.hessian_rows > 0:
            # A Hessian loss: k rows of every frame's Hessian, one index set
            # for the batch, as the passes that build them; the loss takes
            # them one at a time, into the weights in training. Only a
            # pseudo-head computes them: its data alone carry labels.
            if not self._same_as_link:
                raise ValueError(_HESSIAN_ROWS_BRANCH)
            rows = sample_rows(
                3 * atype.shape[1],
                self.hessian_rows,
                coord.device,
                seed=self.hessian_row_seed,
                step=current_step() if self.training else None,
            )
            out = dict(out)
            out["hessian_rows"] = RowPasses(
                self,
                coord,
                atype,
                box,
                rows,
                charge_spin=charge_spin,
                fparam=fparam,
                aparam=aparam,
            )
        return out

    def hessian(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        charge_spin: Any = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        rows: Any = None,
    ) -> torch.Tensor:
        """The Hessian of the total energy in the positions, in eV/A^2: the
        short-range model, DeePMD-kit's bridging included, and the long-range
        term.

        ``(nf, 3 nloc, 3 nloc)``, atom-major (``3 i + axis``), or only the
        ``rows`` given, ``(nf, k, 3 nloc)``. Exact: autograd through the
        network and the long-range term by the chain rule of
        :mod:`deepmd_lr.hessian`. Differentiable in the weights in training
        mode. The inference kernels are off while it is taken, and a
        compressed model gives the Hessian of the network its tables
        approximate (:func:`~deepmd_lr.hessian.total_energy`).
        """
        nf, nloc = atype.shape[0], atype.shape[1]
        coord = coord.reshape(nf, nloc, 3)
        if box is not None:
            box = box.reshape(nf, 3, 3)
            if not bool(box.detach().any()):
                box = None  # DeePMD-kit's no-cell frame, as in `forward`
        if self.has_long_range or self._compressed_charge_spin is not None:
            # As the forward: a compressed model's at the state its tables
            # hold, and no other.
            charge_spin = resolve_charge_spin(self, charge_spin, nf, coord)
        if rows is None:
            rows = torch.arange(3 * nloc, device=coord.device)
        rows = torch.as_tensor(rows, device=coord.device).reshape(-1)
        return hessian_rows(
            self,
            coord,
            atype,
            box,
            rows,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            create_graph=self.training,
        )

    @staticmethod
    def _combine(
        short_range: dict[str, torch.Tensor], long_range: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """The short-range output with the long-range term added, plus the
        diagnostics: charges, the neutrality projection's per-frame shift
        ``(nf,)`` (which the ``ener_lr`` loss can penalise), Born charges if
        computed, and both energies separately."""
        out = dict(short_range)
        for key in ("energy", "atom_energy", "force", "virial"):
            if key in out:
                out[key] = short_range[key] + long_range[key]
        out["charge"] = long_range["charge"]
        out["charge_projection_shift"] = long_range["charge_projection_shift"]
        for key in (
            "born_charge",
            "dipole",
            "quadrupole",
            "induced_dipole",
            "polarizability",
            "field",
        ):
            if key in long_range:
                out[key] = long_range[key]
        out["energy_long_range"] = long_range["energy"]
        out["energy_short_range"] = short_range["energy"]
        return out

    def _refuse_export(self, what: str) -> None:
        """Refuse an interface that carries no cell, so cannot see the term.

        The exported artifact is traced from ``forward_lower_graph*``, which
        takes ``edge_vec`` and no cell. Left alone, ``dp freeze`` succeeds and
        the artifact silently drops the long-range energy: -93.74 eV against
        the eager model's -55.12 on one benchmark frame, the whole 38.6 eV
        long-range contribution gone without a word.
        """
        raise NotImplementedError(
            f"{what} is not supported for a 'dp_lr' model with a long_range "
            "block. The exported graph lower receives edge vectors and no "
            "cell, so it cannot evaluate the reciprocal-space term, and the "
            "artifact would silently contain only the short-range energy. "
            "For MD use deepmd_lr.ase.LongRangeCalculator, which drives the "
            "model through its full forward. Freezing the short-range model "
            "alone (omit `long_range`) still works."
        )

    def forward_lower_graph_exportable(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse to export a model whose long-range term cannot be traced."""
        if self.has_long_range:
            self._refuse_export("Graph-lower export (`dp freeze`)")
        return super().forward_lower_graph_exportable(*args, **kwargs)

    def forward_lower_graph_exportable_with_comm(
        self, *args: Any, **kwargs: Any
    ) -> Any:
        """Refuse the multi-rank export twin for the same reason."""
        if self.has_long_range:
            self._refuse_export("Graph-lower export (`dp freeze`)")
        return super().forward_lower_graph_exportable_with_comm(*args, **kwargs)

    def forward_lower(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse the dense lower path, which also carries no cell."""
        if self.has_long_range:
            self._refuse_export("The lower (neighbour-list) interface")
        return super().forward_lower(*args, **kwargs)

    def forward_lower_canonical_graph(self, *args: Any, **kwargs: Any) -> Any:
        """The compact canonical lower of a compressed model, which a
        compressed export traces and LAMMPS runs; refused with a long-range
        term, whose reciprocal part no lower carries."""
        if self.has_long_range:
            self._refuse_export("Canonical graph-lower export (compressed `dp freeze`)")
        return super().forward_lower_canonical_graph(*args, **kwargs)

    def forward_common_lower_graph(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        destination_order: torch.Tensor | None = None,
        destination_row_ptr: torch.Tensor | None = None,
        source_order: torch.Tensor | None = None,
        source_row_ptr: torch.Tensor | None = None,
        destination_sorted: bool = False,
        do_atomic_virial: bool = False,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """The graph lower, permitted only where the long-range term is added.

        ``DeepPot``/``dp test`` call this on a checkpoint and compiled
        training traces it, and it returns the short-range energy alone -- so
        outside a ``_capturing_backbone`` context it is refused for the same
        reason ``dp freeze`` is. ``forward`` and the partitioned driver hold
        that context and add the term themselves.

        Every compressed evaluation, serial or partitioned, passes through
        here, so the compressed kernel's preconditions are checked on every
        step (:meth:`_check_compressed_lower`).
        """
        if self.has_long_range and self._capture_depth == 0:
            self._refuse_export(
                "The graph-lower interface (DeepPot, `dp test`, compiled training)"
            )
        if _is_compressed(self):
            self._check_compressed_lower()
            if destination_order is None or destination_row_ptr is None:
                # The compressed kernel reads the edges through their CSR
                # views, and without them the descriptor falls back to the
                # uncompressed math without saying so. DeePMD-kit's own
                # forward attaches them for a plain model only: not for a
                # bridged composition, nor does a hand-built graph have them.
                (
                    _,
                    _,
                    _,
                    destination_order,
                    destination_row_ptr,
                    source_order,
                    source_row_ptr,
                ) = build_edge_csr(
                    edge_index,
                    edge_vec,
                    edge_mask,
                    int(atype.shape[0]),
                    destination_sorted=destination_sorted,
                )
        # A caller that adds its own terms on this graph takes the backward
        # too (`_deferring_backward`); an atomic virial and a spin are what
        # DeePMD-kit's own lower still has to assemble itself.
        lower = super().forward_common_lower_graph
        arguments: dict = {"do_atomic_virial": do_atomic_virial}
        if (
            self._deferred is not None
            and not do_atomic_virial
            and kwargs.get("spin") is None
        ):
            lower, arguments = self._lower_deferred, {}
        return lower(
            atype,
            n_node,
            n_local,
            edge_index,
            edge_vec,
            edge_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            destination_sorted=destination_sorted,
            **arguments,
            **kwargs,
        )

    def _check_compressed_lower(self) -> None:
        """Refuse a compressed graph-lower call the kernel would not serve.

        Without the operator or the right ``DP_CUDA_INFER``,
        ``DescrptDPA4C.call_graph`` falls back to the uncompressed math
        without saying so. A long-range model needs level 1 (at 2 a fused
        kernel bypasses the backbone the charge head shares); a short-range
        one may use 2, DeePMD-kit's faster fused energy/force pipeline.

        Training mode is the same fall-through, and is refused here rather
        than at compression: DeePMD-kit's ``dp compress`` compresses the
        model it has just deserialized, which is in training mode, and only
        serializes it. What must not happen is a forward in that state.
        """
        if self.training:
            raise RuntimeError(
                "a compressed model was called in training mode, where the "
                "descriptor skips its compressed kernel and runs the "
                "uncompressed math without saying so. Call `.eval()` first: "
                "a compressed DPA4C is an inference snapshot."
            )
        require_graph_kernel(self)
        if not _kernel_available():
            raise RuntimeError(_NO_KERNEL)
        level = cuda_infer_level()
        allowed = (1,) if self.has_long_range else (1, 2)
        if level not in allowed:
            raise RuntimeError(
                f"DP_CUDA_INFER={level} on a compressed model: at 0 the "
                "tables are built and never used"
                + (
                    ", at 2 a fused kernel bypasses the shared backbone the "
                    "charge head needs. Set DP_CUDA_INFER=1."
                    if self.has_long_range
                    else ". Set DP_CUDA_INFER=1 or 2 (2: the fused energy/force path)."
                )
            )

    def enable_compression(
        self,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
        *,
        charge_spin: Any = None,
    ) -> None:
        """Compress the DPA4C backbone for inference; the rest is untouched.

        Upstream's signature, kept so any caller of the DeePMD-kit method
        meets the same checks. For DPA4C only ``table_stride_1`` matters: the
        radial table spans ``[0, rcut]`` analytically, so the extrapolation,
        second stride and overflow check are all discarded upstream.

        What it commits you to (each refused rather than warned):

        * The compiled kernel must be loaded (see :mod:`deepmd_lr.compress`).
        * An inference snapshot. The model may be in either mode when it is
          compressed (``dp compress`` compresses the one it has just
          deserialized, in training mode, and serializes it), but it runs in
          evaluation mode only: a forward in training mode is refused
          (:meth:`_check_compressed_lower`), and DeePMD-kit refuses
          ``.train()`` on a compressed descriptor.
        * ``DP_CUDA_INFER`` becomes ``1`` if unset -- the one process-global
          side effect, because DeePMD-kit re-reads the variable on every call
          and offers no API for it. Level 2 is refused for a long-range model:
          its fused energy/force kernel bypasses ``descriptor.call_graph``,
          and with it the shared backbone, the charge response and the Born
          charges.
        * The frame condition is **folded into the tables**. With
          ``add_chg_spin_ebd`` the kernel reads the charge state baked in at
          this call, not the one passed at forward time; pass the run's
          ``charge_spin`` here, and a forward with a different one is refused.

        Nothing is persisted: the tables are a deterministic function of the
        weights, the stride and the charge state, and rebuild at load in well
        under a second.
        """
        level = self._check_compression_request(table_stride_1)
        state = self._charge_state_to_fold(charge_spin)
        descriptor = backbone(self).descriptor
        with _restored_on_failure(descriptor):
            super().enable_compression(
                table_extrapolate, table_stride_1, table_stride_2, check_frequency
            )
            if state is not None:
                descriptor.apply_charge_state(state)
        self._moment_table = None
        # Only successful compression changes the process-wide inference level.
        if level == 0:
            os.environ["DP_CUDA_INFER"] = "1"

    def _check_compression_request(self, table_stride_1: Any) -> int:
        """Refuse a compression this model could not run; the current
        ``DP_CUDA_INFER`` level."""
        if isinstance(table_stride_1, bool) or not isinstance(table_stride_1, Real):
            raise TypeError("table_stride_1 must be a positive finite number")
        if not math.isfinite(table_stride_1) or table_stride_1 <= 0:
            raise ValueError("table_stride_1 must be positive and finite")
        descriptor = backbone(self).descriptor
        if not hasattr(descriptor, "compress"):
            raise NotImplementedError(
                f"{type(descriptor).__name__} has no compressed form: "
                "compression is DeePMD-kit's tabulated kernel for DPA4C. Run "
                "this model uncompressed."
            )
        if not _kernel_available():
            raise RuntimeError(_NO_KERNEL)
        level = cuda_infer_level()
        if level >= 2 and self.has_long_range:
            raise RuntimeError(
                "DP_CUDA_INFER=2 selects the fused energy/force kernel, which "
                "bypasses `descriptor.call_graph`: the charge head could no "
                "longer share the backbone and Born charges would be refused. "
                "Set DP_CUDA_INFER=1, the level compression needs. (A model "
                "without `long_range` may use 2.)"
            )
        return level

    def _charge_state_to_fold(self, charge_spin: Any) -> list | None:
        """The validated ``[charge, multiplicity]`` to fold into the tables,
        or None for a descriptor without the frame-condition embedding."""
        if not backbone(self).add_chg_spin_ebd:
            return None
        from deepmd.utils.charge_state import validate_charge_state

        condition = torch.as_tensor(
            self.get_default_chg_spin() if charge_spin is None else charge_spin,
            dtype=torch.float64,
        ).reshape(-1)
        if condition.numel() != 2:
            raise ValueError("charge_spin must hold one [charge, multiplicity] pair")
        return list(validate_charge_state(condition.tolist()))

    def compute_or_load_stat(
        self, sampled_func: Any, *args: Any, **kwargs: Any
    ) -> None:
        """Compute statistics, tolerating a non-periodic training set.

        DeePMD-kit's ``make_stat_input`` returns an all-**zero** ``(nframes,
        9)`` box for a ``nopbc`` system rather than ``None``
        (``utils/model_stat.py``). Consumers test ``box is None``, so a
        singular cell reaches ``normalize_coord`` and training dies in
        ``linalg.inv`` before the first step. The training loop reads through
        ``DeepmdDataSetForLoader``, which does return ``None``; only the
        statistics pass sees the zeros, so they are normalized here. A zero box
        is never a legitimate cell, so this cannot mask a real problem.
        """

        def sanitized() -> Any:
            sampled = sampled_func()
            for frame in sampled:
                box = frame.get("box") if hasattr(frame, "get") else None
                if box is not None and not np.asarray(box).any():
                    frame["box"] = None
            return sampled

        return super().compute_or_load_stat(sanitized, *args, **kwargs)

    def enable_hessian(self) -> None:
        """Refuse DeePMD-kit's Hessian where it would be incomplete: its
        wrapper calls the atomic model directly, past the forward where the
        long-range term is added. :meth:`hessian` and the ``ener_lr`` loss's
        ``hessian_rows`` give the whole model's."""
        if self.has_long_range:
            raise NotImplementedError(_NO_HESSIAN)
        super().enable_hessian()

    def forward_ragged(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse the flat-node-axis path, which never reaches our forward.

        ``ModelWrapper`` routes a batch here whenever the dataset supplies
        ``n_node`` (``pt_expt/train/wrapper.py``), and the inherited
        implementation skips the long-range term, so training would silently
        optimize a short-range model. Only the LMDB dataset turns ragged
        batching on (``use_ragged_batches``); npy and HDF5 take ``forward``.
        Lift this once ``_long_range`` understands a flat node axis.
        """
        if self.has_long_range:
            raise NotImplementedError(
                "Ragged (flat node axis) batches are not supported for a "
                "'dp_lr' model with a long_range block. The long-range term "
                "reads a rectangular (nf, nloc) layout, and the inherited "
                "ragged path would return the short-range energy alone "
                "without raising. Use a dataset that yields rectangular "
                "batches (npy or HDF5 rather than LMDB), or drop the "
                "`long_range` block."
            )
        return super().forward_ragged(*args, **kwargs)

    def serialize(self) -> dict[str, Any]:
        """Serialize, stamping our own type so the round-trip returns this class.

        ``make_model`` delegates serialization to the atomic model, which tags
        itself ``standard``; left alone, model-level deserialization would
        route that to ``EnergyModel``.
        """
        data = super().serialize()
        if data.get("type") != _ATOMIC_MODEL_TYPE:
            # A bridged composition: remember what to rebuild it as.
            data[_WRAPPED_TYPE_KEY] = data["type"]
        data["type"] = MODEL_TYPE
        if self.has_long_range:
            data[LONG_RANGE_KEY] = {
                "charge_net": self.charge_fitting.serialize(),
                RECIPROCAL_KEY: self.long_range_energy.serialize(),
            }
            if self.has_multipoles:
                data[LONG_RANGE_KEY][MULTIPOLE_KEY] = self.multipole_fitting.serialize()
            if self.has_induced:
                data[LONG_RANGE_KEY][INDUCED_KEY] = self.induced_fitting.serialize()
            if self.trained_charge_filter is not None:
                data[LONG_RANGE_KEY]["charge_filter"] = list(self.trained_charge_filter)
            if self.charge_shield is not None:
                data[LONG_RANGE_KEY][CHARGE_SHIELD_KEY] = list(self.charge_shield)
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "LongRangeEnergyModel":
        """Restore the atomic model's own wire tag, then defer to the base."""
        data = data.copy()
        data["type"] = data.pop(_WRAPPED_TYPE_KEY, _ATOMIC_MODEL_TYPE)
        block = data.pop(LONG_RANGE_KEY, None)
        if data.pop(_RETIRED_ZBL_KEY, None) is not None:
            warnings.warn(_NO_ZBL, stacklevel=2)
        if data["type"] == _ATOMIC_MODEL_TYPE:
            model = super().deserialize(data)
        else:
            from deepmd.pt_expt.model.dp_linear_model import LinearEnergyModel

            model = cls(atomic_model_=LinearEnergyModel.deserialize(data).atomic_model)
        if block is not None:
            model.charge_fitting = BaseFitting.deserialize(block["charge_net"])
            if block.get(MULTIPOLE_KEY) is not None:
                model.multipole_fitting = BaseFitting.deserialize(block[MULTIPOLE_KEY])
            if block.get(INDUCED_KEY) is not None:
                model.induced_fitting = BaseFitting.deserialize(block[INDUCED_KEY])
            settings = block.get(RECIPROCAL_KEY, block.get(_LEGACY_RECIPROCAL_KEY))
            model.long_range_energy = build_term(settings, model.has_multipoles)
            model.trained_charge_filter = check_charge_filter(
                block.get("charge_filter")
            )
            model.set_charge_shield(block.get(CHARGE_SHIELD_KEY))
        return model
