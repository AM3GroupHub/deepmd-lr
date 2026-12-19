# SPDX-License-Identifier: MIT
"""Evaluate a model partition by partition and assemble the global result.

The short-range half is split across partitions; the long-range half is
gathered onto one device rather than distributed. That is a measurement: at
6520 atoms the descriptor costs 883 ms and the reciprocal term 73 ms, so the
descriptor is what is worth splitting, and the gather moves about 104 KB in
and 130 KB out.

Two things are necessarily global and so happen after the gather:

- **The total-charge projection.** ``sum_i q_i = Q_total`` is a constraint
  over every atom. Partitions produce *raw* charges and, for a model with a
  short-contact term, each owned atom's envelope; the projection runs once on
  the assembled vectors, the envelope as its weight.
- **The reciprocal sum itself**, a structure factor over every atom. Split
  across ranks in a LAMMPS domain decomposition it gave 2.0% error at 2 ranks
  and 36.5% at 8.

One call runs in phases: :func:`_launch` queues every partition's forward
with no host read, :func:`_gather` sums the owned atoms onto the first device,
:func:`_long_range_global` projects the charges and evaluates the sum there,
:func:`_born_charges_partitioned` (on request) and
:func:`_charge_response_force` take the backward passes per partition, and
:func:`_assembled` adds the terms up.

Devices are handled DistMLIP-style: one process, tensors moved with ``.to()``,
no ``torch.distributed``. Passing the same device several times
(``["cuda:0"] * 4``) is supported and is how the partitioning is tested on a
single-GPU machine.
"""

import contextlib
import copy
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    NamedTuple,
)

import numpy as np
import torch

from deepmd_lr.born import (
    dipole_born_response,
    edge_born_response,
    screening_factor,
)
from deepmd_lr.cell import pbc_flags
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
from deepmd_lr.lr.multipole import (
    IsolatedMultipoleEnergy,
    MultipoleLongRangeEnergy,
)
from deepmd_lr.model.lr_model import (
    _is_compressed,
    _leading,
    _run_backbone,
    _symmetric_strain,
    backbone,
    message_blocks,
    receptive_hops,
    require_one_hop,
)
from deepmd_lr.nvalchemi.born_csr import (
    edge_born_response_csr,
)
from deepmd_lr.nvalchemi.nlist import (
    GpuNeighborList,
)
from deepmd_lr.nvalchemi.partition import (
    Partition,
    partition_system,
)

__all__ = [
    "device_replicas",
    "evaluate_partitioned",
    "partition_charges",
    "partition_graph",
    "to_numpy",
]


class _Launched(NamedTuple):
    """What the launch phase keeps of one partition for the phases after it."""

    part: Partition
    out: dict
    raw: torch.Tensor | None
    node_coord: torch.Tensor
    eps: torch.Tensor | None
    graph: Any
    cap: torch.Tensor | None
    #: The owned atoms' short-contact envelope, attached to the graph like
    #: ``raw``; None for a model without one.
    envelope: torch.Tensor | None = None
    #: The owned atoms' dipoles ``(n_owned, 3)`` and quadrupoles ``(n_owned,
    #: 3, 3)`` from a multipole head, attached like ``raw`` and zero on
    #: excluded types; the envelope weighs them after the gather.
    dipole: torch.Tensor | None = None
    quadrupole: torch.Tensor | None = None
    #: The owned atoms' polarizabilities ``(n_owned,)`` or ``(n_owned, 3,
    #: 3)`` from an induced-dipole head, attached and masked like the moments.
    polarizability: torch.Tensor | None = None
    #: With one merged backward: what the graph lower left when it skipped
    #: its own (``LongRangeEnergyModel._deferring_backward``) -- the owned
    #: atoms' energy, still attached, and the graph whose ``edge_vec`` is the
    #: leaf everything on this partition hangs off. ``node_coord`` and ``eps``
    #: are then no part of the autograd graph. None with separate backwards.
    deferred: dict | None = None


@dataclass
class _Run:
    """One call of :func:`evaluate_partitioned`: the partitions on their
    devices and replicas, each one's coordinates where it runs, and the sums
    on the first device, ``home``, where everything is assembled."""

    parts: list[Partition]
    devices: list[Any]
    replicas: dict
    atype: Any
    rcut: float
    dtype: torch.dtype
    home: torch.device
    long_range: bool
    compute_virial: bool
    coord: torch.Tensor  # (N, 3) on `home`
    #: Per partition: its nodes' rows of ``coord`` on its own device, or None
    #: for a partition on ``home``, which gathers them out of ``coord``.
    rows: list
    force: torch.Tensor
    atom_energy: torch.Tensor
    raw_charge: torch.Tensor | None
    virial: torch.Tensor | None
    #: The short-contact envelope of every atom, gathered beside the raw
    #: charges; None for a model without one.
    envelope: torch.Tensor | None = None
    #: How many neighbour shells an atom's output reaches (1 for DPA4C).
    hops: int = 1
    #: One backward per partition for the short-range and the charge-response
    #: force together, in long-range inference.
    merged: bool = False
    #: Every atom's dipole ``(N, 3)`` and quadrupole ``(N, 3, 3)``, gathered
    #: beside the raw charges; None without a multipole head.
    dipole: torch.Tensor | None = None
    quadrupole: torch.Tensor | None = None
    #: Every atom's polarizability, gathered likewise; None without induced
    #: dipoles.
    polarizability: torch.Tensor | None = None

    @property
    def n_atoms(self) -> int:
        return self.coord.shape[0]


def _condition_on(model, charge_spin, device, dtype) -> torch.Tensor | None:
    """The frame condition on ``device``, resolved once rather than every step.

    Resolving it means uploading a Python pair and, for a compressed model,
    comparing it with the state folded into the tables -- each of which blocks
    the host until ``device`` has drained. The answer only depends on the
    requested pair, so it is kept on the replica under that pair. A tensor
    argument is resolved per call instead: it could be mutated in place, and
    then a cached copy would be quietly out of date.
    """
    if isinstance(charge_spin, torch.Tensor):
        return resolve_charge_spin(
            model, charge_spin, 1, torch.empty((), dtype=dtype, device=device)
        )
    requested = model.get_default_chg_spin() if charge_spin is None else charge_spin
    key = (
        torch.device(device),
        dtype,
        None if requested is None else tuple(float(x) for x in requested),
    )
    cache = model.__dict__.setdefault("_nvalchemi_conditions", {})
    if key not in cache:
        cache[key] = resolve_charge_spin(
            model, charge_spin, 1, torch.empty((), dtype=dtype, device=device)
        )
    return cache[key]


def _current_device(device) -> contextlib.AbstractContextManager:
    """Make ``device`` the CUDA *current* device for the block.

    Tensor placement alone is not enough for the compressed DPA4C operator:
    measured on two H200s, a compressed model whose every buffer sits on
    ``cuda:1`` returns forces wrong by 5 eV/A when ``cuda:0`` is current, and
    the right ones (1e-5 of the uncompressed reference) once ``cuda:1`` is
    current; the uncompressed path is indifferent. The operator evidently
    binds something (a stream, a workspace) to the current device rather than
    to its arguments' device. The switch is thread-local, not a
    synchronisation.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def device_replicas(model, devices) -> dict:
    """One model per distinct device.

    The weights have to be on each device, not just the tensors, or a
    partition on ``cuda:1`` meets parameters still on ``cuda:0`` (single-GPU
    testing hides this). The model already on the target device is used as is,
    so the single-device case allocates nothing extra. Replicas are read-only
    -- this is inference -- so there is no gradient to reduce across them.
    """
    home = next(model.parameters()).device
    replicas = {}
    for device in {torch.device(d) for d in devices}:
        if device == home:
            replicas[device] = model
            continue
        with _current_device(device):
            replicas[device] = copy.deepcopy(model).to(device).eval()
    return replicas


def _owned_charges(model, features, rot_mat, node_type, n_owned: int) -> torch.Tensor:
    """The charge head on the owned nodes alone, ``(n_owned,)``: a ghost's
    charge is its owner's to predict, and a head run on every node spends on
    the ghosts what it spends on the atoms."""
    return model.raw_charges(
        features[:n_owned], _leading(rot_mat, n_owned), node_type[:n_owned]
    )


def _on_nodes(owned_values: torch.Tensor, part: Partition) -> torch.Tensor:
    """Per-owned-atom values on the partition's node axis, zero on ghosts."""
    out = torch.zeros(part.n_node, dtype=owned_values.dtype, device=owned_values.device)
    out[: part.n_owned] = owned_values.detach()
    return out


def charges_from_capture(model, captured, node_type, n_owned: int):
    """Raw charges from already-computed descriptor features, and the
    short-contact envelope on the graph they were computed on (None for a
    model without one): ``(raw, envelope)`` for the owned atoms."""
    raw = _owned_charges(
        model, captured["features"], captured["rot_mat"], node_type, n_owned
    )
    envelope = model.charge_envelope(
        node_type, captured["edge_index"], captured["edge_vec"], captured["edge_mask"]
    )
    return raw, _leading(envelope, n_owned)


def partition_charges(model, graph, node_type, n_owned: int, charge_spin=None):
    """Raw (unprojected) charges for one partition's owned atoms, and their
    short-contact envelope (None for a model without one): ``(raw, envelope)``.

    Runs the shared descriptor and the charge head on the subgraph, mirroring
    ``LongRangeEnergyModel._predict_charges``. Only owned entries are kept:
    a ghost's neighbour shell is incomplete here, and its charge is produced
    correctly by whichever partition owns it. The projection is not applied:
    it is a global constraint, handled once the partitions are assembled.
    """
    model._refuse_compressed_fallback()
    features, rot_mat = _run_backbone(model, graph, node_type, charge_spin)
    raw = _owned_charges(model, features, rot_mat, node_type, n_owned)
    envelope = model.charge_envelope(
        node_type, graph.edge_index, graph.edge_vec, graph.edge_mask
    )
    return raw, _leading(envelope, n_owned)


def partition_graph(
    part: Partition,
    coord: np.ndarray,
    atype: np.ndarray,
    rcut: float,
    device: Any,
    dtype=torch.float64,
    requires_grad: bool = False,
    strain: torch.Tensor | None = None,
    with_csr: bool = False,
    rows: torch.Tensor | None = None,
):
    """Build one partition's neighbour graph: every edge into an owned atom,
    and for a descriptor that passes messages into the ghosts it reads
    (``Partition.n_centre``).

    The search is a :class:`~deepmd_lr.nvalchemi.nlist.GpuNeighborList`,
    cached on the partition and run at every call, with only the owned atoms
    as centres and the result compacted on the device with no host
    synchronisation. Searching only from owned atoms is what makes the
    assembled sum exact -- each edge survives in exactly one partition, the
    one owning its destination -- without an ownership mask. The whole system
    on one device (:func:`~deepmd_lr.nvalchemi.partition.whole_system`) is
    searched in the real cell with the real periodicity, the images carried as
    integer shifts; a partition's node set (owned atoms plus explicit ghost
    images) is searched non-periodically.

    With ``requires_grad`` the node coordinates are tracked, so the
    charge-response backward differentiates through this graph's ``edge_vec``
    instead of rebuilding it. With ``strain`` (a ``(3, 3)`` matrix, typically
    ``I + sym(eps)``) the finished vectors are deformed by it, which is all
    the virial needs: an edge vector is ``x_j + S H - x_i``, every term of
    which deforms alike, so no cell-differentiable search is required.

    ``coord`` may be a device tensor or a numpy array; either way the node set
    is gathered on ``device`` with :meth:`Partition.views`. ``rows``, when
    given, is that gather already made: the partition's atoms in node order
    (owned, then ghosts), on ``device``, without their offsets -- what a
    caller on another device sends in place of every atom. ``with_csr`` asks
    for the destination and source CSR views the compressed kernel needs; a
    compressed model then takes the kernel's float32 vectors over the list's
    fixed-capacity buffers (its kernels walk the CSR rows and never see the
    tail), unless the charge response needs ``edge_vec`` differentiable. An
    uncompressed model gets vectors in its own precision on a compact edge
    axis, since its array-API descriptor processes every edge it is handed.

    Returns ``(graph, node_type_flat, node_coord)``; ``node_coord`` is the
    unstrained leaf, so a backward reaches both it and the strain.
    """
    v = part.views(device, dtype)
    if rows is not None:
        nodes = rows.detach().to(device=device, dtype=dtype) + v["node_shift"]
    else:
        coord_t = (
            coord
            if isinstance(coord, torch.Tensor)
            else torch.as_tensor(np.asarray(coord, dtype=np.float64))
        )
        c = coord_t.detach().to(device=device, dtype=dtype)
        # The whole system's nodes are the atoms, in order: no gather, no shift.
        nodes = c if part.is_whole_system else c[v["ids"]] + v["node_shift"]
    node_coord = nodes.unsqueeze(0).clone().requires_grad_(requires_grad)
    node_type = part.types_on(atype, device).unsqueeze(0)

    nlist = part.neighbor_list_on(device)
    if nlist is None:
        # Float64 vectors when they will be differentiated (the charge
        # response) or the model runs uncompressed; the compressed
        # short-range model takes the float32 ones.
        keep64 = requires_grad or not with_csr
        if part.is_whole_system:
            # `v["cell"]` is the tensor `Partition.set_cell` keeps current. A
            # system with no periodic axis has no cell to search: the list
            # boxes the atoms itself (their bounding box plus a margin, fixed
            # at the first search; an atom that later leaves it is clamped
            # into an edge cell, which keeps the search complete).
            nlist = GpuNeighborList(
                part.n_node,
                rcut,
                device,
                cell=v["cell"] if any(part.periodic) else None,
                pbc=part.periodic,
                float64_vectors=keep64,
            )
        else:
            nlist = GpuNeighborList(
                part.n_node,
                rcut,
                device,
                cell=None,
                targets=torch.arange(
                    part.n_search, dtype=torch.int32, device=torch.device(device)
                ),
                float64_vectors=keep64,
            )
        part.store_neighbor_list(device, nlist)
    nlist.search(nodes)
    if with_csr and not requires_grad:
        graph = nlist.graph()
    elif with_csr:
        graph = nlist.graph(node_coord, strain, dtype=torch.float32)
    else:
        graph = nlist.graph(node_coord, strain, dtype=dtype, compact=True)
        # Without the CSR views the uncompressed path assembles forces with
        # the array-API scatter.
        graph.destination_order = graph.source_order = None
        graph.destination_row_ptr = graph.source_row_ptr = None
        graph.destination_sorted = False
    return graph, node_type.reshape(-1), node_coord


def check_long_range_boundary(model: Any, pbc, term: Any = None) -> None:
    """Refuse a long-range term whose boundary is not the system's.

    ``term`` is the one about to be evaluated, by default the model's own.
    Unchecked, the term simply runs: an ``isolated`` term on a periodic cell
    sums no images, and a slab term corrects a cell that is periodic along z.
    On the 192-atom water box that was 1.1 eV and 0.03 eV off.
    """
    if not getattr(model, "has_long_range", False):
        return
    if term is None:
        term = model.long_range_energy
    expected = (
        tuple(bool(p) for p in term.pbc) if term.needs_cell else (False, False, False)
    )
    have = pbc_flags(pbc)
    if have != expected:
        method = getattr(term, "method", getattr(term, "METHOD", "?"))
        raise ValueError(
            f"the long-range term ('{method}', pbc {list(expected)}) does not "
            f"match the system's pbc {list(have)}. DistributedEvaluator builds "
            "the term the system needs; evaluate_partitioned takes one as "
            "long_range_energy=model.long_range_energy_for(cell, pbc)."
        )


def evaluate_partitioned(
    model: Any,
    coord: np.ndarray,
    atype: np.ndarray,
    cell: np.ndarray,
    n_partitions: int = 1,
    devices: list[Any] | None = None,
    pbc=(True, True, True),
    dtype=torch.float64,
    partitions: list[Partition] | None = None,
    replicas: dict | None = None,
    compute_virial: bool = False,
    charge_spin: torch.Tensor | tuple[float, float] | None = None,
    compute_born: bool = False,
    eps_inf: float = 1.0,
    long_range_energy: Any = None,
    charge_filter: tuple[float, float] | None = None,
    atype_device: torch.Tensor | None = None,
    merge_backward: bool = False,
) -> dict[str, Any]:
    """Run ``model`` over spatial partitions and assemble the global result.

    Everything is assembled on the gather device (the first of ``devices``)
    and **returned there**: per-partition forces, energies and charges are
    moved device-to-device and scatter-added with ``index_add_`` -- the
    ghost-force reverse communication of a domain-decomposed code, done as a
    device primitive. A caller that wants numpy arrays converts explicitly
    with :func:`to_numpy`, which makes the download a visible line.

    Parameters
    ----------
    partitions
        Reuse a previously built partitioning instead of rebuilding. Valid as
        long as its halo still covers every neighbour -- see the skin logic in
        :class:`~deepmd_lr.nvalchemi.evaluator.DistributedEvaluator`.
    charge_spin
        Global (total charge, spin multiplicity), shared by every partition.
        If omitted, use the model's configured default condition.
    eps_inf
        High-frequency dielectric constant. The returned ``charge`` and
        ``born_charge`` are multiplied by ``sqrt(eps_inf)`` -- the screened
        charges ``q~`` for which the Coulomb energy reads
        ``q~_i q~_j / (4 pi eps_0 eps_inf r)``. Energies and forces are
        evaluated with the model's own charges and are unchanged. ``1.0`` is
        vacuum. See :func:`deepmd_lr.born.screening_factor`.
    long_range_energy
        The long-range term to evaluate, by default ``model.long_range_energy``.
        :class:`~deepmd_lr.nvalchemi.evaluator.DistributedEvaluator` passes
        the one it built for its cell and pbc, which leaves the model alone.
    charge_filter
        ``(c_t, delta)``: switch charges below about ``c_t`` off, smoothly,
        after the projection (:func:`~deepmd_lr.fitting.charge.filter_charges`).
        A simulation-only setting; refused with Born charges.
    atype_device
        ``atype`` already on the gather device, for the long-range term. A
        caller that evaluates every step keeps one copy rather than paying a
        pageable upload per call; ``cell`` may likewise be a device tensor.
    merge_backward
        Take the short-range and the charge-response force in one backward
        pass per partition during long-range inference: the same total force
        and virial for one descriptor backward fewer. The two are then not
        told apart: ``force_charge_response`` and ``virial_charge_response``
        are absent from the result, and ``force`` and ``virial`` are the
        totals. Born tensors add the one backward of their own either way.

    Returns
    -------
    dict
        Device tensors on the gather device, scalars as 0-d tensors:
        ``energy``, ``force`` ``(N, 3)``, ``atom_energy`` ``(N,)``, and when the
        model carries a long-range term also ``charge`` ``(N,)``,
        ``energy_short_range``, ``energy_long_range``, and ``dE_dq`` ``(N,)``
        -- the last is what :func:`_charge_response_force` backpropagates
        through each partition's charge head.
    """
    charge_filter = _validated(model, pbc, long_range_energy, charge_filter)
    run = _prepared(
        model,
        coord,
        atype,
        cell,
        n_partitions,
        devices,
        pbc,
        dtype,
        partitions,
        replicas,
        compute_virial,
        merge_backward,
    )
    launched = _launch(run, charge_spin)
    _gather(run, launched)

    energy = run.atom_energy.sum()
    result = {"energy": energy, "force": run.force, "atom_energy": run.atom_energy}
    if compute_virial:
        result["virial"] = run.virial.clone()
        result["virial_short_range"] = run.virial.clone()
    if not run.long_range:
        return result

    result["energy_short_range"] = energy
    result.update(
        _long_range_global(
            run.replicas[run.home],
            run.coord,
            cell,
            run.raw_charge,
            run.home,
            dtype,
            compute_virial=compute_virial,
            atype=atype if atype_device is None else atype_device,
            charge_spin=charge_spin,
            term=long_range_energy,
            charge_filter=charge_filter,
            envelope=run.envelope,
            dipole=run.dipole,
            quadrupole=run.quadrupole,
            polarizability=run.polarizability,
            induced_born=compute_born,
        )
    )
    born_grads = None
    if compute_born:
        # Before the charge-response force, which backpropagates through the
        # same raw charges without retaining the graph.
        result["born_charge"], born_grads = _born_charges_partitioned(
            run,
            launched,
            result["charge"],
            eps_inf,
            result["charge_shift"],
            result.get("filter_slope"),
        )
        if run.polarizability is not None:
            result["born_charge"] = result["born_charge"] + screening_factor(
                eps_inf
            ) * _induced_born(run, launched, result.pop("induced_born"))
    response = _charge_response_force(
        run,
        launched,
        result["dE_dq"],
        born_grads,
        result.get("dE_dw"),
        (result.get("dE_dmu"), result.get("dE_dQ"), result.get("dE_dalpha")),
    )
    return _assembled(result, response, compute_virial, eps_inf, run.merged)


def _validated(model, pbc, long_range_energy, charge_filter):
    """The checked charge filter; a term whose boundary is not the system's
    and induced dipoles on a term that takes no dipoles are refused."""
    check_long_range_boundary(model, pbc, long_range_energy)
    term = long_range_energy or getattr(model, "long_range_energy", None)
    if getattr(model, "has_induced", False) and not isinstance(
        term, (MultipoleLongRangeEnergy, IsolatedMultipoleEnergy)
    ):
        raise ValueError(
            "induced dipoles need a long-range term that takes dipoles, for "
            "their field: pass long_range_energy="
            "model.long_range_energy_for(cell, pbc, multipoles=True)"
        )
    return check_charge_filter(charge_filter)


def _halo_hops(model) -> int:
    """How many cutoffs deep a partition's halo has to be for ``model``;
    refused for a DPA4 of more than one interaction block.

    The halo is one cutoff per neighbour shell the descriptor reaches, and a
    partition holds every atom inside it: at three blocks and a 6 A cutoff
    that is 24 A on each face. Partitions are therefore offered for one block
    only (two cutoffs with the environment seed, one without); a deeper model
    runs on one device, which has no halo.
    """
    hops = receptive_hops(model)
    if hops is None:
        require_one_hop(model, "A partition with a halo of ghost atoms")
    blocks = message_blocks(model)
    if blocks > 1:
        name = type(backbone(model).descriptor).__name__
        raise NotImplementedError(
            f"this {name} passes messages in {blocks} blocks: several devices "
            "(partitions with a halo) are supported for one such block only, "
            f"since the halo would be {hops} cutoffs deep on every face. Run "
            "it on one device, which needs no halo."
        )
    return hops


def _prepared(
    model,
    coord,
    atype,
    cell,
    n_partitions: int,
    devices,
    pbc,
    dtype,
    partitions,
    replicas,
    compute_virial: bool,
    merge_backward: bool = False,
) -> _Run:
    """The partitions (those given, or a decomposition of ``coord``) on their
    devices and replicas, their coordinates where they run, the zeroed sums."""
    rcut = float(model.get_rcut())
    coord_np = (
        None if isinstance(coord, torch.Tensor) else np.asarray(coord, dtype=np.float64)
    )
    parts = partitions
    if parts is None:
        host = coord.detach().cpu().numpy() if coord_np is None else coord_np
        parts = partition_system(
            host,
            cell,
            rcut,
            n_partitions,
            pbc,
            hops=_halo_hops(model),
        )
    elif any(len(part.ghost) for part in parts):
        _halo_hops(model)
        if any(len(part.ghost) and part.n_centre is None for part in parts):
            # Partitions built with a halo of one cutoff and edges into owned
            # atoms only: wrong, without an error, for a deeper descriptor.
            require_one_hop(model, "A partition with a halo of one cutoff")
    if devices is None:
        devices = [next(model.parameters()).device] * len(parts)
    if len(devices) != len(parts):
        raise ValueError(
            f"{len(devices)} devices for {len(parts)} partitions; pass one "
            "device per partition (repeats are allowed)"
        )
    if replicas is None:
        replicas = device_replicas(model, devices)
    long_range = getattr(model, "has_long_range", False)

    home = torch.device(devices[0])
    coord_t = (
        coord.detach().to(device=home, dtype=dtype)
        if isinstance(coord, torch.Tensor)
        else torch.as_tensor(coord_np, dtype=dtype, device=home)
    )
    n_atoms = coord_t.shape[0]
    force = torch.zeros((n_atoms, 3), dtype=dtype, device=home)
    atom_energy = torch.zeros(n_atoms, dtype=dtype, device=home)
    raw_charge = torch.zeros(n_atoms, dtype=dtype, device=home) if long_range else None
    envelope = (
        torch.ones(n_atoms, dtype=dtype, device=home)
        if long_range and getattr(model, "has_charge_envelope", False)
        else None
    )
    virial = torch.zeros((3, 3), dtype=dtype, device=home) if compute_virial else None
    # A partition on another device is sent its own rows, gathered here: its
    # owned atoms and ghosts, a fraction of the system that shrinks with the
    # partition count, where a copy of every atom per device did not. All of
    # them are queued before any forward because a cross-device copy runs on
    # the SOURCE device's stream, behind whatever is already queued there.
    rows = [
        None
        if torch.device(device) == home
        else coord_t[part.views(home, dtype)["ids"]].to(torch.device(device))
        for part, device in zip(parts, devices, strict=True)
    ]
    return _Run(
        parts=parts,
        devices=devices,
        replicas=replicas,
        atype=atype,
        rcut=rcut,
        dtype=dtype,
        home=home,
        long_range=long_range,
        compute_virial=compute_virial,
        coord=coord_t,
        rows=rows,
        force=force,
        atom_energy=atom_energy,
        raw_charge=raw_charge,
        virial=virial,
        envelope=envelope,
        # 0 for a reach this module cannot tell: never taken for one hop.
        hops=receptive_hops(model) or 0,
        merged=merge_backward and long_range and not model.training,
        dipole=_moment_buffer(model, 1, n_atoms, (3,), dtype, home),
        quadrupole=_moment_buffer(model, 2, n_atoms, (3, 3), dtype, home),
        polarizability=_polarizability_buffer(model, n_atoms, dtype, home),
    )


def _moment_buffer(model, degree: int, n_atoms: int, shape, dtype, device):
    """The zeroed sum of every atom's moment of ``degree``, or None for a
    model whose multipole head stops below it."""
    head = getattr(model, "multipole_fitting", None)
    if head is None or head.lmax < degree:
        return None
    return torch.zeros((n_atoms, *shape), dtype=dtype, device=device)


def _polarizability_buffer(model, n_atoms: int, dtype, device):
    """The zeroed sum of every atom's polarizability, or None for a model
    without induced dipoles."""
    head = getattr(model, "induced_fitting", None)
    if head is None:
        return None
    shape = (3, 3) if head.anisotropic else ()
    return torch.zeros((n_atoms, *shape), dtype=dtype, device=device)


def _launch(run: _Run, charge_spin) -> list[_Launched]:
    """Every partition's forward, queued without touching the host.

    A host read here would synchronise, and the partition on the next device
    could not start until this one finished. Kernel launches are asynchronous
    and each device has its own stream, so a device keeps computing while the
    host moves on. The host is one thread, though, and queuing a model's
    forward takes it a few milliseconds: with one whole partition queued at a
    time, the last device would sit idle for as long as all the others take
    to queue. So every neighbour search is queued first -- a few kernel
    launches each -- and each device builds its list while the host queues
    the forwards of the devices before it. The loops are deliberately
    single-threaded; ``docs/partitioned-md.md`` records why threads were
    tried and removed.
    """
    searched = [
        _search_one(run, part, device, rows)
        for part, device, rows in zip(run.parts, run.devices, run.rows, strict=True)
    ]
    return [
        _launch_one(run, part, device, found, charge_spin)
        for part, device, found in zip(run.parts, run.devices, searched, strict=True)
    ]


def _search_one(run: _Run, part: Partition, device, rows) -> tuple:
    """One partition's neighbour graph on its own device: ``(graph, node
    types, node coordinates, strain leaf or None)``."""
    dtype = run.dtype
    with _current_device(device):
        local = run.replicas[torch.device(device)]
        # One strain leaf per partition: a leaf lives on one device, and the
        # virial is a sum of contributions, so summed gradients are the same.
        # A merged backward stops at the edge vectors, the leaf the lower
        # makes of them: no differentiable path to the coordinates and no
        # strain leaf, since the edge scatter returns the virial.
        eps = strain = None
        if run.compute_virial and not run.merged:
            eps, strain = _symmetric_strain(dtype, device)
        graph, node_type, node_coord = partition_graph(
            part,
            run.coord,
            run.atype,
            run.rcut,
            device,
            dtype,
            requires_grad=run.long_range and not run.merged,
            strain=strain,
            with_csr=_is_compressed(local),
            rows=rows,
        )
    return graph, node_type, node_coord, eps


def _launch_one(run: _Run, part: Partition, device, found, charge_spin) -> _Launched:
    """One partition's forward on its own device, on the graph
    :func:`_search_one` found. A function rather than a loop body so each
    partition's captured features are released when it returns, before the
    next one runs."""
    dtype = run.dtype
    graph, node_type, node_coord, eps = found
    with _current_device(device):
        local = run.replicas[torch.device(device)]
        condition = _condition_on(local, charge_spin, device, dtype)
        n_node, n_local = part.counts_on(device)
        # The model's own capture context records the backbone output the
        # charge head reuses, and it is what permits the graph lower -- a
        # caller outside one would be reporting the short-range energy alone.
        capture = (
            local._capturing_backbone(node_type)
            if run.long_range
            else contextlib.nullcontext({})
        )
        with contextlib.ExitStack() as stack:
            captured = stack.enter_context(capture)
            if part.n_owned < part.n_node:
                # The energy head on the owned atoms: the lower would run it
                # on the ghosts as well, and zero what it found there.
                stack.enter_context(local._fitting_owned_nodes(part.n_owned))
            # Merged: the lower stops after the atomic energies and leaves
            # their backward to wait for the charge response.
            deferred = (
                stack.enter_context(local._deferring_backward()) if run.merged else None
            )
            out = local.forward_common_lower_graph(
                node_type,
                n_node,
                n_local,
                graph.edge_index,
                graph.edge_vec,
                graph.edge_mask,
                destination_order=graph.destination_order,
                destination_row_ptr=graph.destination_row_ptr,
                source_order=graph.source_order,
                source_row_ptr=graph.source_row_ptr,
                destination_sorted=graph.destination_sorted,
                charge_spin=condition,
            )
        if deferred:
            # The lower's graph from here on: the same edges, with the leaf
            # the energies hang off as its `edge_vec`. A second descriptor
            # pass, where the capture cannot be used, must hang off it too.
            graph = deferred["graph"]
        # Charges from the same descriptor pass the energy head just ran, kept
        # attached for the charge-response backward; a second pass only when
        # the capture cannot carry the gradient.
        raw = envelope = cap_edge_vec = None
        if run.long_range:
            if local._usable(captured) is not None:
                raw, envelope = charges_from_capture(
                    local, captured, node_type, part.n_owned
                )
                cap_edge_vec = captured["edge_vec"]
            else:
                raw, envelope = partition_charges(
                    local, graph, node_type, part.n_owned, condition
                )
        dipole = quadrupole = polarizability = None
        if run.dipole is not None:
            dipole, quadrupole = _partition_moments(
                local, captured, node_type, part.n_owned
            )
        if run.polarizability is not None:
            polarizability = _partition_polarizability(
                local, captured, node_type, part.n_owned
            )
        return _Launched(
            part,
            out,
            raw,
            node_coord,
            eps,
            graph,
            cap_edge_vec,
            envelope,
            dipole,
            quadrupole,
            polarizability,
            deferred or None,
        )


def _partition_moments(model, captured, node_type, n_owned: int):
    """The owned atoms' dipoles and quadrupoles from the captured backbone,
    attached to the partition's graph and zero on the types the charge head
    excludes."""
    if model._usable(captured) is None or "equivariant" not in captured:
        raise NotImplementedError(
            "a model with a multipole head needs the shared backbone capture, "
            "but this partition's forward did not give one"
        )
    owned_type = node_type[:n_owned]
    dipole, quadrupole = model.raw_moments(
        captured["features"][:n_owned], captured["equivariant"][:n_owned], owned_type
    )
    keep = charge_mask(model, owned_type[None])[0].to(dipole.dtype)
    dipole = dipole * keep[:, None]
    if quadrupole is not None:
        quadrupole = quadrupole * keep[:, None, None]
    return dipole, quadrupole


def _partition_polarizability(model, captured, node_type, n_owned: int):
    """The owned atoms' polarizabilities from the captured backbone, attached
    to the partition's graph and zero on the types the charge head
    excludes."""
    if model._usable(captured) is None:
        raise NotImplementedError(
            "a model with induced dipoles needs the shared backbone capture, "
            "but this partition's forward did not give one"
        )
    owned_type = node_type[:n_owned]
    equivariant = captured.get("equivariant")
    if equivariant is not None:
        equivariant = equivariant[:n_owned]
    alpha = model.raw_polarizability(
        captured["features"][:n_owned], equivariant, owned_type
    )
    keep = charge_mask(model, owned_type[None])[0].to(alpha.dtype)
    return alpha * keep.reshape(-1, *([1] * (alpha.dim() - 1)))


def _gather(run: _Run, launched: list[_Launched]) -> None:
    """Short-range energies, forces, virial and raw charges onto ``home``.

    The transfers are device-to-device and the scatter-adds device
    primitives; ``.to()`` between devices orders on the streams without
    synchronising the host. Each atom's energy and charge come from its one
    owner; forces from every node, ghosts included, since a ghost carries the
    reaction to an owned atom's edge and that belongs to the ghost's owner.
    Each edge survives in exactly one partition, so the virials sum exactly.
    """
    home, dtype = run.home, run.dtype
    for item in launched:
        part, out, raw, envelope = item.part, item.out, item.raw, item.envelope
        v = part.views(home, dtype)
        per_atom = out["energy"].reshape(-1).detach().to(home, dtype)
        # With one merged backward the force and virial come later, from
        # `_charge_response_force`; the lower's own are then zero.
        node_force = None
        if not run.merged:
            if run.compute_virial:
                run.virial += (
                    out["energy_derv_c_redu"].reshape(3, 3).detach().to(home, dtype)
                )
            # `energy_derv_r` is already the force, not the energy gradient.
            node_force = (
                out["energy_derv_r"].reshape(part.n_node, 3).detach().to(home, dtype)
            )
        moments = (
            (run.dipole, item.dipole),
            (run.quadrupole, item.quadrupole),
            (run.polarizability, item.polarizability),
        )
        if part.is_whole_system:
            # Nodes are the atoms in order: the sums have one term each.
            run.atom_energy.copy_(per_atom)
            if node_force is not None:
                run.force.copy_(node_force)
            if run.long_range:
                run.raw_charge.copy_(raw.detach().to(home, dtype))
            if envelope is not None:
                run.envelope.copy_(envelope.detach().to(home, dtype))
            for buffer, moment in moments:
                if moment is not None:
                    buffer.copy_(moment.detach().to(home, dtype))
            continue
        run.atom_energy.index_add_(0, v["owned"], per_atom[: part.n_owned])
        if node_force is not None:
            run.force.index_add_(0, v["ids"], node_force)
        if run.long_range:
            run.raw_charge.index_copy_(0, v["owned"], raw.detach().to(home, dtype))
        if envelope is not None:
            run.envelope.index_copy_(0, v["owned"], envelope.detach().to(home, dtype))
        for buffer, moment in moments:
            if moment is not None:
                buffer.index_copy_(0, v["owned"], moment.detach().to(home, dtype))


def _assembled(
    result: dict,
    response: tuple,
    compute_virial: bool,
    eps_inf: float,
    merged: bool = False,
) -> dict:
    """``result`` with the short-range, long-range and charge-response terms
    added up, and the reported charges screened. With one merged backward
    ``response`` already holds the short-range force and virial, and the
    charge response is not reported on its own."""
    response_force, response_virial = response
    result["energy"] = result["energy_short_range"] + result["energy_long_range"]
    result["atom_energy_short_range"] = result["atom_energy"]
    result["atom_energy"] = result["atom_energy"] + result["atom_energy_long_range"]
    result["force"] = result["force"] + result["force_long_range"] + response_force
    if not merged:
        result["force_charge_response"] = response_force
    if compute_virial:
        result["virial"] = (
            result["virial"] + result["virial_long_range"] + response_virial
        )
        if merged:
            del result["virial_short_range"]
        else:
            result["virial_charge_response"] = response_virial
    # The energy used the model's own charges; only the report is screened,
    # after the Born tensor took the unscaled ones for its delta term.
    factor = screening_factor(eps_inf)
    if factor != 1.0:
        for key in ("charge", "dipole", "quadrupole", "induced_dipole"):
            if key in result:
                result[key] = result[key] * factor
    return result


def to_numpy(result: dict) -> dict:
    """Copy a :func:`evaluate_partitioned` result to the host.

    Arrays become numpy, 0-d tensors become Python floats. This is the only
    download in the pipeline and it is the caller's explicit choice, so a step
    that never reads a result on the host never pays for one.
    """
    return {key: _to_host(value) for key, value in result.items()}


def _to_host(value):
    """A tensor as numpy -- a 0-d one as a Python float; anything else as is."""
    if not isinstance(value, torch.Tensor):
        return value
    value = value.detach()
    return float(value) if value.ndim == 0 else value.cpu().numpy()


def _csr_views(graph) -> bool:
    return (
        graph.destination_row_ptr is not None
        and graph.source_order is not None
        and graph.source_row_ptr is not None
    )


def _born_charges_partitioned(
    run: _Run,
    launched: list[_Launched],
    charge,
    eps_inf: float,
    shift=None,
    slope=None,
) -> tuple[torch.Tensor, list]:
    r"""Born effective charge tensors, assembled across partitions.

    The global projection touches only the :math:`q_i\delta_{\alpha\beta}`
    term, which arrives already projected (``charge``). The derivative half
    uses the **raw** charges of the atoms a partition owns, which its halo
    covers in full (one cutoff for DPA4C, one per shell for DPA4), and
    therefore partitions exactly. With a short-contact envelope the local
    charge is ``w (raw + shift)`` at the fixed ``shift`` the projection
    found, as local as the raw one; with a charge filter it is scaled by
    each atom's ``slope`` (:func:`~deepmd_lr.fitting.charge.filter_slope`).
    Each partition contributes both halves of
    the pair sum for every edge it owns::

        + 1/2 (r_e (x) g_e)  ->  dst(e)     always owned
        - 1/2 (r_e (x) g_e)  ->  src(e)     owned OR a ghost

    A directed edge survives only in the partition owning its destination, so
    summing over partitions reproduces the serial tensor with no double
    counting; a src half on a ghost is scatter-added to its owner, as ghost
    forces are. Neither partition sees all of an atom's terms alone: its
    source edges may live in a neighbour's partition.

    With the GPU list's CSR views and float32 vectors the edge half is summed
    along the rows by :func:`~deepmd_lr.nvalchemi.born_csr.edge_born_response_csr`;
    otherwise by the array-API :func:`~deepmd_lr.born.edge_born_response`.

    Returns the screened tensor and, per partition, the unweighted cotangent
    ``d raw / d edge_vec``, which :func:`_charge_response_force` reuses
    instead of a second backward. ``None`` where no capture was used, and
    with a short-contact envelope or a filter, whose factors are in the
    cotangent.
    """
    home, dtype = run.home, run.dtype
    born = torch.zeros((run.n_atoms, 3, 3), dtype=dtype, device=home)
    contributions = []
    unweighted = []
    # The shift goes to every device before any backward is queued
    # (:func:`_sent_ahead` says why).
    shifts = [
        None
        if item.envelope is None
        else shift.to(device=item.raw.device, dtype=item.raw.dtype)
        for item in launched
    ]
    slopes = [
        None
        if slope is None
        else slope[item.part.views(home, dtype)["owned"]].to(
            device=item.raw.device, dtype=item.raw.dtype
        )
        for item in launched
    ]
    # Every backward is launched before anything is transferred, as in the
    # forward pass.
    for item, shift_here, slope_here in zip(launched, shifts, slopes, strict=True):
        part, raw, graph, cap = item.part, item.raw, item.graph, item.cap
        with _current_device(raw.device):
            # One VJP per partition: `raw` holds owned atoms only and every
            # kept edge has an owned destination, so this is exactly
            # d raw_{dst(e)} / d edge_vec_e. With a captured backbone the
            # features hang off the leaf `forward_common_lower_graph` made,
            # numerically identical to `graph.edge_vec`.
            leaf = cap if cap is not None else graph.edge_vec
            local = raw
            if item.envelope is not None:
                shifted = raw + shift_here
                local = item.envelope * shifted
            if slope_here is not None:
                local = slope_here.reshape(local.shape) * local
            (g,) = torch.autograd.grad(local.sum(), leaf, retain_graph=True)
            # The charge response may reuse this cotangent only where it is
            # `d raw_dst / d edge_vec`, each edge reaching its own
            # destination's charge alone: a one-hop descriptor.
            reusable = None
            unscaled = item.envelope is None and slope_here is None
            if cap is not None and run.hops == 1 and unscaled:
                reusable = g
            vec = graph.edge_vec.detach()
            if (
                _csr_views(graph)
                and g.dtype == torch.float32
                and vec.dtype == torch.float32
            ):
                node = edge_born_response_csr(
                    g,
                    vec,
                    graph.destination_row_ptr,
                    graph.source_order,
                    graph.source_row_ptr,
                    part.n_node,
                )
            else:
                # The mask is defensive: only owned-destination edges are in
                # the graph, and the tail's gradients are zero.
                node = edge_born_response(
                    g, vec, graph.edge_index, graph.edge_mask, part.n_node
                )
            if item.dipole is not None:
                moment = item.dipole
                if item.envelope is not None:
                    moment = moment * item.envelope.to(moment.dtype)[:, None]
                node = node + dipole_born_response(
                    moment, leaf, graph.edge_index, graph.edge_mask, part.n_node
                ).to(node.dtype)
            contributions.append((part, node))
            unweighted.append(reusable)

    for part, node in contributions:
        born.index_add_(
            0,
            part.views(home, dtype)["ids"],
            node.reshape(part.n_node, 3, 3).detach().to(home, dtype),
        )
    # The delta term from the globally projected charges, so the acoustic sum
    # rule comes out as the system's actual total charge.
    eye = torch.eye(3, dtype=dtype, device=home)
    born = born + charge.reshape(-1, 1, 1).to(home, dtype) * eye
    return born * screening_factor(eps_inf), unweighted


def _induced_born(
    run: _Run, launched: list[_Launched], cotangents: list
) -> torch.Tensor:
    r"""What the induced dipoles add to the Born tensors, ``(N, 3, 3)``:
    :math:`\sum_j \partial p_{j\alpha} / \partial r_{i\beta}`, unscreened.

    For each direction :math:`\alpha`, :math:`\sum_j p_{j\alpha} = \sum_j
    E_j \cdot \alpha_j e_\alpha` moves with the atoms through the field's
    geometry and sources and through the polarizabilities.
    :func:`_long_range_global` gives its derivatives with respect to the
    coordinates and to every atom's charge, moments and polarizability; the
    partitions back-propagate the latter, as for the charge-response force,
    keeping their graphs for the passes after.
    """
    rows = []
    for cot in cotangents:
        response, _ = _charge_response_force(
            run,
            launched,
            cot["charge"],
            None,
            cot.get("w"),
            (cot.get("mu"), cot.get("Q"), cot["alpha"]),
            final=False,
        )
        rows.append(cot["coord"] - response)
    return torch.stack(rows, dim=1)


def _sent_ahead(
    run: _Run, launched: list[_Launched], dE_dq, dE_dw, dE_dmoments: tuple
) -> list[tuple]:
    """Every partition's rows of the global derivatives on its own device:
    ``(dE/dq, dE/dw or None, (dE/dmu, dE/dQ, dE/dalpha))`` of the atoms it
    owns.

    All of them are queued here, before any partition's backward. A
    cross-device copy runs on the SOURCE device's stream, and the source is
    ``home``, which also runs the first partition: taken inside the launch
    loop, the rows for every later partition queue behind that partition's
    backward, and their devices sit idle until it has finished -- the
    backward of two devices then takes as long as that of one. It is the rule
    :func:`_prepared` follows for the coordinates.
    """
    home, dtype = run.home, run.dtype
    sent = []
    for item in launched:
        raw = item.raw
        owned = item.part.views(home, dtype)["owned"]
        weights = dE_dq[owned].to(device=raw.device, dtype=raw.dtype)
        through = None
        if item.envelope is not None:
            through = dE_dw[owned].to(device=raw.device, dtype=raw.dtype)
        slopes = tuple(
            None
            if moment is None
            else slope[owned].to(device=moment.device, dtype=moment.dtype)
            for moment, slope in zip(_moments_of(item), dE_dmoments, strict=True)
        )
        sent.append((weights, through, slopes))
    return sent


def _moments_of(item: _Launched) -> tuple:
    """A partition's per-atom quantities besides the charges, in the order of
    ``dE_dmoments``: dipoles, quadrupoles, polarizabilities."""
    return item.dipole, item.quadrupole, item.polarizability


def _charge_response_force(
    run: _Run,
    launched: list[_Launched],
    dE_dq,
    born_grads: list | None = None,
    dE_dw=None,
    dE_dmoments: tuple = (None, None, None),
    *,
    final: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""The force (and virial) from charges shifting as atoms move.

    Because the charges are predicted rather than fixed, the long-range force
    has a second term beyond the electrostatic one:

    .. math::
        F_i \supset -\sum_j \frac{\partial E}{\partial q_j}
                              \frac{\partial q_j}{\partial r_i}

    It is not a correction: measured here it is ~3e-2 eV/A against a direct
    long-range force of ~2.5e-3.

    **This is the term that keeps the scheme parallel.** ``dq_j/dr_i`` is
    nonzero only for atoms within ``rcut`` of j, so although the energy is
    long-ranged its charge derivative is short-ranged. Each partition
    backpropagates its owned atoms' cotangents through its own charge head,
    on its own device, through the graph the launch phase kept: no autograd
    graph spans devices and nothing is communicated beyond the halo.
    ``dE_dq`` already passed through the global projection (and its exclusion
    mask) in :func:`_long_range_global`; it is not projected again. With a
    short-contact envelope the charges also move through it: ``dE_dw`` is the
    energy's derivative with respect to each atom's envelope, and the
    partition backpropagates ``sum_j (dE/dq_j raw_j + dE/dw_j w_j)``.

    ``born_grads``, when the Born tensors were just computed, holds each
    partition's unweighted cotangent ``d raw / d edge_vec``, kept for a
    one-hop descriptor only: there ``d (sum_j w_j raw_j) / d edge_vec_e`` is
    that gradient times ``w_{dst(e)}``, and the backward through the descriptor is not
    repeated.

    ``dE_dmoments`` are the energy's derivatives with respect to every atom's
    dipole and quadrupole, for a model with a multipole head: the moments
    move with the atoms as the charges do, and ``sum_j (dE/dmu_j . mu_j +
    dE/dQ_j : Q_j)`` is back-propagated with them; with induced dipoles
    the polarizabilities' ``dE/dalpha_j : alpha_j`` too.

    ``final=False`` is a pass for another quantity's cotangents (the induced
    dipoles' Born tensor): the graphs are kept for the passes after it, the
    short-range energy of a merged backward is left out, and no virial is
    taken.
    """
    home, dtype = run.home, run.dtype
    force = torch.zeros((run.n_atoms, 3), dtype=dtype, device=home)
    with_virial = run.compute_virial and final
    virial = torch.zeros((3, 3), dtype=dtype, device=home) if with_virial else None
    # What each backward needs from `home` first, then every backward, then
    # the transfers back, as in the forward pass.
    sent = _sent_ahead(run, launched, dE_dq, dE_dw, dE_dmoments)
    gradients = []
    for k, (item, (weights, through, slopes)) in enumerate(
        zip(launched, sent, strict=True)
    ):
        part, raw, node_coord = item.part, item.raw, item.node_coord
        eps, graph, cap = item.eps, item.graph, item.cap
        with _current_device(raw.device):
            response = (raw * weights).sum()
            if item.envelope is not None:
                response = response + (item.envelope * through).sum()
            for moment, slope in zip(_moments_of(item), slopes, strict=True):
                if moment is not None:
                    response = response + (moment * slope).sum()
            targets = [node_coord] if eps is None or not final else [node_coord, eps]
            if item.deferred is not None:
                # The owned atoms' energy with it, as the lower reduced it
                # (ghost rows left out, in its energy precision): the
                # short-range force rides the same backward, which stops at
                # the lower's `edge_vec` leaf. The edge scatter then gives
                # the force on every node and the virial.
                deferred = item.deferred
                total = response
                if final:
                    total = total + deferred["energy"].sum()
                (g_e,) = torch.autograd.grad(
                    total, deferred["graph"].edge_vec, retain_graph=not final
                )
                node_force, node_virial = scatter_edge_gradient(
                    g_e, deferred["graph"], deferred["n_cap"]
                )
                node_virial = node_virial.reshape(3, 3)
                if any(moment is not None for moment in _moments_of(item)):
                    # Moments that are tensors turn with the atoms: the edge
                    # sum keeps the antisymmetric part that the strain of the
                    # direct term drops, and the two cancel in the virial,
                    # which is the symmetric part (as in the serial model).
                    node_virial = 0.5 * (node_virial + node_virial.T)
                grads = (-node_force, -node_virial)
            elif cap is None:
                grads = torch.autograd.grad(response, targets, retain_graph=not final)
            else:
                # Two stages: the captured features hang off the detached leaf
                # `forward_common_lower_graph` created, which has no path back
                # to `node_coord` or the strain. First the VJP onto that leaf,
                # then through the partition's own `edge_vec`, which is a
                # function of both; the leaves are numerically identical, so
                # this is the exact chain rule.
                # The reuse is of the charges' cotangent alone.
                reuse = born_grads is not None and not any(
                    moment is not None for moment in _moments_of(item)
                )
                g1 = born_grads[k] if reuse else None
                if g1 is not None:
                    w_node = _on_nodes(weights.to(g1.dtype), part)
                    g_e = g1 * w_node[graph.edge_index[1]][:, None]
                else:
                    (g_e,) = torch.autograd.grad(response, cap, retain_graph=True)
                grads = torch.autograd.grad(
                    (graph.edge_vec * g_e.detach()).sum(),
                    targets,
                    retain_graph=not final,
                )
            gradients.append((part, grads[0], grads[1] if len(grads) > 1 else None))

    for part, gradient, grad_eps in gradients:
        force.index_add_(
            0,
            part.views(home, dtype)["ids"],
            -gradient.reshape(part.n_node, 3).detach().to(home, dtype),
        )
        if with_virial:
            virial -= grad_eps.reshape(3, 3).detach().to(home, dtype)
    return force, virial


def _long_range_global(
    model,
    coord,
    cell,
    raw_charge,
    device,
    dtype,
    compute_virial: bool = False,
    *,
    atype,
    charge_spin=None,
    term=None,
    charge_filter=None,
    envelope=None,
    dipole=None,
    quadrupole=None,
    polarizability=None,
    induced_born: bool = False,
) -> dict:
    """The global half: project the charges, then evaluate the reciprocal sum.

    ``term`` is the long-range term to evaluate, by default the model's own.
    ``envelope`` is every atom's short-contact factor (None for a model
    without one): the projection's weight, ``q_i = w_i (raw_i + shift)``.

    Returns the direct force ``-dE/dr`` at fixed charge, and ``dE/dq`` with
    respect to the raw charges -- with an envelope also ``dE/dw`` -- and the
    projection's ``charge_shift``. The remaining *charge-response* force,
    ``-sum_j (dE/dq_j) dq_j/dr_i``, is short-ranged and is added per partition
    by :func:`_charge_response_force`; taking ``dE/dq`` out as a plain value
    here is what keeps the autograd graph on one device.

    ``dipole`` and ``quadrupole`` are every atom's moments from a multipole
    head (None without one). They enter the sum weighted as the charges are,
    and ``dE_dmu`` and ``dE_dQ``, with respect to the unweighted ones, come
    back beside ``dE_dq``.

    ``polarizability`` is every atom's from an induced-dipole head (None
    without one), weighted as the charges are. The field is ``-dE/dmu`` on
    the mesh, the induced dipoles ``p = alpha E`` and their energy
    ``-1/2 E . alpha E`` joins the long-range one. Its derivatives need no
    second derivative of the sum: at fixed ``p`` it changes as the cross
    energy ``E(S + p) - E(S) - E(p)`` of the sources ``S`` and the induced
    dipoles does, and through the polarizabilities as ``-1/2 E alpha E`` at
    fixed ``E``. ``dE_dalpha`` comes back beside ``dE_dq``; with
    ``induced_born`` also, per direction, the cotangents of the summed
    induced dipole that :func:`_induced_born` needs.
    """
    n_atoms = coord.shape[0]
    coord_t = coord.detach().reshape(1, n_atoms, 3).clone().requires_grad_(True)
    cell_t = torch.as_tensor(
        cell if isinstance(cell, torch.Tensor) else np.asarray(cell),
        dtype=dtype,
        device=device,
    ).reshape(1, 3, 3)
    charge_t = raw_charge.detach().reshape(1, n_atoms).clone().requires_grad_(True)

    eps = None
    if compute_virial:
        # Coordinates and cell strained together, as the serial model does.
        eps, strain = _symmetric_strain(dtype, device)
        transform = strain.transpose(-1, -2).unsqueeze(0)
        coord_in = torch.bmm(coord_t, transform)
        cell_in = torch.bmm(cell_t, transform)
    else:
        coord_in, cell_in = coord_t, cell_t

    # Resolved once per model and device; the launch phase already validated it.
    condition = _condition_on(model, charge_spin, device, dtype)
    total_charge = 0.0 if condition is None else condition[:, 0]
    types = torch.as_tensor(atype, dtype=torch.int64, device=device).reshape(1, -1)
    mask = charge_mask(model, types)
    weight, envelope_t = mask, None
    if envelope is not None:
        envelope_t = envelope.detach().reshape(1, n_atoms).clone().requires_grad_(True)
        weight = envelope_t * mask.to(dtype)
    charge = projected = project_to_total_charge(charge_t, total_charge, mask=weight)
    if charge_filter is not None:
        # Inside this graph, so dE/dq below already carries the filter to the
        # charge-response force.
        charge = filter_charges(
            charge,
            total_charge,
            charge_filter,
            mask=mask,
            fallback_weight=weight if envelope_t is not None else None,
        )
    if term is None:
        term = model.long_range_energy
    dipole_t = quadrupole_t = None
    moments = {}
    if dipole is not None:
        factor = weight.to(dtype).reshape(1, n_atoms)
        dipole_t = dipole.detach().reshape(1, n_atoms, 3).clone().requires_grad_(True)
        moments["dipole"] = dipole_t * factor[..., None]
        if quadrupole is not None:
            quadrupole_t = quadrupole.detach().reshape(1, n_atoms, 3, 3).clone()
            quadrupole_t.requires_grad_(True)
            moments["quadrupole"] = quadrupole_t * factor[..., None, None]
    alpha_t = induced = None
    if polarizability is not None:
        alpha_t = polarizability.detach().reshape(1, n_atoms, *polarizability.shape[1:])
        alpha_t = alpha_t.clone().requires_grad_(True)
        factor = weight.to(dtype).reshape(1, n_atoms, *([1] * (alpha_t.dim() - 2)))
        alpha = alpha_t * factor
        if "dipole" not in moments:
            # A model without a multipole head: the field is still -dE/dmu.
            moments["dipole"] = coord_t.new_zeros(1, n_atoms, 3, requires_grad=True)
    atom_energy = term(coord_in, charge, cell_in, **moments)
    total = atom_energy.sum()
    leaves = {
        "coord": coord_t,
        "charge": charge_t,
        "eps": eps,
        "w": envelope_t,
        "mu": dipole_t,
        "Q": quadrupole_t,
        "alpha": alpha_t,
    }
    leaves = {key: leaf for key, leaf in leaves.items() if leaf is not None}
    differentiated = total
    induced_cotangents = None
    if alpha_t is not None:
        (slope,) = torch.autograd.grad(total, moments["dipole"], retain_graph=True)
        field = -slope.detach()
        induced = _response(alpha.detach(), field)
        response = -0.5 * (field * induced).sum(-1)
        atom_energy = atom_energy + response.unsqueeze(-1).to(atom_energy.dtype)
        total = atom_energy.sum()
        # The gradient of E(S) + U: E(S + p) - E(p) at fixed p, and U's
        # dependence through alpha at fixed E.
        differentiated = (
            _cross_energy(term, coord_in, charge, cell_in, moments, induced)
            - 0.5 * (field * _response(alpha, field)).sum()
        )
        if induced_born:
            induced_cotangents = _induced_born_cotangents(
                term, coord_in, charge, cell_in, moments, alpha, field,
                atom_energy=total - response.sum(),
                leaves={k: v for k, v in leaves.items() if k != "eps"},
            )  # fmt: skip
    grads = dict(
        zip(
            leaves,
            torch.autograd.grad(differentiated, list(leaves.values())),
            strict=True,
        )
    )

    out = {
        "charge": charge.reshape(-1).detach(),
        "energy_long_range": total.detach(),
        "atom_energy_long_range": atom_energy.reshape(-1).detach(),
        "force_long_range": -grads["coord"].reshape(n_atoms, 3).detach(),
        "dE_dq": grads["charge"].reshape(-1).detach(),
        # What the projection added to every atom that carries weight: the
        # Born tensor differentiates the charges with this shift held fixed.
        "charge_shift": projection_shift(projected, charge_t, weight)
        .reshape(())
        .detach(),
    }
    if charge_filter is not None:
        # Each atom's factor on its charge derivative in the Born tensor.
        out["filter_slope"] = filter_slope(
            projected.detach(), total_charge, charge_filter, mask
        ).reshape(-1)
    if eps is not None:
        out["virial_long_range"] = -grads["eps"].reshape(3, 3).detach()
    if envelope_t is not None:
        out["dE_dw"] = grads["w"].reshape(-1).detach()
    for key, name in (("mu", "dipole"), ("Q", "quadrupole")):
        if key in grads:
            out[f"dE_d{key}"] = grads[key][0].detach()
            out[name] = moments[name][0].detach()
    if alpha_t is not None:
        out["dE_dalpha"] = grads["alpha"][0].detach()
        out["induced_dipole"] = induced[0].detach()
        out["polarizability"] = alpha[0].detach()
        out["field"] = field[0]
        if induced_cotangents is not None:
            out["induced_born"] = induced_cotangents
    return out


def _response(alpha: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """``alpha E`` for polarizabilities ``(..., )`` or ``(..., 3, 3)``."""
    if alpha.dim() == field.dim() + 1:
        return torch.einsum("...ab,...b->...a", alpha, field)
    return alpha[..., None] * field


def _cross_energy(term, coord, charge, cell, moments: dict, dipoles) -> torch.Tensor:
    """``E(S + d) - E(d)`` summed: the energy of the sources ``S`` (``charge``
    and ``moments``) plus their interaction with the fixed extra ``dipoles``,
    from two sums on the term's own mesh."""
    both = {**moments, "dipole": moments["dipole"] + dipoles}
    alone = term(coord, torch.zeros_like(charge), cell, dipole=dipoles)
    return term(coord, charge, cell, **both).sum() - alone.sum()


def _induced_born_cotangents(
    term, coord, charge, cell, moments, alpha, field, *, atom_energy, leaves
) -> list[dict]:
    r"""Per direction :math:`\alpha`, the derivatives of :math:`\sum_j
    p_{j\alpha} = \sum_j E_j \cdot \alpha_j e_\alpha` with respect to
    ``leaves`` (coordinates, raw charges, envelope, moments,
    polarizabilities). At fixed :math:`d_j = \alpha_j e_\alpha` the sum is
    minus the cross energy of the sources and the dipoles :math:`d`."""
    keys = list(leaves)
    own = torch.autograd.grad(
        atom_energy, list(leaves.values()), retain_graph=True, allow_unused=True
    )
    rows = []
    for axis in range(3):
        direction = torch.zeros(3, dtype=field.dtype, device=field.device)
        direction[axis] = 1.0
        d = _response(alpha.detach(), direction.expand_as(field))
        summed = (field * _response(alpha, direction.expand_as(field))).sum() - (
            _cross_energy(term, coord, charge, cell, moments, d)
        )
        grads = torch.autograd.grad(summed, list(leaves.values()), retain_graph=True)
        row = {
            key: (g if o is None else g + o).detach()[0]
            for key, g, o in zip(keys, grads, own, strict=True)
        }
        rows.append(row)
    return rows
