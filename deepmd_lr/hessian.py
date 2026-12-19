# SPDX-License-Identifier: MIT
r"""Hessians of a ``dp_lr`` model, and the long-range part by the chain rule.

The long-range energy is quadratic in the sources, ``E = ½ qᵀ J(x) q``, with
``q`` the charges, or with a multipole head every atom's charge, dipole and
quadrupole packed in one vector (:func:`pack_sources`), and ``J`` the smooth
Ewald kernel (and the slab correction) evaluated by nvalchemiops, whose
derivatives stop at second order. The sources are DeePMD-kit's network
output, ``q(x; θ)``, plain PyTorch to any order. A Hessian needs two position
derivatives of ``E`` and a Hessian *loss* one more, in the weights, which
reaches ``J`` only through the sources:

.. math::
    H v = E_{xx} v + E_{xq} p + D^\mathsf{T}(E_{qx} v + E_{qq} p)
        + \sum_j \varphi_j \nabla^2 q_j\, v,
    \qquad p = D v,\ D = \partial q / \partial x,\ \varphi = J q.

Every derivative of ``E`` there is a linear or bilinear map in source space,
and so is every derivative of those maps with respect to the sources:

========================  =========================================  ======
operator                  value                                      order
========================  =========================================  ======
:class:`_Potential`       ``J c``                                    0
:class:`_BilinearForce`   ``d/dx (cᵀ J d)``                          1
:class:`_Mixed`           ``J_x[a] c``                               1
:class:`_Curvature`       ``cᵀ J_xx[a, ·] d``                        2
:class:`_Third`           ``J_xx[a, b] c``                           2
========================  =========================================  ======

Each is a custom autograd function whose backward is built from the others,
so autograd composes them, through the sources, to any order. In positions
they go to second order, which is all a Hessian takes; beyond it they return
nothing, and a Hessian loss differentiates the weights only. nvalchemiops is
asked for at most a second derivative throughout, except for
:class:`_Third`'s ``J_xx[a, b] c``: it reaches the loss gradient (never the
Hessian itself) and is a central difference, fourth order, of
:class:`_Mixed`'s exact second derivatives along ``b``.

Induced dipoles add ``U = -½ Σ F_i·α_i F_i``, with ``F`` the explicit field
of :func:`deepmd_lr.lr.induced.long_range_field`, the model's own: plain
PyTorch, differentiable to any order, so autograd takes it as it is.

A Hessian loss takes its rows one pass at a time (:class:`RowPasses`,
:func:`supervise_by_pass`): each pass's share of the loss goes into the
weights as soon as the pass is built, and the pass is dropped before the next
one, so only one pass's second-order graph is alive at a time.
"""

import contextlib
import functools
import hashlib
import os
from collections.abc import (
    Iterator,
)
from typing import (
    Any,
    NamedTuple,
)

import torch

__all__ = [
    "LongRangeHessian",
    "RowPasses",
    "full_hessian",
    "hessian_rows",
    "long_range_energy",
    "pack_sources",
    "sample_rows",
    "supervise_by_pass",
    "total_energy",
    "weights_only",
]

#: The step of the central difference for the one third-order coefficient,
#: in angstrom. Its truncation error goes as the step to the fourth power
#: over the kernel width (about 1 A), and float64 rounding as 1e-16 over the
#: step: both stay below 1e-11 relative.
THIRD_ORDER_STEP = 1e-3


class LongRangeHessian(NamedTuple):
    """The long-range sum, and what stays fixed while it is differentiated:
    the cell, the mask of atoms that carry charge."""

    term: Any
    box: torch.Tensor | None
    mask: torch.Tensor | None
    step: float = THIRD_ORDER_STEP

    def energy(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """The summed energy of sources ``c`` at positions ``x``: charges
        ``(nf, nloc)``, or packed moments (:func:`pack_sources`)."""
        if c.dim() == 2:
            return self.term(x, c, self.box, mask=self.mask).sum()
        moments = {"dipole": c[..., 1:4]}
        if c.shape[-1] > 4:
            moments["quadrupole"] = c[..., 4:].unflatten(-1, (3, 3))
        return self.term(x, c[..., 0], self.box, mask=self.mask, **moments).sum()


def pack_sources(
    charge: torch.Tensor,
    dipole: torch.Tensor | None = None,
    quadrupole: torch.Tensor | None = None,
) -> torch.Tensor:
    """Every atom's sources as one vector: the charges ``(nf, nloc)`` alone,
    or ``(nf, nloc, 4)`` with dipoles and ``(nf, nloc, 13)`` with
    quadrupoles too (charge, dipole, the quadrupole's nine elements)."""
    if dipole is None:
        return charge
    parts = [charge[..., None], dipole]
    if quadrupole is not None:
        parts.append(quadrupole.flatten(-2))
    dtype = functools.reduce(torch.promote_types, [t.dtype for t in parts])
    return torch.cat([t.to(dtype) for t in parts], dim=-1)


def long_range_energy(
    lr: LongRangeHessian,
    coord: torch.Tensor,
    charge: torch.Tensor,
    dipole: torch.Tensor | None = None,
    quadrupole: torch.Tensor | None = None,
) -> torch.Tensor:
    """The summed long-range energy, differentiable twice in positions and to
    any order in the sources (the module docstring says how)."""
    return _Energy.apply(coord, pack_sources(charge, dipole, quadrupole), lr)


# --------------------------------------------------------------------------
# What nvalchemiops is asked for: first and second derivatives of E(x; c).
# --------------------------------------------------------------------------


def _leaf(t: torch.Tensor) -> torch.Tensor:
    return t.detach().requires_grad_(True)


def _position_gradient(lr: LongRangeHessian, x, c) -> torch.Tensor:
    """``dE/dx`` at charges ``c``."""
    with torch.enable_grad():
        xl = _leaf(x)
        (g,) = torch.autograd.grad(lr.energy(xl, c.detach()), xl)
    return g


def _potential(lr: LongRangeHessian, x, c) -> torch.Tensor:
    """``J c = dE/dc`` at charges ``c``."""
    with torch.enable_grad():
        cl = _leaf(c)
        (g,) = torch.autograd.grad(lr.energy(x.detach(), cl), cl)
    return g


def _bilinear_force(lr: LongRangeHessian, x, c, d, same: bool) -> torch.Tensor:
    """``d/dx (cᵀ J d)``, by ``cᵀ J d = ½ [E(c + d) − E(c − d)]``."""
    if same:
        return 2.0 * _position_gradient(lr, x, c)
    return 0.5 * (_position_gradient(lr, x, c + d) - _position_gradient(lr, x, c - d))


def _mixed(lr: LongRangeHessian, x, c, a) -> torch.Tensor:
    """``J_x[a] c``: the charge gradient of ``a · dE/dx`` at charges ``c``."""
    with torch.enable_grad():
        xl, cl = _leaf(x), _leaf(c)
        (gx,) = torch.autograd.grad(lr.energy(xl, cl), xl, create_graph=True)
        (g,) = torch.autograd.grad((gx * a.detach()).sum(), cl)
    return g


def _curvature(lr: LongRangeHessian, x, c, d, a, same: bool) -> torch.Tensor:
    """``cᵀ J_xx[a, ·] d``: the position gradient of ``a · d/dx (cᵀ J d)``."""

    def at(charge):
        with torch.enable_grad():
            xl = _leaf(x)
            energy = lr.energy(xl, charge.detach())
            (gx,) = torch.autograd.grad(energy, xl, create_graph=True)
            (h,) = torch.autograd.grad((gx * a.detach()).sum(), xl)
        return h

    if same:
        return 2.0 * at(c)
    return 0.5 * (at(c + d) - at(c - d))


def _third(lr: LongRangeHessian, x, c, a, b) -> torch.Tensor:
    """``J_xx[a, b] c``, the one third-order coefficient: a fourth-order
    central difference of :func:`_mixed` along ``b``, which it is linear in."""
    scale = b.detach().abs().max()
    if not bool(scale > 0):
        return torch.zeros_like(c)
    unit, h = b.detach() / scale, lr.step

    def at(step):
        return _mixed(lr, x.detach() + step * unit, c, a)

    slope = (8.0 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12.0 * h)
    return scale * slope


# --------------------------------------------------------------------------
# The operators: each one's backward is built from the others.
# --------------------------------------------------------------------------

#: Set by :func:`weights_only`.
_WEIGHTS_ONLY = False


@contextlib.contextmanager
def weights_only() -> Iterator[None]:
    """A backward into the weights alone: for the block, the operators leave
    out their gradient in the positions.

    Autograd gives a custom function the same ``needs_input_grad`` whatever
    the backward asks for, so a backward restricted to the weights would still
    have every operator compute that gradient, another nvalchemiops call or
    two, and the engine drop it. Valid where the positions are the leaf
    itself, as in :class:`RowPasses`: their gradient reaches nothing else.
    """
    global _WEIGHTS_ONLY
    saved, _WEIGHTS_ONLY = _WEIGHTS_ONLY, True
    try:
        yield
    finally:
        _WEIGHTS_ONLY = saved


def _wants_positions(ctx: Any) -> bool:
    """Whether an operator's backward computes its gradient in ``x``."""
    return ctx.needs_input_grad[0] and not _WEIGHTS_ONLY


class _Energy(torch.autograd.Function):
    """``E(x, q)``; its gradients are ``½ d/dx (qᵀ J q)`` and ``J q``."""

    @staticmethod
    def forward(ctx, x, q, lr):
        ctx.save_for_backward(x, q)
        ctx.lr = lr
        return lr.energy(x.detach(), q.detach())

    @staticmethod
    def backward(ctx, g):
        x, q = ctx.saved_tensors
        lr = ctx.lr
        gx = gq = None
        if _wants_positions(ctx):
            gx = g * 0.5 * _BilinearForce.apply(x, q, q, lr, True)
        if ctx.needs_input_grad[1]:
            gq = g * _Potential.apply(x, q, lr)
        return gx, gq, None


class _Potential(torch.autograd.Function):
    """``J c``. Symmetric in charge space; ``d/dx (gᵀ J c)`` in positions."""

    @staticmethod
    def forward(ctx, x, c, lr):
        ctx.save_for_backward(x, c)
        ctx.lr = lr
        return _potential(lr, x, c)

    @staticmethod
    def backward(ctx, g):
        x, c = ctx.saved_tensors
        lr = ctx.lr
        gx = gc = None
        if _wants_positions(ctx):
            gx = _BilinearForce.apply(x, g, c, lr, False)
        if ctx.needs_input_grad[1]:
            gc = _Potential.apply(x, g, lr)
        return gx, gc, None


class _BilinearForce(torch.autograd.Function):
    """``d/dx (cᵀ J d)``, an ``(nf, nloc, 3)`` vector. ``same`` marks ``c`` and
    ``d`` as one tensor, which halves the work."""

    @staticmethod
    def forward(ctx, x, c, d, lr, same):
        ctx.save_for_backward(x, c, d)
        ctx.lr, ctx.same = lr, same
        return _bilinear_force(lr, x, c, d, same)

    @staticmethod
    def backward(ctx, a):
        x, c, d = ctx.saved_tensors
        lr, same = ctx.lr, ctx.same
        gx = gc = gd = None
        if _wants_positions(ctx):
            gx = _Curvature.apply(x, c, d, a, lr, same)
        if same:
            # One tensor in both places: autograd adds the two, computed once.
            if ctx.needs_input_grad[1]:
                gc = 2.0 * _Mixed.apply(x, c, a, lr)
            return gx, gc, None, None, None
        if ctx.needs_input_grad[1]:
            gc = _Mixed.apply(x, d, a, lr)
        if ctx.needs_input_grad[2]:
            gd = _Mixed.apply(x, c, a, lr)
        return gx, gc, gd, None, None


class _Mixed(torch.autograd.Function):
    """``J_x[a] c``, a charge vector; ``a`` is a fixed direction."""

    @staticmethod
    def forward(ctx, x, c, a, lr):
        ctx.save_for_backward(x, c, a)
        ctx.lr = lr
        return _mixed(lr, x, c, a)

    @staticmethod
    def backward(ctx, g):
        x, c, a = ctx.saved_tensors
        lr = ctx.lr
        gx = gc = None
        if _wants_positions(ctx):
            gx = _Curvature.apply(x, g, c, a, lr, False)
        if ctx.needs_input_grad[1]:
            gc = _Mixed.apply(x, g, a, lr)
        return gx, gc, None, None


class _Curvature(torch.autograd.Function):
    """``cᵀ J_xx[a, ·] d``, an ``(nf, nloc, 3)`` vector: second order in
    positions, the last a Hessian needs."""

    @staticmethod
    def forward(ctx, x, c, d, a, lr, same):
        ctx.save_for_backward(x, c, d, a)
        ctx.lr, ctx.same = lr, same
        return _curvature(lr, x, c, d, a, same)

    @staticmethod
    def backward(ctx, b):
        x, c, d, a = ctx.saved_tensors
        lr = ctx.lr
        gc = gd = None
        # No position gradient: a third derivative in positions is not needed
        # for a Hessian, nor for a Hessian loss, which differentiates weights.
        if ctx.same:
            if ctx.needs_input_grad[1]:
                gc = 2.0 * _Third.apply(x, c, a, b, lr)
            return None, gc, None, None, None, None
        if ctx.needs_input_grad[1]:
            gc = _Third.apply(x, d, a, b, lr)
        if ctx.needs_input_grad[2]:
            gd = _Third.apply(x, c, a, b, lr)
        return None, gc, gd, None, None, None


class _Third(torch.autograd.Function):
    """``J_xx[a, b] c``, a charge vector, symmetric in charge space."""

    @staticmethod
    def forward(ctx, x, c, a, b, lr):
        ctx.save_for_backward(x, c, a, b)
        ctx.lr = lr
        return _third(lr, x, c, a, b)

    @staticmethod
    def backward(ctx, g):
        x, c, a, b = ctx.saved_tensors
        gc = _Third.apply(x, g, a, b, ctx.lr) if ctx.needs_input_grad[1] else None
        return None, gc, None, None, None


# --------------------------------------------------------------------------
# The model's energy as a plain function of the positions, and its rows.
# --------------------------------------------------------------------------

#: Inference switches whose kernels have no second derivative: DeePMD-kit's
#: fused fitting and compressed DPA4C (``DP_CUDA_INFER``), DPA4's Triton and
#: CuTe kernels, bf16 autocast, and this package's Triton kernels (the
#: charge shield's envelope, the compressed moments). All are read at every
#: call.
KERNEL_SWITCHES = (
    "DP_CUDA_INFER",
    "DP_TRITON_INFER",
    "DP_CUTE_INFER",
    "DP_AMP_INFER",
    "DP_LR_TRITON",
)


@contextlib.contextmanager
def kernels_off() -> Iterator[None]:
    """Every inference switch at 0 for the block, restored afterwards: their
    kernels would leave terms out of a Hessian without an error, and the
    plain PyTorch path they replace is exact. A process that compressed a
    model sets ``DP_CUDA_INFER=1`` for good; a Hessian taken there needs this.
    """
    saved = {key: os.environ.get(key) for key in KERNEL_SWITCHES}
    try:
        for key in KERNEL_SWITCHES:
            os.environ[key] = "0"
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def total_energy(
    model: Any,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    charge_spin: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
) -> torch.Tensor:
    """The model's energy, summed over frames, as a function of ``coord``
    that autograd can differentiate twice and more.

    The neighbour graph is rebuilt from ``coord``, as DeePMD-kit's own
    Hessian does, so the edges follow the positions instead of being a
    detached leaf. It is dense, without the CSR views the compressed DPA4C
    kernel needs, so a compressed model runs the network its tables
    approximate, at the charge state they hold: its weights stay beside the
    tables. On it: the short-range model, with DeePMD-kit's
    bridging where the model has it, and the long-range term on the charges
    and moments the shared backbone gives, by the chain rule of
    :func:`long_range_energy`, with the induced dipoles' energy in plain
    PyTorch.
    """
    from deepmd.pt_expt.utils.graph_builder import (
        build_neighbor_graph_for_method,
    )

    from deepmd_lr.fitting.charge import (
        charge_mask,
    )
    from deepmd_lr.lr.induced import (
        induced_dipoles,
        long_range_field,
    )
    from deepmd_lr.lr.multipole import (
        isolated_multipole_term_for,
    )

    atomic = model.atomic_model
    graph = build_neighbor_graph_for_method(
        "dense",
        coord,
        atype,
        box,
        float(model.get_rcut()),
        getattr(atomic, "pair_excl", None),
    )
    atype_flat = atype.reshape(-1)
    with model._capturing_backbone(atype) as captured:
        ret = atomic.forward_common_atomic_graph(
            graph,
            atype_flat,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
        )
    energy = ret["energy"].sum()
    edges = (graph.edge_index, graph.edge_vec, graph.edge_mask)
    if not model.has_long_range:
        return energy
    mask = charge_mask(model, atype)
    charges = model._charges_from_features(
        captured["features"],
        captured["rot_mat"],
        atype,
        charge_spin,
        mask,
        edges,
        return_raw=True,
        equivariant=captured.get("equivariant"),
    )
    charge = model._charge_filter_for(charge_spin, mask)(charges)
    term = (
        model.long_range_energy
        if box is not None
        else isolated_multipole_term_for(model.long_range_energy)
    )
    lr = LongRangeHessian(term, box, mask)
    energy = energy + long_range_energy(lr, coord, charge, **charges.moments)
    if model.has_induced:
        field = long_range_field(term, coord, charge, box, mask, **charges.moments)
        _, response = induced_dipoles(field, charges.polarizability)
        energy = energy + response.sum()
    return energy


#: The training step being taken, for seeded rows (:func:`sample_rows`). The
#: trainer hook of :mod:`deepmd_lr.loss` keeps it; :func:`set_step` sets it
#: outside ``dp train``.
_STEP = 0


def set_step(step: int) -> None:
    """Name the training step whose seeded rows the next calls draw."""
    global _STEP
    _STEP = int(step)


def current_step() -> int:
    """The training step set last (:func:`set_step`)."""
    return _STEP


def _row_seed(seed: int, step: int | None) -> int:
    """A generator seed for ``(seed, step)``; ``step=None`` is the fixed draw
    of an evaluation. A hash, so that no two pairs share their rows the way
    ``seed + step`` would."""
    which = "eval" if step is None else int(step)
    digest = hashlib.sha256(f"deepmd_lr.hessian_rows:{int(seed)}:{which}".encode())
    return int.from_bytes(digest.digest()[:8], "little") >> 1


def sample_rows(
    n_dof: int,
    k: int,
    device: Any,
    *,
    seed: int | None = None,
    step: int | None = None,
) -> torch.Tensor:
    """``k`` distinct row indices out of ``n_dof`` (all of them, in order,
    when ``k >= n_dof``).

    Without ``seed`` they come from PyTorch's global generator, and so depend
    on every other random call of the run. With ``seed`` they come from a
    generator of their own, seeded by ``(seed, step)``: a function of the
    step alone, the same in every run that shares the seed, and for
    ``step=None`` one fixed set (an evaluation's).
    """
    if k >= n_dof:
        return torch.arange(n_dof, device=device)
    if seed is None:
        return torch.randperm(n_dof, device=device)[:k]
    generator = torch.Generator().manual_seed(_row_seed(seed, step))
    return torch.randperm(n_dof, generator=generator)[:k].to(device)


#: Atoms evaluated together when rows are taken as copies of the batch. Below
#: this a pass is bound by launch latency and copies come almost free; above
#: it the copies cost their full time and their memory (GB10, float64 DPA4C:
#: 16 rows of 60 atoms 3.5x faster than one by one, of 480 atoms no faster).
ATOMS_PER_PASS = 1024


def _repeated(t: torch.Tensor | None, k: int) -> torch.Tensor | None:
    """``t`` with its frame axis repeated ``k`` times, copy after copy."""
    if t is None:
        return None
    return t.repeat(k, *([1] * (t.ndim - 1)))


class RowPasses:
    """Rows ``rows`` of every frame's Hessian, in eV/A^2, one pass at a time.

    Row ``r`` is ``d/dx (dE/dx_r)``, and a row index (atom-major,
    ``3 i + axis``) is the same in every frame. The batch is evaluated as
    ``c`` copies, once, and its first derivative kept; pass ``p``
    differentiates copy ``j``'s gradient along its own row ``rows[p c + j]``,
    so one second backward gives ``c`` rows -- one pass through the network
    and one call of each long-range operator, instead of one per row.
    ``rows_per_pass`` is ``c``, by default as many copies as fit in
    :data:`ATOMS_PER_PASS` atoms.

    Nothing is computed before the first pass is taken (:meth:`take`), so a
    batch whose label is missing costs nothing. :meth:`all` gives every row
    at once; a loss takes them pass by pass instead
    (:func:`supervise_by_pass`).
    """

    def __init__(
        self,
        model: Any,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rows: torch.Tensor,
        *,
        charge_spin: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        rows_per_pass: int | None = None,
    ) -> None:
        nf, nloc = atype.shape[0], atype.shape[1]
        copies = rows_per_pass or max(1, ATOMS_PER_PASS // (nf * nloc))
        self.model = model
        self.rows = rows
        self.copies = min(copies, rows.shape[0])
        #: ``(nf, 3 nloc)``: the frames, and the length of a row.
        self.shape = (nf, 3 * nloc)
        coord = coord.detach().reshape(nf, nloc, 3)
        self._inputs = (coord, atype, box, charge_spin, fparam, aparam)
        self._x: torch.Tensor | None = None
        self._gradient: torch.Tensor | None = None

    def __len__(self) -> int:
        """The number of passes."""
        return -(-self.rows.shape[0] // self.copies)

    def index(self, p: int) -> torch.Tensor:
        """The rows pass ``p`` takes."""
        return self.rows[p * self.copies : (p + 1) * self.copies]

    def _first_derivative(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The copies' positions, a leaf, and the energy's gradient in them,
        ``(c, nf, 3 nloc)`` with its graph. Computed once, until released."""
        if self._gradient is None:
            coord, *rest = self._inputs
            x = _repeated(coord, self.copies).requires_grad_(True)
            with torch.enable_grad(), kernels_off():
                energy = total_energy(
                    self.model, x, *(_repeated(t, self.copies) for t in rest)
                )
                (gradient,) = torch.autograd.grad(energy, x, create_graph=True)
            self._x = x
            self._gradient = gradient.reshape(self.copies, *self.shape)
        return self._x, self._gradient

    def take(self, p: int, create_graph: bool = False) -> torch.Tensor:
        """Pass ``p``'s rows, ``(nf, n, 3 nloc)`` for its ``n`` indices
        (:meth:`index`); ``create_graph`` keeps their graph, for a loss on
        them to reach the weights."""
        x, gradient = self._first_derivative()
        chunk = self.index(p)
        n, nf = chunk.shape[0], self.shape[0]
        with torch.enable_grad(), kernels_off():
            # Copy j, frame f: its own row r_j; copies past the chunk idle.
            picked = gradient[:n].gather(2, chunk.reshape(n, 1, 1).expand(n, nf, 1))
            (row,) = torch.autograd.grad(
                picked.sum(), x, create_graph=create_graph, retain_graph=True
            )
        return row.reshape(self.copies, *self.shape)[:n].transpose(0, 1)

    def release(self) -> None:
        """Drop the first derivative and its graph; a later pass rebuilds it."""
        self._x = self._gradient = None

    def all(self, create_graph: bool = False) -> torch.Tensor:
        """Every row, ``(nf, k, 3 nloc)``; with ``create_graph`` the graphs of
        all passes stay alive until a backward through them."""
        try:
            return torch.cat(
                [self.take(p, create_graph) for p in range(len(self))], dim=1
            )
        finally:
            self.release()


def hessian_rows(
    model: Any,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rows: torch.Tensor,
    *,
    charge_spin: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    create_graph: bool = False,
    rows_per_pass: int | None = None,
) -> torch.Tensor:
    """Rows ``rows`` of every frame's Hessian, ``(nf, k, 3 nloc)`` in eV/A^2,
    all at once (:class:`RowPasses` says how). ``create_graph`` keeps the
    graph so that a loss on the rows reaches the weights."""
    return RowPasses(
        model,
        coord,
        atype,
        box,
        rows,
        charge_spin=charge_spin,
        fparam=fparam,
        aparam=aparam,
        rows_per_pass=rows_per_pass,
    ).all(create_graph)


def supervise_by_pass(
    passes: RowPasses,
    label: torch.Tensor,
    weight: float,
    *,
    absolute: bool = False,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean squared and absolute errors of ``passes`` against ``label``,
    every frame's whole Hessian: per element, without a graph.

    A nonzero ``weight`` also sends ``weight`` times the mean (``absolute``:
    of the absolute errors) into the weights' ``.grad``, pass by pass: each
    pass's share as soon as the pass is built, nothing of the pass kept. Only
    one pass's second-order graph is then alive at a time, where a loss on
    :meth:`RowPasses.all` keeps every pass's until its backward; the gradient
    is the same to round-off. ``dtype`` is the loss's, for the errors.
    """
    nf, n_dof = passes.shape
    # The mean's divisor is known before any row is: each share carries its
    # final weight.
    count = nf * passes.rows.shape[0] * n_dof
    scale = weight / count
    label = label.reshape(nf, n_dof, n_dof)
    weights = [w for w in passes.model.parameters() if w.requires_grad]
    squares = absolutes = 0.0
    last = len(passes) - 1
    try:
        with torch.enable_grad():
            # An index, not an iterator over the passes: `enumerate` or `zip`
            # hold an item until they have fetched the next, which would keep
            # the previous pass's graph alive while the next one is built.
            for p in range(len(passes)):
                error = passes.take(p, create_graph=bool(scale))
                error = error - label[:, passes.index(p)]
                if dtype is not None:
                    error = error.to(dtype)
                square, magnitude = (error * error).sum(), error.abs().sum()
                if scale:
                    share = scale * (magnitude if absolute else square)
                    with weights_only():
                        # The first derivative's graph stays for the next
                        # pass; the last pass frees it as it goes. It is the
                        # passes' own: the model's forward graph, which the
                        # trainer's backward takes next, shares no node with
                        # it but the weights.
                        share.backward(inputs=weights, retain_graph=p < last)
                    del share
                squares = squares + square.detach()
                absolutes = absolutes + magnitude.detach()
                del error, square, magnitude
    finally:
        passes.release()
    return squares / count, absolutes / count


def full_hessian(
    model: Any,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    **kwargs: Any,
) -> torch.Tensor:
    """Every frame's whole Hessian, ``(nf, 3 nloc, 3 nloc)`` in eV/A^2."""
    nloc = atype.shape[1]
    rows = torch.arange(3 * nloc, device=coord.device)
    return hessian_rows(model, coord, atype, box, rows, **kwargs)
