# SPDX-License-Identifier: MIT
r"""Induced dipoles: the linear response of every atom to the long-range field.

After Kim, King, Park, Savoj, Hamel, Wang and Cheng, *Polarizable atomic
multipoles for learning long-range electrostatics*, arXiv:2605.05746. With
:math:`\alpha_i` an atom's polarizability and :math:`\mathbf E_i` the field of
the model's own charges, dipoles and quadrupoles at that atom,

.. math::
    \Delta\mu_i = \alpha_i \mathbf E_i, \qquad
    U = -\tfrac12 \sum_i \mathbf E_i\cdot\alpha_i\mathbf E_i, \qquad
    \mathbf E_i = -\frac{\partial E_\text{lr}}{\partial \mu_i}.

Not self-consistent: the induced dipoles feel the fixed moments only and do
not enter the sum. The field is that of the smooth term alone, the
:math:`\mathrm{erf}(\alpha r)/r` kernel the long-range energy has, the
derivative of its self term included; in a periodic cell

.. math::
    \mathbf E_i = \frac{4\pi k_e}{V}\sum_{k\neq 0}
        \frac{e^{-k^2/4\alpha^2}}{k^2}\,\mathbf k\,
        \mathrm{Im}\bigl[S^*(k)\,e^{i k\cdot r_i}\bigr]
        + \frac{4\alpha^3 k_e}{3\sqrt\pi}\,\mu_i

with :math:`S(k)` of :mod:`deepmd_lr.lr.multipole`. A slab adds the field of
the Yeh-Berkowitz correction and a frame with no cell takes the field of the
pair sum.

Units: the field in V/angstrom, the polarizability in e angstrom^2/V (times
:math:`k_e` = 14.3996 eV angstrom/e^2 for angstrom^3), the induced dipole in
e angstrom, the energy in eV.

The periodic field is an explicit sum over k-vectors in plain torch, whatever
method the energy uses: a force needs its first derivative, a force loss its
second and a Born loss its third, which a mesh sum's kernels do not have. It
costs atoms times k-vectors, so it suits cells of training size; a call above
:data:`MAX_FIELD_ELEMENTS` is refused.
"""

import math

import torch
from deepmd.dpmodel.modifier.dipole_charge import (
    ELECTROSTATIC_CONVERSION,
)

from deepmd_lr.lr.multipole import (
    _checked_moments,
    slab_multipole_correction,
)
from deepmd_lr.lr.multipole_pairs import (
    isolated_multipole_energy,
)
from deepmd_lr.lr.term import (
    DEFAULT_ACCURACY,
    _checked_k_cutoff,
)

__all__ = [
    "MAX_FIELD_ELEMENTS",
    "induced_dipoles",
    "long_range_field",
    "reciprocal_field",
]

#: The most atoms times k-vectors one frame's field may take: at 16 bytes for
#: each of a few arrays, about 10 GB.
MAX_FIELD_ELEMENTS = 2**27

#: Atoms times k-vectors held at once; the sum runs over the k-vectors in
#: blocks of this many elements.
_BLOCK_ELEMENTS = 2**22


def _half_space_k(cell: torch.Tensor, k_cutoff: float) -> torch.Tensor:
    """One of every pair ``k, -k`` with ``0 < |k| <= k_cutoff``, ``(K, 3)``,
    for a cell whose rows are its vectors; attached to ``cell``."""
    reciprocal = 2.0 * math.pi * torch.linalg.inv(cell).transpose(0, 1)
    # |n_i| = |k . a_i| / 2 pi <= k_cutoff |a_i| / 2 pi, whatever the shape.
    lengths = cell.detach().norm(dim=1)
    n_max = torch.ceil(k_cutoff * lengths / (2.0 * math.pi)).long().tolist()
    ranges = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    miller = torch.cartesian_prod(*ranges)
    h, k, l = miller.unbind(dim=1)  # noqa: E741
    half = (h > 0) | ((h == 0) & (k > 0)) | ((h == 0) & (k == 0) & (l > 0))
    vectors = miller[half].to(cell.dtype) @ reciprocal
    keep = (vectors.detach() ** 2).sum(dim=1) <= k_cutoff**2
    return vectors[keep]


def reciprocal_field(
    coord: torch.Tensor,
    charge: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    dipole: torch.Tensor | None = None,
    quadrupole: torch.Tensor | None = None,
) -> torch.Tensor:
    """The field of one periodic frame's Gaussian charges, dipoles and
    quadrupoles at its atoms, ``(N, 3)`` in e/angstrom^2 (``k_e = 1``).

    ``coord`` is ``(N, 3)``, ``charge`` ``(N,)``, ``cell`` ``(3, 3)`` with the
    cell vectors as rows, ``dipole`` ``(N, 3)`` and ``quadrupole`` ``(N, 3,
    3)`` (traceless) or None. Every image is counted, an atom's own too, and
    the derivative of the self term. Differentiable to any order in every
    argument.
    """
    volume = torch.linalg.det(cell).abs()
    vectors = _half_space_k(cell, k_cutoff)
    n_atoms, n_k = coord.shape[0], vectors.shape[0]
    if n_atoms * n_k > MAX_FIELD_ELEMENTS:
        raise ValueError(
            f"the induced dipoles' field is an explicit sum over {n_k} "
            f"k-vectors for {n_atoms} atoms, above the limit of "
            f"{MAX_FIELD_ELEMENTS} elements: it suits cells of training size. "
            "Raise deepmd_lr.lr.induced.MAX_FIELD_ELEMENTS if the memory is "
            "there."
        )
    field = torch.zeros_like(coord)
    block = max(1, _BLOCK_ELEMENTS // max(n_atoms, 1))
    for start in range(0, n_k, block):
        k = vectors[start : start + block]
        k2 = (k * k).sum(dim=1)
        weight = torch.exp(-k2 / (4.0 * alpha**2)) / k2
        phase = coord @ k.transpose(0, 1)
        cos, sin = torch.cos(phase), torch.sin(phase)
        source = charge[:, None].expand_as(phase)
        if quadrupole is not None:
            source = source - 0.5 * torch.einsum("ka,nab,kb->nk", k, quadrupole, k)
        real, imag = source * cos, source * sin
        if dipole is not None:
            along = dipole @ k.transpose(0, 1)
            real, imag = real - along * sin, imag + along * cos
        real, imag = weight * real.sum(dim=0), weight * imag.sum(dim=0)
        # Im[S* exp(i k.r_i)], and the half space counted twice.
        field = field + (sin * real - cos * imag) @ k
    field = (8.0 * math.pi / volume) * field
    if dipole is not None:
        field = field + (4.0 * alpha**3 / (3.0 * math.sqrt(math.pi))) * dipole
    return field


def long_range_field(
    term: torch.nn.Module,
    coord: torch.Tensor,
    charge: torch.Tensor,
    box: torch.Tensor | None,
    mask: torch.Tensor | None = None,
    dipole: torch.Tensor | None = None,
    quadrupole: torch.Tensor | None = None,
) -> torch.Tensor:
    """The field ``-dE/d(mu_i)`` of ``term``'s energy at every atom, in
    V/angstrom, ``(nf, nloc, 3)`` float64.

    The arguments are the term's own. The sum follows the term: the 3D one
    with a cell, the slab correction's field added where the term has it,
    and the pair sum's without a cell. Differentiable to any order.
    """
    nf, nloc = charge.shape
    charge, dipole, quadrupole = _checked_moments(charge, dipole, quadrupole, mask)
    coord = coord.reshape(nf, nloc, 3).to(torch.float64)
    charge = charge.to(torch.float64)
    alpha = float(term.alpha)
    if dipole is not None:
        dipole = dipole.to(torch.float64)
    if quadrupole is not None:
        quadrupole = quadrupole.to(torch.float64)
    if box is None or not term.needs_cell:
        return ELECTROSTATIC_CONVERSION * _field_of(
            lambda mu: isolated_multipole_energy(coord, charge, alpha, mu, quadrupole),
            coord,
            dipole,
            getattr(term, "max_isolated_atoms", None),
        )
    cell = box.reshape(nf, 3, 3).to(torch.float64)
    k_cutoff = getattr(term, "k_cutoff", None)
    if k_cutoff is None:
        k_cutoff = _checked_k_cutoff(alpha, None, DEFAULT_ACCURACY)
    field = torch.stack(
        [
            reciprocal_field(
                coord[frame],
                charge[frame],
                cell[frame],
                alpha,
                k_cutoff,
                None if dipole is None else dipole[frame],
                None if quadrupole is None else quadrupole[frame],
            )
            for frame in range(nf)
        ]
    )
    if getattr(term, "slab_correction", False):
        field = field + _field_of(
            lambda mu: slab_multipole_correction(
                coord, charge, cell, term.pbc, mu, quadrupole
            ),
            coord,
            dipole,
        )
    return ELECTROSTATIC_CONVERSION * field


def _field_of(energy, coord, dipole, max_atoms=None) -> torch.Tensor:
    """``-d energy(mu).sum() / d mu`` at ``dipole`` (zero for None), for a
    closed-form energy in plain torch."""
    if max_atoms is not None and coord.shape[0] * coord.shape[1] > max_atoms:
        raise ValueError(
            f"{coord.shape[0] * coord.shape[1]} atoms exceed max_isolated_atoms "
            f"= {max_atoms}: the isolated field has a dense O(N^2) kernel only."
        )
    if dipole is None:
        dipole = torch.zeros_like(coord, requires_grad=True)
    elif not dipole.requires_grad:
        dipole = dipole.clone().requires_grad_(True)
    with torch.enable_grad():
        (slope,) = torch.autograd.grad(
            energy(dipole).sum(), dipole, create_graph=True, allow_unused=True
        )
    return torch.zeros_like(coord) if slope is None else -slope


def induced_dipoles(
    field: torch.Tensor, polarizability: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The induced dipoles ``(..., 3)`` in e angstrom and their energy per
    atom ``(...,)`` in eV, for a field in V/angstrom and polarizabilities
    ``(...,)`` (isotropic) or ``(..., 3, 3)`` in e angstrom^2/V."""
    polarizability = polarizability.to(field.dtype)
    if polarizability.shape == field.shape[:-1]:
        induced = polarizability[..., None] * field
    elif polarizability.shape == (*field.shape, 3):
        induced = torch.einsum("...ab,...b->...a", polarizability, field)
    else:
        raise ValueError(
            f"polarizability must have shape {tuple(field.shape[:-1])} or "
            f"{(*field.shape, 3)}, got {tuple(polarizability.shape)}"
        )
    return induced, -0.5 * (field * induced).sum(dim=-1)
