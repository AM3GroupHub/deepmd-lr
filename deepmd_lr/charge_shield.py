# SPDX-License-Identifier: MIT
"""Switch an atom's charge off at a short contact.

A fitted charge head has seen no pair closer than the shortest contact of its
training data. Below it the head's output is an extrapolation, and with
DeePMD-kit's bridging (``bridging_method``) a frozen value: there the
descriptor reads a clamped separation. Each atom's charge is therefore
weighted by the envelope

    w_i = prod_j s(r_ij)

over its neighbours, with one C2 step ``s`` per pair that is exactly 0 at and
below the lower end of the pair's window and exactly 1 at and above its upper
end. The envelope enters the total-charge projection as its weight, ``q_i =
w_i (raw_i + shift)``: an atom in contact carries no charge, whatever offset
its head's raw output has, and the others share the deficit. With every
neighbour beyond its window the envelope is exactly 1 and the charges are the
ones that were fitted.

Two sources of windows:

- :func:`clamp_windows`, the default with ``bridging_method``: for each pair
  of types, from where DeePMD-kit's contact clamp freezes the separation the
  descriptor reads up to the pair's data edge, where the descriptor reads the
  true one again. The charges are shielded exactly where the descriptor is.
- :func:`uniform_windows`: ``long_range.charge_shield: [r_lo, r_hi]``, one
  window in angstrom for every pair.

The envelope is a differentiable function of the edge vectors, to any order:
whatever is differentiated through the charges (forces, virials, Born
tensors, Hessian rows) picks its derivative up on the way. An evaluation,
which needs the first derivative only, can take one Triton kernel each way
instead (``fused``, :mod:`deepmd_lr.kernels.shield`).
"""

from typing import Any

import torch

from deepmd_lr.kernels.shield import (
    available,
    fused_envelope,
)

__all__ = ["clamp_windows", "envelope", "uniform_windows"]


def uniform_windows(
    n_type: int, r_lo: float, r_hi: float, device: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """One window ``[r_lo, r_hi]`` in angstrom for every pair of types:
    ``(n_type, n_type)`` tables of the lower and upper ends, float64."""
    shape = (n_type, n_type)
    return (
        torch.full(shape, float(r_lo), dtype=torch.float64, device=device),
        torch.full(shape, float(r_hi), dtype=torch.float64, device=device),
    )


def clamp_windows(clamp: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The windows of DeePMD-kit's contact clamp, per pair of types.

    ``clamp`` is the descriptor's ``contact_clamp``. Its ``edges`` table holds
    each pair's data edge and is updated while a model trains, so the windows
    are read from it at every call: from ``inner`` times the edge, at and
    below which the descriptor reads a frozen separation, up to the edge.
    The table's last row and column belong to DeePMD-kit's padding type and
    are dropped.
    """
    edges = clamp.edges[:-1, :-1].to(torch.float64)
    return float(clamp.inner) * edges, edges


def envelope(
    atype: torch.Tensor,
    edge_index: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_mask: torch.Tensor,
    r_lo: torch.Tensor,
    r_hi: torch.Tensor,
    *,
    fused: bool = False,
) -> torch.Tensor:
    """Per-node factor in [0, 1], ``(N,)`` in ``edge_vec``'s dtype.

    ``w_i`` is the product of the step over the edges into node ``i``. An
    edge counts when it is unmasked and both ends are atoms of a type in the
    tables (a padded node has type -1). The graph holds every edge into an
    owned node, so an owned node's product is complete; a ghost's is not, and
    is not used.

    ``r_lo`` and ``r_hi`` are ``(n_type, n_type)`` tables in angstrom; a pair
    whose window is empty (``r_hi <= r_lo``) is never inside it.

    ``fused`` takes the Triton kernel where it can run (float32 on CUDA,
    Triton installed, ``DP_LR_TRITON`` not 0): the same numbers, but
    differentiable once only, so for an evaluation and not for training.
    """
    if fused and edge_vec.is_cuda and edge_vec.dtype == torch.float32 and available():
        return fused_envelope(atype, edge_index, edge_vec, edge_mask, r_lo, r_hi)
    n_type = r_lo.shape[0]
    src, dst = edge_index[0].long(), edge_index[1].long()
    real = (atype >= 0) & (atype < n_type)
    kind = atype.clamp(0, n_type - 1).long()
    valid = edge_mask.bool() & real[src] & real[dst]
    # A padded edge carries a zero vector: give it a harmless length.
    r2 = edge_vec.square().sum(-1)
    r = torch.sqrt(torch.where(valid, r2, torch.ones_like(r2)))
    lo = r_lo[kind[src], kind[dst]].to(r.dtype)
    hi = r_hi[kind[src], kind[dst]].to(r.dtype)
    width = torch.where(hi > lo, hi - lo, torch.ones_like(hi))
    t = ((r - lo) / width).clamp(0.0, 1.0)
    s = t * t * t * (t * (6.0 * t - 15.0) + 10.0)
    inside = valid & (hi > lo) & (r < hi)
    closed = inside & (s <= 0)
    partial = inside & ~closed
    s = torch.where(partial, s, torch.ones_like(s))
    # A closed edge contributes the constant -inf: exp(sum(log s)) and its
    # derivatives are exactly zero, without differentiating log(0).
    log_s = torch.where(closed, torch.full_like(s, -torch.inf), s.log())
    log_w = torch.zeros(atype.shape[0], dtype=log_s.dtype, device=log_s.device)
    return torch.exp(log_w.index_add(0, dst, log_s))
