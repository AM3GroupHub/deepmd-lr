# SPDX-License-Identifier: MIT
r"""The charge shield's envelope in one pass over the edges, and its backward.

:func:`deepmd_lr.charge_shield.envelope` weighs every atom's charge by

.. math::
    w_i = \prod_j s(r_{ij}),

one C\ :sup:`2` step per edge into the atom. In plain torch that is a dozen
tensors of the size of the edge list each way, 68 ms of a 160 ms MD step at
98,304 water atoms on a GB10, for a product that is exactly 1 almost
everywhere. Here the forward reads each edge's vector and mask once; only an
edge shorter than the largest window of the types present reads its ends and
its pair's window, and only one inside its window adds :math:`\log s` (or a
closed mark) onto its destination. The backward writes

.. math::
    \frac{\partial L}{\partial \mathbf{r}_e} = \frac{\partial L}{\partial w_i}
        \, w_i \, \frac{s'(r_e)}{s(r_e)} \, \frac{\mathbf{r}_e}{r_e}

for those edges and zero for the rest. No value is read back to the host.

First derivatives only: forces, the virial and Born tensors of an evaluation.
A second derivative (training on forces, a Hessian) takes the torch route.
"""

import math
from typing import (
    Any,
)

import torch
from torch.autograd.function import (
    once_differentiable,
)

from deepmd_lr.kernels.moments import (
    available,
)

__all__ = ["available", "fused_envelope"]

_BLOCK = 256

try:
    import triton
    import triton.language as tl
except ImportError:  # the torch route serves
    triton = None


if triton is not None:

    @triton.jit
    def _contacts(
        vec_ptr, index_ptr, mask_ptr, type_ptr, lo_ptr, hi_ptr, reach_ptr,
        edge, n_edge, n_type,
    ):  # fmt: skip
        # One block of edges: which are inside their pair's window, partly
        # (0 < s < 1) or closed (s = 0), with what is needed of them.
        inside = edge < n_edge
        x = tl.load(vec_ptr + 3 * edge, mask=inside, other=0.0)
        y = tl.load(vec_ptr + 3 * edge + 1, mask=inside, other=0.0)
        z = tl.load(vec_ptr + 3 * edge + 2, mask=inside, other=0.0)
        r2 = x * x + y * y + z * z
        # The length first: almost every edge leaves here, having read
        # nothing but its own vector and mask.
        near = (
            inside
            & (tl.load(mask_ptr + edge, mask=inside, other=0) != 0)
            & (r2 < tl.load(reach_ptr))
        )
        src = tl.load(index_ptr + edge, mask=near, other=0)
        dst = tl.load(index_ptr + n_edge + edge, mask=near, other=0)
        ti = tl.load(type_ptr + src, mask=near, other=-1)
        tj = tl.load(type_ptr + dst, mask=near, other=-1)
        # A padded node has type -1: no real atom, no contact.
        real = near & (ti >= 0) & (ti < n_type) & (tj >= 0) & (tj < n_type)
        pair = tl.where(real, ti * n_type + tj, 0)
        lo = tl.load(lo_ptr + pair, mask=real, other=0.0)
        hi = tl.load(hi_ptr + pair, mask=real, other=0.0)
        r = tl.sqrt(tl.where(real, r2, 1.0))
        width = tl.where(hi > lo, hi - lo, 1.0)
        t = tl.minimum(tl.maximum((r - lo) / width, 0.0), 1.0)
        s = t * t * t * (t * (6.0 * t - 15.0) + 10.0)
        window = real & (hi > lo) & (r < hi)
        closed = window & (s <= 0.0)
        partial = window & (s > 0.0)
        return x, y, z, r, t, s, width, dst, closed, partial

    @triton.jit
    def _forward(
        vec_ptr, index_ptr, mask_ptr, type_ptr, lo_ptr, hi_ptr, reach_ptr,
        log_ptr, closed_ptr, n_edge, n_type, BLOCK: tl.constexpr,
    ):  # fmt: skip
        edge = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        _, _, _, _, _, s, _, dst, closed, partial = _contacts(
            vec_ptr, index_ptr, mask_ptr, type_ptr, lo_ptr, hi_ptr, reach_ptr,
            edge, n_edge, n_type,
        )  # fmt: skip
        tl.atomic_add(log_ptr + dst, tl.log(tl.where(partial, s, 1.0)), mask=partial)
        tl.atomic_add(closed_ptr + dst, tl.where(closed, 1, 0), mask=closed)

    @triton.jit
    def _backward(
        vec_ptr, index_ptr, mask_ptr, type_ptr, lo_ptr, hi_ptr, reach_ptr,
        w_ptr, grad_ptr, out_ptr, n_edge, n_type, BLOCK: tl.constexpr,
    ):  # fmt: skip
        edge = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x, y, z, r, t, s, width, dst, _, partial = _contacts(
            vec_ptr, index_ptr, mask_ptr, type_ptr, lo_ptr, hi_ptr, reach_ptr,
            edge, n_edge, n_type,
        )  # fmt: skip
        # A closed edge has s' = 0, and closes its atom: w = 0 there, so
        # every edge into that atom has no derivative either.
        w = tl.load(w_ptr + dst, mask=partial, other=0.0)
        g = tl.load(grad_ptr + dst, mask=partial, other=0.0)
        one = 1.0 - t
        # s' / s with s' = 30 t^2 (1 - t)^2 / width.
        slope = 30.0 * t * t * one * one / (tl.where(partial, s, 1.0) * width)
        scale = g * w * slope / r
        tl.store(out_ptr + 3 * edge, scale * x, mask=partial)
        tl.store(out_ptr + 3 * edge + 1, scale * y, mask=partial)
        tl.store(out_ptr + 3 * edge + 2, scale * z, mask=partial)


def _reach(atype: torch.Tensor, r_hi: torch.Tensor) -> torch.Tensor:
    """The squared largest upper end among the pairs of types present,
    ``(1,)`` on the device: a prefilter, so it needs no host read."""
    n_type = r_hi.shape[0]
    # Slot 0 collects the padded nodes (type -1) and anything out of range.
    kinds = torch.where((atype >= 0) & (atype < n_type), atype + 1, 0).long()
    present = torch.zeros(n_type + 1, dtype=torch.bool, device=atype.device)
    present = present.scatter(0, kinds, torch.ones_like(kinds, dtype=torch.bool))[1:]
    both = present[:, None] & present[None, :]
    hi = torch.where(both, r_hi, torch.zeros_like(r_hi))
    return hi.amax().square().reshape(1)


class _Envelope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        edge_vec: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
        atype: torch.Tensor,
        r_lo: torch.Tensor,
        r_hi: torch.Tensor,
    ) -> torch.Tensor:
        n_node, n_edge, n_type = atype.shape[0], edge_vec.shape[0], r_lo.shape[0]
        lo = r_lo.to(device=edge_vec.device, dtype=edge_vec.dtype).contiguous()
        hi = r_hi.to(device=edge_vec.device, dtype=edge_vec.dtype).contiguous()
        reach = _reach(atype, hi)
        # Bound to names, so no contiguous copy is freed before the launch.
        vec = edge_vec.detach().contiguous()
        index = edge_index.contiguous()
        mask = edge_mask.contiguous().view(torch.uint8)
        types = atype.contiguous()
        log_sum = vec.new_zeros(n_node)
        closed = torch.zeros(n_node, dtype=torch.int32, device=vec.device)
        inputs = (vec, index, mask, types, lo, hi, reach)
        if n_edge:
            _forward[(math.ceil(n_edge / _BLOCK),)](
                *inputs, log_sum, closed, n_edge, n_type, BLOCK=_BLOCK
            )
        w = torch.where(closed > 0, torch.zeros_like(log_sum), torch.exp(log_sum))
        ctx.save_for_backward(*inputs, w)
        ctx.sizes = (n_edge, n_type)
        return w

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        *inputs, w = ctx.saved_tensors
        n_edge, n_type = ctx.sizes
        out = torch.zeros_like(inputs[0])
        if n_edge:
            _backward[(math.ceil(n_edge / _BLOCK),)](
                *inputs, w, grad.contiguous(), out, n_edge, n_type, BLOCK=_BLOCK
            )
        return out, None, None, None, None, None


def fused_envelope(
    atype: torch.Tensor,
    edge_index: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_mask: torch.Tensor,
    r_lo: torch.Tensor,
    r_hi: torch.Tensor,
) -> torch.Tensor:
    """:func:`deepmd_lr.charge_shield.envelope` in one kernel each way.

    ``edge_vec`` ``(E, 3)`` float32 on CUDA, ``edge_index`` ``(2, E)``
    ``[source, destination]``, ``edge_mask`` ``(E,)`` bool, ``atype``
    ``(N,)`` with -1 for a padded node, ``r_lo`` and ``r_hi`` the
    ``(n_type, n_type)`` windows in angstrom. Differentiable once with
    respect to ``edge_vec``.
    """
    return _Envelope.apply(edge_vec, edge_index, edge_mask, atype, r_lo, r_hi)
