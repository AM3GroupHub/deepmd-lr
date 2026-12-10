# SPDX-License-Identifier: MIT
"""The charge shield's fused envelope (:mod:`deepmd_lr.kernels.shield`).

One Triton kernel each way in an evaluation, the torch route wherever a
second derivative is taken: the same numbers, and a second derivative through
the kernel refused rather than dropped.
"""

import pytest
import torch
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

import deepmd_lr.charge_shield as charge_shield
from deepmd_lr.charge_shield import envelope
from deepmd_lr.hessian import kernels_off
from deepmd_lr.kernels.shield import available
from deepmd_lr.neighbors import build_neighbor_graph_fast

from .test_bridging import contact_frame
from .test_bridging_gpu import fused_config
from .test_dpa4 import roughened

pytestmark = pytest.mark.skipif(not available(), reason="Triton on CUDA required")


def graph(seed: int, index_dtype=torch.int64, n_node: int = 400, n_edge: int = 1200):
    """Edges mostly beyond every window, a few inside, a few closed; masked
    edges, two padded nodes, an empty window, and a type with a wide window
    that no atom has."""
    g = torch.Generator().manual_seed(seed)
    atype = torch.randint(0, 3, (n_node,), generator=g)
    atype[-2:] = -1
    index = torch.randint(0, n_node, (2, n_edge), generator=g)
    direction = torch.nn.functional.normalize(
        torch.randn(n_edge, 3, generator=g), dim=1
    )
    length = torch.where(
        torch.rand(n_edge, generator=g) < 0.8,
        1.0 + 4.0 * torch.rand(n_edge, generator=g),
        0.3 + 0.8 * torch.rand(n_edge, generator=g),
    )
    mask = torch.rand(n_edge, generator=g) > 0.1
    vec = direction * length[:, None]
    vec[~mask] = 0.0
    lo = 0.4 + 0.3 * torch.rand(4, 4, generator=g, dtype=torch.float64)
    lo = (lo + lo.T) / 2
    hi = lo + 0.25
    hi[0, 2] = hi[2, 0] = lo[0, 2]  # an empty window
    lo[3, :] = lo[:, 3] = 3.0  # type 3: present in the tables, not in atype
    hi[3, :] = hi[:, 3] = 4.0
    return (
        atype.to(DEVICE),
        index.to(DEVICE, index_dtype),
        vec.to(DEVICE).requires_grad_(True),
        mask.to(DEVICE),
        lo.to(DEVICE),
        hi.to(DEVICE),
    )


@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_it_is_the_torch_route(seed, index_dtype):
    atype, index, vec, mask, lo, hi = graph(seed, index_dtype)
    upstream = torch.rand(atype.shape[0], device=DEVICE)
    out = {}
    for fused in (False, True):
        w = envelope(atype, index, vec, mask, lo, hi, fused=fused)
        (g,) = torch.autograd.grad((w * upstream).sum(), vec)
        out[fused] = (w.detach(), g)
    w, g = out[False]
    assert int((w == 0).sum()) and int(((w > 0) & (w < 1)).sum())
    assert w[-2:].eq(1).all()
    torch.testing.assert_close(out[True][0], w, atol=2e-6, rtol=0)
    torch.testing.assert_close(
        out[True][1], g, atol=1e-5 * float(g.abs().max()), rtol=0
    )


def test_a_graph_without_edges():
    atype, index, vec, mask, lo, hi = graph(0, n_edge=0)
    w = envelope(atype, index, vec, mask, lo, hi, fused=True)
    assert w.eq(1).all()


def test_a_second_derivative_is_refused():
    """What training on forces would take: the weights' gradient of a force
    that the envelope is part of."""
    atype, index, vec, mask, lo, hi = graph(0)
    weight = torch.ones(atype.shape[0], device=DEVICE, requires_grad=True)
    w = envelope(atype, index, vec, mask, lo, hi, fused=True)
    (force,) = torch.autograd.grad((w * weight).sum(), vec, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice"):
        force.square().sum().backward()


def test_training_and_hessians_take_the_torch_route(monkeypatch):
    calls = []
    kernel = charge_shield.fused_envelope
    monkeypatch.setattr(
        charge_shield,
        "fused_envelope",
        lambda *args: calls.append(1) or kernel(*args),
    )
    model = roughened(get_model(fused_config(lr=True)))
    coord, atype, cell = contact_frame()
    graph = build_neighbor_graph_fast(coord, atype, cell, 6.0)
    arguments = (
        atype.reshape(-1),
        graph.edge_index,
        graph.edge_vec.to(torch.float32),
        graph.edge_mask,
    )
    model.charge_envelope(*arguments)
    assert len(calls) == 1  # an evaluation
    model.train()
    model.charge_envelope(*arguments)
    assert len(calls) == 1  # training
    model.eval()
    with kernels_off():  # a Hessian
        assert not available()
        model.charge_envelope(*arguments)
    assert len(calls) == 1
