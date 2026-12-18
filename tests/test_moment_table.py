# SPDX-License-Identifier: MIT
"""A multipole head on a compressed DPA4C: its moments from the radial table.

What is pinned:
- **The table is the descriptor**: the moments it gives are the ones the
  uncompressed descriptor reduces, and so are their gradients.
- **It holds what it has met**: a new type extends it, another frame
  condition rebuilds it.
- **The Triton kernel is the torch route**, values and gradients.
- **The compressed model is the uncompressed one**: energy, forces, charges,
  moments and Born tensors, serial and partitioned, by either route; with
  induced dipoles too.
"""

import copy
import types

import numpy as np
import pytest
import torch
from deepmd.pt_expt.kernels.dpa4c.graph_compress import op_available
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.fitting.moment_table import MomentTable
from deepmd_lr.kernels import moments as kernel

from .test_dpa4 import evaluate, roughened
from .test_induced_dipole import config as induced_config
from .test_joint_model import DESCRIPTOR, frame
from .test_multipole_model import TestBornTensor as _BornTensor
from .test_multipole_model import config

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)
needs_operator = pytest.mark.skipif(
    not op_available(), reason="compression needs DeePMD-kit's compiled operator"
)
needs_triton = pytest.mark.skipif(not kernel.available(), reason="needs Triton")
CONDITION = (0.0, 1.0)


def build(
    lmax: int = 2,
    precision: str = "float64",
    *,
    type_map=("O", "H"),
    anisotropic: bool | None = None,
    **descriptor,
):
    """A multipole head of degree ``lmax``; with ``anisotropic`` set, also
    induced dipoles (``lmax`` 0: those alone)."""
    if anisotropic is None:
        cfg = config(lmax)
    else:
        cfg = induced_config("dpa4c", lmax, anisotropic=anisotropic)
    cfg["type_map"] = list(type_map)
    cfg["descriptor"] = {
        **copy.deepcopy(DESCRIPTOR),
        "precision": precision,
        "add_chg_spin_ebd": True,
        "default_chg_spin": list(CONDITION),
        **descriptor,
    }
    for block in (cfg["fitting_net"], *cfg["long_range"].values()):
        if "precision" in block:
            block["precision"] = precision
    return roughened(get_model(cfg))


def captured(model, system, dtype=None):
    """The graph of one forward and the moments the descriptor reduced on
    it."""
    coord, atype, cell = system
    with model._capturing_backbone() as seen:
        model(coord, atype, box=cell)
    edge_vec = seen["edge_vec"].detach().to(dtype or seen["edge_vec"].dtype)
    graph = types.SimpleNamespace(
        edge_vec=edge_vec.clone().requires_grad_(True),
        edge_index=seen["edge_index"],
        edge_mask=seen["edge_mask"],
    )
    return graph, atype.reshape(-1), seen["equivariant"]


def weights(like: torch.Tensor) -> torch.Tensor:
    rng = torch.Generator().manual_seed(3)
    return torch.randn(like.shape, generator=rng, dtype=torch.float64).to(like)


class TestTable:
    @pytest.mark.parametrize("lmax", [1, 2])
    @pytest.mark.parametrize("exclude_types", [[], [[0, 1]]])
    def test_it_gives_the_descriptors_moments(self, lmax, exclude_types):
        model = build(lmax, exclude_types=exclude_types)
        descriptor = model.atomic_model.descriptor
        graph, atype, reference = captured(model, frame(n_mol=16, box=14.0))
        table = MomentTable(descriptor, lmax)
        assert not table.fused(graph.edge_vec)  # float64: the torch route
        moments = table(graph, atype, CONDITION)
        start = descriptor.degree_offsets[1]
        stop = descriptor.degree_offsets[lmax + 1]
        assert moments.shape == (atype.shape[0], stop)
        assert float(reference[:, start:stop].detach().abs().max()) > 0.1
        torch.testing.assert_close(
            moments[:, start:], reference[:, start:stop], atol=1e-8, rtol=0
        )
        assert float(moments[:, :start].abs().max()) == 0.0

    def test_its_gradient_is_the_descriptors(self):
        model = build(2)
        descriptor = model.atomic_model.descriptor
        coord, atype, cell = frame(n_mol=16, box=14.0)
        start, stop = descriptor.degree_offsets[1], descriptor.degree_offsets[3]
        with model._capturing_backbone() as seen:
            model(coord, atype, box=cell)
        reference = seen["equivariant"][:, start:stop]
        weight = weights(reference)
        (expected,) = torch.autograd.grad((reference * weight).sum(), seen["edge_vec"])
        graph = types.SimpleNamespace(
            edge_vec=seen["edge_vec"].detach().clone().requires_grad_(True),
            edge_index=seen["edge_index"],
            edge_mask=seen["edge_mask"],
        )
        moments = MomentTable(descriptor, 2)(graph, atype.reshape(-1), CONDITION)
        (gradient,) = torch.autograd.grad(
            (moments[:, start:] * weight).sum(), graph.edge_vec
        )
        assert float(expected.abs().max()) > 0.1
        torch.testing.assert_close(gradient, expected, atol=1e-6, rtol=0)

    def test_it_grows_with_the_types_it_meets(self):
        model = build(2)
        descriptor = model.atomic_model.descriptor
        graph, atype, reference = captured(model, frame(n_mol=6, box=10.0))
        table = MomentTable(descriptor, 2)
        only_h = atype == 1
        hydrogen = types.SimpleNamespace(
            edge_vec=graph.edge_vec,
            edge_index=graph.edge_index,
            edge_mask=graph.edge_mask
            & only_h[graph.edge_index[0]]
            & only_h[graph.edge_index[1]],
        )
        table(hydrogen, torch.ones_like(atype), CONDITION)
        rows = table.knots + 1
        assert table.table.shape[0] == rows  # one ordered pair
        moments = table(graph, atype, CONDITION)
        assert table.table.shape[0] == 4 * rows
        start = descriptor.degree_offsets[1]
        torch.testing.assert_close(
            moments[:, start:], reference[:, start:], atol=1e-8, rtol=0
        )
        held = table.table
        table(graph, atype, CONDITION)
        assert table.table is held  # nothing new: nothing rebuilt

    def test_another_frame_condition_rebuilds_it(self):
        model = build(2)
        descriptor = model.atomic_model.descriptor
        graph, atype, _ = captured(model, frame(n_mol=6, box=10.0))
        table = MomentTable(descriptor, 2)
        neutral = table(graph, atype, CONDITION)
        charged = table(graph, atype, (1.0, 2.0))
        assert float((charged - neutral).abs().max()) > 1e-6
        again = table(graph, atype, CONDITION)
        torch.testing.assert_close(again, neutral, atol=1e-12, rtol=0)

    def test_mutating_the_condition_rebuilds_it(self):
        model = build()
        graph, atype, _ = captured(model, frame())
        descriptor = model.atomic_model.descriptor
        table = MomentTable(descriptor, 2)
        condition = list(CONDITION)
        neutral = table(graph, atype, condition)
        condition[:] = [1.0, 2.0]
        charged = table(graph, atype, condition)
        expected = MomentTable(descriptor, 2)(graph, atype, condition)
        assert float((expected - neutral).abs().max()) > 1e-6
        torch.testing.assert_close(charged, expected, atol=1e-12, rtol=0)

    def test_unchanged_types_need_no_device_read(self, monkeypatch):
        model = build(type_map=("O", "H", "C"))
        table = MomentTable(model.atomic_model.descriptor, 2)
        atype = frame()[1]
        table.ensure(atype.reshape(-1), CONDITION)

        def no_download(*args, **kwargs):
            raise AssertionError("unchanged types must not be downloaded again")

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "tolist", no_download)
            # Partitions make a fresh view of the same type buffer each step.
            table.ensure(atype.reshape(-1), CONDITION)

        # In-place changes and views of different rows must still grow the table.
        atype[0, 0] = 2
        table.ensure(atype.reshape(-1), CONDITION)
        assert table._known == {0, 1, 2}
        subset = MomentTable(model.atomic_model.descriptor, 2)
        subset.ensure(atype[0, :1], CONDITION)
        subset.ensure(atype[0, 1:], CONDITION)
        assert subset._known == {0, 1, 2}

    def test_unconditioned_descriptor(self):
        model = build(add_chg_spin_ebd=False, default_chg_spin=None)
        graph, atype, reference = captured(model, frame())
        descriptor = model.atomic_model.descriptor
        moments = MomentTable(descriptor, 2)(graph, atype)
        start = descriptor.degree_offsets[1]
        torch.testing.assert_close(
            moments[:, start:], reference[:, start:], atol=1e-8, rtol=0
        )

    @pytest.mark.parametrize("source", ["numpy", "inference"])
    def test_types_without_mutation_tracking_are_rechecked(self, source):
        descriptor = build(type_map=("O", "H", "C")).atomic_model.descriptor
        if source == "numpy":
            descriptor.cpu()
            array = np.array([0, 1], dtype=np.int64)
            atype = torch.from_numpy(array)
        else:
            with torch.inference_mode():
                atype = torch.tensor([0, 1], device=DEVICE)
        table = MomentTable(descriptor, 2)
        table.ensure(atype, CONDITION)
        if source == "numpy":
            array[0] = 2
        else:
            with torch.inference_mode():
                atype[0] = 2
        table.ensure(atype, CONDITION)
        assert table._known == {0, 1, 2}

    def test_source_types_only_supply_the_cache_key(self):
        descriptor = build().atomic_model.descriptor
        table = MomentTable(descriptor, 2)
        # DeePMD moves types to the descriptor device and clamps padding to 0.
        source = torch.tensor([-1, 1])
        actual = source.to(DEVICE).clamp(min=0)
        table.ensure(actual, CONDITION, type_source=source)
        assert table.table.device == actual.device
        assert table._known == {0, 1}


@needs_triton
class TestKernel:
    @pytest.mark.parametrize("lmax", [1, 2])
    def test_it_is_the_torch_route(self, lmax, monkeypatch):
        model = build(lmax, "float32")
        descriptor = model.atomic_model.descriptor
        graph, atype, _ = captured(
            model, frame(n_mol=16, box=14.0), dtype=torch.float32
        )
        table = MomentTable(descriptor, lmax)
        results = []
        for switch in ("1", "0"):
            monkeypatch.setenv("DP_LR_TRITON", switch)
            assert table.fused(graph.edge_vec) == (switch == "1")
            moments = table(graph, atype, CONDITION)
            (gradient,) = torch.autograd.grad(
                (moments * weights(moments)).sum(), graph.edge_vec
            )
            results.append((moments.detach(), gradient))
        (fused, fused_gradient), (plain, plain_gradient) = results
        assert float(plain.abs().max()) > 0.1
        assert float(plain_gradient.abs().max()) > 0.1
        torch.testing.assert_close(fused, plain, atol=2e-6, rtol=0)
        torch.testing.assert_close(fused_gradient, plain_gradient, atol=5e-6, rtol=0)

    def test_a_second_derivative_is_refused(self):
        model = build(2, "float32")
        graph, atype, _ = captured(model, frame(n_mol=6, box=10.0), dtype=torch.float32)
        table = MomentTable(model.atomic_model.descriptor, 2)
        moments = table(graph, atype, CONDITION)
        (gradient,) = torch.autograd.grad(
            moments.square().sum(), graph.edge_vec, create_graph=True
        )
        with pytest.raises(RuntimeError):
            torch.autograd.grad(gradient.square().sum(), graph.edge_vec)

    def test_training_takes_the_torch_route(self):
        model = build(2, "float32")
        descriptor = model.atomic_model.descriptor
        graph, _, _ = captured(model, frame(n_mol=6, box=10.0), dtype=torch.float32)
        table = MomentTable(descriptor, 2)
        assert table.fused(graph.edge_vec)
        descriptor.train()
        assert not table.fused(graph.edge_vec)


@needs_operator
class TestCompressedModel:
    def test_partial_type_map_does_not_download_each_step(self):
        from deepmd_lr.lr.multipole import MultipoleLongRangeEnergy
        from deepmd_lr.nvalchemi import DistributedEvaluator

        from .test_sync import count_syncs

        model = build(2, "float32", type_map=("O", "H", "C"))
        model.long_range_energy = MultipoleLongRangeEnergy(mesh_dimensions=[24] * 3)
        coord, atype, cell = frame(n_mol=16, box=14.0)
        evaluator = DistributedEvaluator(
            model, atype[0].cpu().numpy(), cell[0].cpu().numpy(),
            devices=[DEVICE], compress=True, memory_headroom=None,
        )  # fmt: skip
        counts = count_syncs(evaluator, coord[0])
        assert "aten::nonzero" not in counts, counts
        assert counts.get("dtoh", 0) <= 2, counts  # PME and the result word only

    def test_loading_weights_rebuilds_moments(self):
        model = build(2, "float32")
        other = roughened(build(2, "float32"))
        model.enable_compression()
        other.enable_compression()
        system = frame()
        evaluate(model, *system)  # Populate the old weights' derived table.
        # Loading through a parent module must invalidate it too.
        parent = torch.nn.ModuleDict({"model": model})
        parent.load_state_dict(torch.nn.ModuleDict({"model": other}).state_dict())
        actual, expected = evaluate(model, *system), evaluate(other, *system)
        for key in ("energy", "force", "virial", "dipole", "quadrupole"):
            torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=0)

    @pytest.mark.parametrize("triton", ["1", "0"])
    @pytest.mark.parametrize("lmax", [1, 2])
    def test_it_is_the_uncompressed_model(self, lmax, triton, monkeypatch):
        monkeypatch.setenv("DP_LR_TRITON", triton)
        model = build(lmax, "float32")
        system = frame(n_mol=16, box=14.0)
        before = evaluate(model, *system)
        born = _BornTensor.born(model, *system)
        model.enable_compression()
        after = evaluate(model, *system)
        assert model._moment_table is not None
        assert model._moment_table.fused(system[0].float()) == (
            triton == "1" and kernel.available()
        )
        keys = ["charge", "dipole"] + ["quadrupole"] * (lmax == 2)
        for key in keys:
            torch.testing.assert_close(after[key], before[key], atol=2e-6, rtol=0)
        assert float(after["energy"]) == pytest.approx(
            float(before["energy"]), abs=2e-5
        )
        torch.testing.assert_close(after["force"], before["force"], atol=1e-4, rtol=0)
        torch.testing.assert_close(
            _BornTensor.born(model, *system), born, atol=1e-4, rtol=0
        )

    @pytest.mark.parametrize("triton", ["1", "0"])
    @pytest.mark.parametrize(
        ("lmax", "anisotropic"), [(0, False), (0, True), (2, True)]
    )
    def test_induced_dipoles_are_the_uncompressed_ones(
        self, lmax, anisotropic, triton, monkeypatch
    ):
        monkeypatch.setenv("DP_LR_TRITON", triton)
        model = build(lmax, "float32", anisotropic=anisotropic)
        system = frame(n_mol=16, box=14.0)
        before = evaluate(model, *system)
        born = _BornTensor.born(model, *system)
        model.enable_compression()
        after = evaluate(model, *system)
        assert (model._moment_table is not None) == (anisotropic or lmax > 0)
        assert float(before["induced_dipole"].abs().max()) > 1e-3
        keys = ["charge", "polarizability", "field", "induced_dipole"]
        keys += ["dipole", "quadrupole"] * (lmax == 2)
        for key in keys:
            torch.testing.assert_close(after[key], before[key], atol=1e-5, rtol=1e-5)
        assert float(after["energy"]) == pytest.approx(
            float(before["energy"]), abs=5e-5
        )
        torch.testing.assert_close(after["force"], before["force"], atol=2e-4, rtol=0)
        torch.testing.assert_close(
            _BornTensor.born(model, *system), born, atol=2e-4, rtol=0
        )

    def test_partitions_are_the_serial_model(self):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = build(2, "float32")
        model.enable_compression()
        system = frame(n_mol=16, box=14.0)
        coord, atype, cell = (t[0].cpu().numpy() for t in system)
        serial = evaluate(model, *system)
        born = _BornTensor.born(model, *system).cpu().numpy()
        for n in (1, 2, 4):
            out = to_numpy(
                evaluate_partitioned(
                    model, coord, atype, cell, n_partitions=n,
                    devices=[DEVICE] * n, compute_virial=True, compute_born=True,
                )
            )  # fmt: skip
            assert out["energy"] == pytest.approx(float(serial["energy"]), abs=2e-5)
            for key in ("force", "virial", "charge", "dipole", "quadrupole"):
                reference = serial[key].detach().cpu().numpy().reshape(out[key].shape)
                assert np.abs(out[key] - reference).max() < 1e-4, (n, key)
            assert np.abs(out["born_charge"] - born).max() < 1e-4, n
