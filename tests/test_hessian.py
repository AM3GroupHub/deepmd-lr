# SPDX-License-Identifier: MIT
"""Hessians of the whole model, and training on a few rows of them.

What is pinned:
- **The backbones**: DPA4C and DPA4 give exact Hessians on their PyTorch
  path, checked against finite differences of the forces.
- **The long-range chain rule**: on the dense isolated sum, which autograd
  differentiates to any order, the operators give the same rows and the same
  weight gradient; on Ewald, PME and the slab correction, which stop at
  second order, the rows match finite differences of the forces and the
  weight gradient finite differences in the weights. With charges alone and
  with dipoles and quadrupoles beside them.
- **The model**: the long-range term, the short-contact term, the charge
  filter, charged frames and clusters are all in the Hessian, and so are a
  multipole head and induced dipoles; rows are rows of the full matrix; the
  training rows reach the weights; what cannot be exact is refused.
- **Compressed models** give the Hessian of their own network, at the charge
  state their tables hold, never through the compressed kernel.
- **The loss**: the row term, its label flag, every row giving the full
  Hessian's error, and ``dp train`` with a Hessian pseudo-head.
- **The step, pass by pass**: the same loss and weight gradient as one
  backward over every row, every pass released before the next is built,
  and a peak memory that does not grow with the rows.
"""

import copy
import functools
import json
import os
import weakref

import numpy as np
import pytest
import torch
from deepmd.pt_expt.kernels.dpa4c.graph_compress import op_available
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr import hessian as hessian_module
from deepmd_lr.hessian import (
    LongRangeHessian,
    RowPasses,
    long_range_energy,
)
from deepmd_lr.loss import LongRangeEnergyLoss
from deepmd_lr.lr.multipole import IsolatedMultipoleEnergy, MultipoleLongRangeEnergy
from deepmd_lr.lr.term import IsolatedLongRangeEnergy, LongRangeEnergy

from .test_bridging import contact_frame
from .test_dpa4 import DESCRIPTOR as DPA4_DESCRIPTOR
from .test_dpa4 import roughened
from .test_induced_dipole import build as build_induced
from .test_joint_model import DESCRIPTOR, DT, FITTING, LONG_RANGE, frame
from .test_moment_table import build as build_moments

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)

EWALD = {"method": "ewald", "alpha": 0.4, "k_cutoff": 5.0}


def config(
    descriptor=None,
    long_range=True,
    reciprocal=EWALD,
    bridging=False,
    charge_filter=None,
):
    cfg = {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": copy.deepcopy(descriptor or DESCRIPTOR),
        "fitting_net": copy.deepcopy(FITTING),
    }
    if long_range:
        cfg["long_range"] = copy.deepcopy(LONG_RANGE)
        cfg["long_range"]["reciprocal"] = copy.deepcopy(reciprocal)
        if charge_filter is not None:
            cfg["long_range"]["charge_filter"] = charge_filter
    if bridging:
        cfg["bridging_method"] = "zbl"
    return cfg


def build(**kwargs):
    return roughened(get_model(config(**kwargs)))


def fd_hessian(model, coord, atype, box, h=1e-4, **kwargs):
    """``-dF/dx`` by central differences of the model's own forces."""
    n = coord.shape[1] * 3
    out = torch.zeros(n, n, dtype=DT, device=coord.device)
    for i in range(n):
        moved = coord.clone().reshape(-1)
        moved[i] += h
        plus = model(moved.reshape(coord.shape), atype, box=box, **kwargs)["force"]
        moved[i] -= 2 * h
        minus = model(moved.reshape(coord.shape), atype, box=box, **kwargs)["force"]
        out[i] = -(plus - minus).detach().reshape(-1) / (2 * h)
    return out


def assert_hessian(model, coord, atype, box, rel=1e-6, h=1e-4, **kwargs):
    hessian = model.hessian(coord, atype, box, **kwargs)[0]
    reference = fd_hessian(model, coord, atype, box, h=h, **kwargs)
    scale = float(reference.abs().max())
    assert scale > 1e-3
    assert float((hessian - reference).abs().max()) < rel * scale
    torch.testing.assert_close(hessian, hessian.T, atol=1e-10 * scale, rtol=0)


def charged(q: float) -> torch.Tensor:
    return torch.tensor([[q, 1.0]], dtype=DT, device=DEVICE)


def pseudo_head(model, rows: int):
    """``model`` as the ``same_as`` pseudo-head a Hessian loss trains: the
    mark ``same_as`` puts on a link, and the rows the loss asks for. The
    whole route through ``dp train`` is the CLI test at the end."""
    model._same_as_link = True
    model.hessian_rows = rows
    return model


# --------------------------------------------------------------------------
# The backbones.
# --------------------------------------------------------------------------


class TestBackbones:
    def test_dpa4c(self):
        assert_hessian(build(), *frame(n_mol=3, box=10.0), rel=1e-6)

    @pytest.mark.parametrize("blocks", [1, 2])
    def test_dpa4(self, blocks):
        descriptor = {**copy.deepcopy(DPA4_DESCRIPTOR), "n_blocks": blocks}
        assert_hessian(build(descriptor=descriptor), *frame(n_mol=3, box=10.0))

    def test_short_range_alone(self):
        assert_hessian(build(long_range=False), *frame(n_mol=3, box=10.0))


# --------------------------------------------------------------------------
# The long-range chain rule on its own.
# --------------------------------------------------------------------------


def toy_charges(x, weights):
    """Smooth charges of the positions, with weights to differentiate."""
    d2 = ((x[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1)
    q = (weights * torch.exp(-d2 / 4.0)).sum(-1)
    return q - q.mean(-1, keepdim=True)


def toy_moments(x, weights, moments):
    """Charges, and with ``moments`` 1 or 2 dipoles and quadrupoles too, all
    smooth in the positions: the keywords of a long-range term."""
    out = {"charge": toy_charges(x, weights)}
    if moments:
        separation = x[:, :, None, :] - x[:, None, :, :]
        d2 = (separation**2).sum(-1)
        dipole = ((weights * torch.exp(-d2 / 4.0))[..., None] * separation).sum(2)
        out["dipole"] = dipole
        if moments > 1:
            out["quadrupole"] = 0.5 * dipole[..., :, None] * dipole[..., None, :]
    return out


def rows_of(energy, x0, index):
    x = x0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(energy(x), x, create_graph=True)
    g = g.reshape(x0.shape[0], -1)
    out = [
        torch.autograd.grad(g[:, r].sum(), x, create_graph=True)[0].reshape(
            x0.shape[0], -1
        )
        for r in index
    ]
    return torch.stack(out, 1)


class TestLongRangeChainRule:
    @pytest.fixture
    def system(self):
        torch.manual_seed(0)
        x0 = torch.rand(2, 6, 3, dtype=DT, device=DEVICE) * 6.0 + 1.0
        weights = (0.3 * torch.randn(6, 6, dtype=DT, device=DEVICE)).requires_grad_()
        probe = torch.randn(2, 4, 18, dtype=DT, device=DEVICE)
        return x0, weights, probe, [0, 4, 11, 17]

    @pytest.mark.parametrize("moments", [0, 1, 2], ids=["q", "mu", "theta"])
    def test_it_is_autograd_where_autograd_goes_all_the_way(self, system, moments):
        x0, weights, probe, index = system
        kind = IsolatedMultipoleEnergy if moments else IsolatedLongRangeEnergy
        term = kind(alpha=0.4, isolated_kernel="dense")
        lr = LongRangeHessian(term, None, None)

        def sources(x):
            return toy_moments(x, weights, moments)

        plain = rows_of(lambda x: term(x, box=None, **sources(x)).sum(), x0, index)
        chain = rows_of(lambda x: long_range_energy(lr, x, **sources(x)), x0, index)
        torch.testing.assert_close(chain, plain, atol=1e-13, rtol=0)
        (g_plain,) = torch.autograd.grad((probe * plain).sum(), weights)
        (g_chain,) = torch.autograd.grad((probe * chain).sum(), weights)
        torch.testing.assert_close(g_chain, g_plain, atol=1e-10, rtol=0)

    @pytest.mark.parametrize(
        "settings,rel",
        [
            ({"method": "ewald", "k_cutoff": 4.0}, 1e-7),
            ({"method": "pme", "mesh_dimensions": [24, 24, 24]}, 5e-6),
            (
                {
                    "method": "pme",
                    "mesh_dimensions": [24, 24, 48],
                    "slab_correction": True,
                    "pbc": [True, True, False],
                },
                5e-6,
            ),
        ],
        ids=["ewald", "pme", "slab"],
    )
    @pytest.mark.parametrize("moments", [0, 1, 2], ids=["q", "mu", "theta"])
    def test_it_matches_differences_where_nvalchemiops_stops(
        self, system, settings, rel, moments
    ):
        x0, weights, probe, index = system
        box = torch.diag(torch.tensor([9.0, 9.0, 18.0], dtype=DT, device=DEVICE))
        box = box.expand(2, 3, 3).contiguous()
        kind = MultipoleLongRangeEnergy if moments else LongRangeEnergy
        term = kind(alpha=0.4, **settings)
        lr = LongRangeHessian(term, box, None)

        def rows(w):
            return rows_of(
                lambda x: long_range_energy(lr, x, **toy_moments(x, w, moments)),
                x0,
                index,
            )

        def force(x):
            x = x.clone().requires_grad_(True)
            energy = term(x, box=box, **toy_moments(x, weights, moments)).sum()
            return torch.autograd.grad(energy, x)[0].reshape(2, -1)

        chain, h = rows(weights), 1e-4
        reference = []
        for r in index:
            plus, minus = x0.clone().reshape(2, -1), x0.clone().reshape(2, -1)
            plus[:, r] += h
            minus[:, r] -= h
            reference.append(
                (force(plus.reshape(x0.shape)) - force(minus.reshape(x0.shape)))
                / (2 * h)
            )
        reference = torch.stack(reference, 1)
        scale = float(reference.abs().max())
        assert float((chain - reference).abs().max()) < 10 * rel * scale
        (gradient,) = torch.autograd.grad((probe * chain).sum(), weights)
        for i, j in ((0, 1), (3, 5)):

            def loss(step, i=i, j=j):
                with torch.no_grad():
                    moved = weights.detach().clone()
                    moved[i, j] += step
                return float((probe * rows(moved)).sum())

            e = 1e-5
            expected = (loss(e) - loss(-e)) / (2 * e)
            assert float(gradient[i, j]) == pytest.approx(expected, rel=10 * rel)


# --------------------------------------------------------------------------
# The whole model.
# --------------------------------------------------------------------------


class TestModel:
    def test_pme(self):
        reciprocal = copy.deepcopy(LONG_RANGE["reciprocal"])
        model = build(reciprocal=reciprocal)
        assert_hessian(model, *frame(n_mol=3, box=10.0), rel=5e-6)

    def test_a_charged_frame(self):
        assert_hessian(
            build(), *frame(n_mol=3, box=10.0), charge_spin=charged(1.0), rel=1e-6
        )

    def test_the_charge_filter(self):
        model = build(charge_filter=[0.02, 0.01])
        assert_hessian(model, *frame(n_mol=3, box=10.0), rel=1e-6)

    def test_a_cluster(self):
        model = build(reciprocal={"method": "isolated", "alpha": 0.4})
        coord, atype, _ = frame(n_mol=3, box=10.0)
        assert_hessian(model, coord, atype, None, rel=1e-6)

    @pytest.mark.parametrize("long_range", [False, True])
    def test_the_short_contact_term(self, long_range):
        """An O-H pair inside its window, with DeePMD-kit's bridging and the
        charge shield: a stiff wall, hence the small step."""
        model = build(long_range=long_range, bridging=True)
        assert_hessian(model, *contact_frame(), rel=1e-6, h=2e-5)

    def test_rows_are_rows_of_the_matrix(self):
        model = build()
        coord, atype, box = frame(n_mol=3, box=10.0)
        full = model.hessian(coord, atype, box)
        rows = model.hessian(coord, atype, box, rows=[5, 0, 26])
        torch.testing.assert_close(rows, full[:, [5, 0, 26]], atol=1e-13, rtol=0)

    def test_training_rows_reach_the_weights(self):
        """The rows a training step builds are differentiable in every head,
        and their weight gradient is the finite difference of the rows."""
        model = pseudo_head(build().train(), 3)
        coord, atype, box = frame(n_mol=3, box=10.0)
        out = model(coord, atype, box=box)
        passes = out["hessian_rows"]
        index = passes.rows
        assert isinstance(passes, RowPasses) and index.shape == (3,)
        rows = passes.all(create_graph=True)
        assert rows.shape == (1, 3, 27)
        probe = torch.randn_like(rows)
        (probe * rows).sum().backward()
        for head in (model.charge_fitting, model.atomic_model.fitting_net):
            # An output bias shifts the energy, or the charges before the
            # projection removes any shared shift: no part of the Hessian.
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert any(float(g.abs().max()) > 0 for g in grads)
        parameter = next(model.charge_fitting.parameters())
        analytic = float(parameter.grad.reshape(-1)[0])

        def loss(step):
            with torch.no_grad():
                parameter.reshape(-1)[0] += step
            try:
                return float(
                    (probe * model.hessian(coord, atype, box, rows=index)).sum()
                )
            finally:
                with torch.no_grad():
                    parameter.reshape(-1)[0] -= step

        e = 1e-5
        assert analytic == pytest.approx((loss(e) - loss(-e)) / (2 * e), rel=1e-5)

    def test_evaluation_reports_rows_without_a_graph(self):
        """A validation step reports its rows too, for the loss's display."""
        model = pseudo_head(build(), 3)
        coord, atype, box = frame(n_mol=3, box=10.0)
        rows = model(coord, atype, box=box)["hessian_rows"].all()
        assert rows.shape == (1, 3, 27) and not rows.requires_grad
        assert "hessian_rows" not in build()(coord, atype, box=box)

    def test_seeded_rows_are_a_function_of_the_step(self):
        """With a seed the rows ignore the global generator: one set per
        training step, the same in any run, and one fixed set in evaluation."""
        from deepmd_lr.hessian import sample_rows, set_step

        def rows(step, seed=5):
            torch.rand(int(torch.randint(1, 9, ())))  # other draws of a run
            return sample_rows(27, 4, "cpu", seed=seed, step=step).tolist()

        torch.manual_seed(0)
        first = [rows(s) for s in range(6)] + [rows(None)]
        torch.manual_seed(1)
        assert [rows(s) for s in range(6)] + [rows(None)] == first
        assert len({tuple(r) for r in first}) == 7
        assert all(len(set(r)) == 4 for r in first)
        assert rows(0, seed=6) != first[0]
        assert sample_rows(3, 4, "cpu", seed=5, step=0).tolist() == [0, 1, 2]

        coord, atype, box = frame(n_mol=3, box=10.0)
        model = pseudo_head(build().train(), 4)
        model.hessian_row_seed = 5
        try:
            for step in (0, 3):
                set_step(step)
                index = model(coord, atype, box=box)["hessian_rows"].rows
                assert index.tolist() == first[step]
            model.eval()
            for _ in range(2):
                index = model(coord, atype, box=box)["hessian_rows"].rows
                assert index.tolist() == first[-1]
        finally:
            set_step(0)

    def test_the_trainer_names_the_step(self):
        """``dp train`` tells the sampler which step it is taking."""
        from deepmd.pt_expt.train.training import Trainer

        from deepmd_lr.hessian import current_step, set_step
        from deepmd_lr.loss import _wrap_train_step

        assert Trainer.train_step.__qualname__.startswith("_wrap_train_step")

        class Fake:
            def train_step(self, task, step):
                return current_step()

        _wrap_train_step(Fake)
        try:
            assert Fake().train_step(None, 41) == 41
        finally:
            set_step(0)

    def test_only_a_pseudo_head_takes_rows(self):
        """A Hessian loss on the main branch (or any branch that is not a
        ``same_as`` pseudo-head) is refused at the first step."""
        model = build().train()
        model.hessian_rows = 3
        with pytest.raises(ValueError, match="same_as"):
            model(*frame(n_mol=3, box=10.0)[:2], box=frame(n_mol=3, box=10.0)[2])


class TestRefusals:
    def test_deepmd_kits_hessian_with_our_terms(self):
        with pytest.raises(NotImplementedError, match="model.hessian"):
            build().enable_hessian()

    def test_inference_kernels_are_switched_off_for_it(self, monkeypatch):
        """A process with the kernels on (one that compressed a model has
        ``DP_CUDA_INFER=1`` for good) still gets the exact Hessian, and its
        switches back afterwards."""
        model, system = build(), frame(n_mol=3, box=10.0)
        monkeypatch.delenv("DP_CUDA_INFER", raising=False)
        reference = model.hessian(*system)
        monkeypatch.setenv("DP_CUDA_INFER", "1")
        monkeypatch.setenv("DP_AMP_INFER", "1")
        torch.testing.assert_close(
            model.hessian(*system), reference, atol=1e-12, rtol=0
        )
        assert os.environ["DP_CUDA_INFER"] == "1"
        assert os.environ["DP_AMP_INFER"] == "1"


# --------------------------------------------------------------------------
# Multipole heads and induced dipoles.
# --------------------------------------------------------------------------


def multipole_model(lmax: int):
    """The model of the tests above with a multipole head of degree ``lmax``."""
    cfg = config()
    cfg["long_range"]["multipole_net"] = {"neuron": [8], "seed": 1, "lmax": lmax}
    return roughened(get_model(cfg))


class TestMoments:
    @pytest.mark.parametrize("lmax", [1, 2])
    def test_a_multipole_head(self, lmax):
        assert_hessian(multipole_model(lmax), *frame(n_mol=3, box=10.0))

    @pytest.mark.parametrize(
        "case",
        [("dpa4c", 0, False), ("dpa4c", 2, True), ("dpa4", 1, False)],
        ids=["dpa4c-iso", "dpa4c-l2-aniso", "dpa4-l1-iso"],
    )
    def test_induced_dipoles(self, case):
        descriptor, multipole, anisotropic = case
        model = build_induced(descriptor, multipole, anisotropic=anisotropic)
        assert_hessian(model, *frame(n_mol=3, box=10.0))

    def test_induced_dipoles_on_the_mesh(self):
        """The energy's sum on the PME mesh, the field's an explicit one: the
        model's own forward takes both."""
        model = build_induced("dpa4c", 1, anisotropic=True)
        model.long_range_energy = model.long_range_energy_for(
            torch.eye(3, dtype=DT) * 10.0,
            [True] * 3,
            {"method": "pme", "alpha": 0.4, "mesh_dimensions": [24, 24, 24]},
        )
        assert_hessian(model, *frame(n_mol=3, box=10.0), rel=5e-6)

    def test_induced_dipoles_of_a_cluster(self):
        model = build_induced("dpa4c", 1, anisotropic=True)
        coord, atype, _ = frame(n_mol=3, box=10.0)
        assert_hessian(model, coord, atype, None)

    def test_training_rows_reach_every_head(self):
        """The rows' weight gradient reaches the multipole and polarizability
        heads, and is the finite difference of the rows."""
        model = pseudo_head(build_induced("dpa4c", 1, anisotropic=True).train(), 3)
        coord, atype, box = frame(n_mol=3, box=10.0)
        passes = model(coord, atype, box=box)["hessian_rows"]
        index = passes.rows
        rows = passes.all(create_graph=True)
        probe = torch.randn_like(rows)
        (probe * rows).sum().backward()
        for head in (model.multipole_fitting, model.induced_fitting):
            parameter = next(head.parameters())
            analytic = float(parameter.grad.reshape(-1)[0])
            assert analytic != 0.0

            def loss(step, parameter=parameter):
                with torch.no_grad():
                    parameter.reshape(-1)[0] += step
                try:
                    return float(
                        (probe * model.hessian(coord, atype, box, rows=index)).sum()
                    )
                finally:
                    with torch.no_grad():
                        parameter.reshape(-1)[0] -= step

            e = 1e-5
            expected = (loss(e) - loss(-e)) / (2 * e)
            assert analytic == pytest.approx(expected, rel=1e-5)


# --------------------------------------------------------------------------
# Compressed models.
# --------------------------------------------------------------------------


def state(q: float, m: float) -> torch.Tensor:
    return torch.tensor([[q, m]], dtype=torch.float64, device=DEVICE)


def compressible(lmax: int | None):
    """A charge-conditioned float32 model, the one precision compression
    takes: short-range alone for ``lmax`` None, else with induced dipoles
    and a multipole head of degree ``lmax`` (none for 0)."""
    if lmax is not None:
        return build_moments(lmax, "float32", anisotropic=True)
    cfg = config(long_range=False)
    cfg["descriptor"].update(
        precision="float32", add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0]
    )
    cfg["fitting_net"]["precision"] = "float32"
    return roughened(get_model(cfg))


@pytest.mark.skipif(not op_available(), reason="needs the compression operator")
class TestCompressed:
    """In float32, the one precision compression takes: the network is the
    same before and after, so the Hessians agree to round-off."""

    @pytest.mark.parametrize(
        "lmax", [None, 0, 1, 2], ids=["short-range", "q", "mu", "theta"]
    )
    @pytest.mark.parametrize("folded", [(0.0, 1.0), (1.0, 2.0)], ids=["0-1", "1-2"])
    def test_it_is_the_networks_own(self, lmax, folded):
        """Induced dipoles on every long-range model, beside a multipole head
        of degree ``lmax``; at the default charge state and at another one
        folded into the tables."""
        model = compressible(lmax)
        coord, atype, box = frame(n_mol=3, box=10.0)
        reference = model.hessian(coord, atype, box, charge_spin=state(*folded))
        model.enable_compression(charge_spin=folded)
        descriptor = model.atomic_model.descriptor
        hessian = model.hessian(coord, atype, box)
        assert descriptor.compress
        scale = float(reference.abs().max())
        torch.testing.assert_close(hessian, reference, atol=1e-5 * scale, rtol=0)

    def test_the_kernel_is_never_reached(self, monkeypatch):
        """It has a first-order backward only: the Hessian's dense graph,
        without CSR views, keeps DeePMD-kit on the network."""
        from deepmd.pt_expt.kernels.dpa4c import graph_compress

        model = compressible(1)
        model.enable_compression()
        coord, atype, box = frame(n_mol=3, box=10.0)
        calls = []
        kernel = graph_compress.dpa4c_graph_compress
        monkeypatch.setattr(
            graph_compress,
            "dpa4c_graph_compress",
            lambda *a, **k: calls.append(1) or kernel(*a, **k),
        )
        model(coord, atype, box=box)
        assert calls  # the forward does use it
        calls.clear()
        model.hessian(coord, atype, box)
        assert not calls


# --------------------------------------------------------------------------
# The loss.
# --------------------------------------------------------------------------


def hessian_loss(**kwargs):
    # A negligible energy term, which the labels' `find_energy = 0` switches
    # off: upstream's loss is a plain 0 with every prefactor zero, which its
    # own `sqrt` then refuses.
    params = {
        "starter_learning_rate": 1e-3,
        "start_pref_e": 1e-12,
        "limit_pref_e": 1e-12,
        "start_pref_f": 0.0,
        "limit_pref_f": 0.0,
        "start_pref_h": 1.0,
        "limit_pref_h": 1.0,
        **kwargs,
    }
    return LongRangeEnergyLoss(**params)


class TestLoss:
    @staticmethod
    def labelled(model, nf=2, found=1.0):
        coord, atype, box = frame(n_mol=3, box=10.0)
        coord = torch.cat([coord, coord + 0.05])[:nf]
        atype, box = atype.expand(nf, -1), box.expand(nf, 3, 3)
        teacher = model.hessian(coord, atype, box).detach() * 1.1 + 0.01
        label = {
            "energy": torch.zeros(nf, 1, dtype=DT, device=DEVICE),
            "find_energy": 0.0,
            "force": torch.zeros(nf, 9, 3, dtype=DT, device=DEVICE),
            "find_force": 0.0,
            "hessian": teacher.reshape(nf, -1),
            "find_hessian": found,
        }
        return coord, atype, box, label

    def test_the_term_is_the_rows_error(self):
        model = pseudo_head(build().train(), 4)
        loss = hessian_loss(hessian_rows=4)
        coord, atype, box, label = self.labelled(model)
        out = model(coord, atype, box=box)
        value, more = loss.call(1e-3, 9, out, label)
        index = out["hessian_rows"].rows
        rows = model.hessian(coord, atype, box, rows=index)
        target = label["hessian"].reshape(2, 27, 27)[:, index]
        expected = float(((rows - target) ** 2).mean())
        assert float(value) == pytest.approx(expected, rel=1e-12)
        assert float(more["rmse_h"]) == pytest.approx(expected**0.5, rel=1e-12)

    def test_the_row_norm_sums_over_each_row(self):
        """``hessian_norm: "row"`` is the squared error summed over each row
        and averaged over rows and frames: 3N times the default mean, with
        the reported error still per element."""
        model = pseudo_head(build().train(), 4)
        coord, atype, box, label = self.labelled(model)
        out = model(coord, atype, box=box)
        mean, more_mean = hessian_loss(hessian_rows=4).call(1e-3, 9, out, label)
        row, more = hessian_loss(hessian_rows=4, hessian_norm="row").call(
            1e-3, 9, out, label
        )
        index = out["hessian_rows"].rows
        rows = model.hessian(coord, atype, box, rows=index)
        target = label["hessian"].reshape(2, 27, 27)[:, index]
        expected = float(((rows - target) ** 2).sum(-1).mean())
        assert float(row) == pytest.approx(expected, rel=1e-12)
        assert float(row) == pytest.approx(27 * float(mean), rel=1e-12)
        assert float(more["rmse_h"]) == pytest.approx(
            float(more_mean["rmse_h"]), rel=1e-12
        )

    def test_an_unknown_norm_is_refused(self):
        with pytest.raises(ValueError, match="hessian_norm"):
            hessian_loss(hessian_norm="nonzero")

    def test_every_row_is_the_full_hessian_error(self):
        model = pseudo_head(build().train(), 1000)
        coord, atype, box, label = self.labelled(model)
        out = model(coord, atype, box=box)
        value, _ = hessian_loss(hessian_rows=1000).call(1e-3, 9, out, label)
        full = model.hessian(coord, atype, box)
        expected = float(((full - label["hessian"].reshape(2, 27, 27)) ** 2).mean())
        assert float(value) == pytest.approx(expected, rel=1e-10)

    def test_an_evaluation_only_measures(self):
        """In evaluation the loss is the same, and no weight gets a gradient
        from it."""
        model = pseudo_head(build().train(), 4)
        model.hessian_row_seed = 3
        loss = hessian_loss(hessian_rows=4)
        coord, atype, box, label = self.labelled(model)
        model.eval()
        index = model(coord, atype, box=box)["hessian_rows"].rows
        value, _ = loss.call(1e-3, 9, model(coord, atype, box=box), label)
        assert all(p.grad is None for p in model.parameters())
        rows = model.hessian(coord, atype, box, rows=index)
        target = label["hessian"].reshape(2, 27, 27)[:, index]
        assert float(value) == pytest.approx(
            float(((rows - target) ** 2).mean()), rel=1e-12
        )

    def test_a_frame_without_the_label_adds_nothing(self):
        model = pseudo_head(build().train(), 2)
        coord, atype, box, label = self.labelled(model, found=0.0)
        value, _ = hessian_loss().call(1e-3, 9, model(coord, atype, box=box), label)
        assert float(value) == 0.0

    def test_it_round_trips(self):
        again = LongRangeEnergyLoss.deserialize(
            hessian_loss(hessian_rows=7).serialize()
        )
        assert again.hessian_rows == 7 and again.has_h
        assert again.hessian_row_seed is None
        seeded = hessian_loss(hessian_row_seed=3).serialize()
        assert LongRangeEnergyLoss.deserialize(seeded).hessian_row_seed == 3
        assert again.hessian_norm == "element"
        by_row = hessian_loss(hessian_norm="row").serialize()
        assert LongRangeEnergyLoss.deserialize(by_row).hessian_norm == "row"


# --------------------------------------------------------------------------
# A training step takes the rows one pass at a time.
# --------------------------------------------------------------------------


def joint_loss(loss, learning_rate, natoms, out, label):
    """``loss.call`` as one backward over every row takes it: the other terms
    by the loss itself, and the Hessian term on all rows at once, every
    pass's graph alive until the backward."""
    assert loss.start_pref_h == loss.limit_pref_h
    plain = copy.copy(loss)
    plain.has_h = False
    value, more = plain.call(learning_rate, natoms, out, label)
    passes = out["hessian_rows"]
    nf, n = passes.shape
    target = label["hessian"].reshape(nf, n, n)[:, passes.rows]
    error = passes.all(create_graph=True) - target
    l2, l1 = (error * error).mean(), error.abs().mean()
    absolute = loss.loss_func == "mae"
    per_row = n if loss.hessian_norm == "row" else 1
    value = value + loss.limit_pref_h * per_row * (l1 if absolute else l2)
    more["rmse_h"] = l2.sqrt()
    if absolute:
        more["mae_h"] = l1
    more["rmse"] = value.sqrt()
    return value, more


class TestByPass:
    @staticmethod
    def labelled(model, nf=2):
        """``TestLoss.labelled``, with energies and forces supervised too."""
        coord, atype, box, label = TestLoss.labelled(model, nf=nf)
        label["energy"] = label["energy"] - 0.3
        label["force"] = torch.rand_like(label["force"]) - 0.5
        label["find_energy"] = label["find_force"] = 1.0
        return coord, atype, box, label

    @staticmethod
    def step(model, loss, system, by_pass):
        """One training step: its loss, what it reports, and the gradient
        every weight receives."""
        coord, atype, box, label = system
        model.zero_grad(set_to_none=True)
        out = model(coord, atype, box=box)
        call = loss.call if by_pass else functools.partial(joint_loss, loss)
        value, more = call(1e-3, atype.shape[1], out, label)
        value.backward()
        grads = {
            name: p.grad.clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        return float(value), {k: float(v) for k, v in more.items()}, grads

    def assert_joint_step(self, monkeypatch, model, atoms_per_pass, settings):
        """The loss, the reported errors and every weight's gradient of a step
        pass by pass are the joint step's, to round-off."""
        monkeypatch.setattr(hessian_module, "ATOMS_PER_PASS", atoms_per_pass)
        model = pseudo_head(model.train(), 4)
        model.hessian_row_seed = 3  # the same rows in both steps
        system = self.labelled(model)
        prefs = {"start_pref_e": 0.5, "limit_pref_e": 0.5}
        prefs |= {"start_pref_f": 2.0, "limit_pref_f": 2.0}
        loss = hessian_loss(hessian_rows=4, **prefs, **settings)
        value, more, grads = self.step(model, loss, system, by_pass=True)
        value_j, more_j, grads_j = self.step(model, loss, system, by_pass=False)
        assert value == pytest.approx(value_j, rel=1e-12)
        assert more.keys() == more_j.keys()
        for key in more:
            assert more[key] == pytest.approx(more_j[key], rel=1e-12), key
        assert grads.keys() == grads_j.keys()
        # Some gradients are zero but for round-off (an output bias moves no
        # Hessian): measure against the largest.
        scale = max(float(g.abs().max()) for g in grads_j.values())
        for name, grad in grads.items():
            torch.testing.assert_close(
                grad, grads_j[name], rtol=1e-9, atol=1e-13 * scale, msg=name
            )

    @pytest.mark.parametrize("atoms_per_pass", [1024, 36, 18], ids=["1", "2", "4"])
    @pytest.mark.parametrize(
        "settings",
        [{}, {"hessian_norm": "row"}, {"loss_func": "mae"}],
        ids=["element", "row", "mae"],
    )
    def test_it_is_the_joint_step(self, monkeypatch, atoms_per_pass, settings):
        """Two frames with long range, four rows in one, two or four passes."""
        self.assert_joint_step(monkeypatch, build(), atoms_per_pass, settings)

    @pytest.mark.parametrize("atoms_per_pass", [1024, 36], ids=["1", "2"])
    def test_induced_dipoles_too(self, monkeypatch, atoms_per_pass):
        model = build_induced("dpa4c", 1, anisotropic=True)
        self.assert_joint_step(monkeypatch, model, atoms_per_pass, {})

    @pytest.mark.parametrize("atoms_per_pass", [1024, 36], ids=["1", "2"])
    def test_dpa4_too(self, monkeypatch, atoms_per_pass):
        """DPA4, whose forward defers its descriptor backward: the trainer's
        backward still runs after the passes freed their graph."""
        descriptor = {**copy.deepcopy(DPA4_DESCRIPTOR), "n_blocks": 2}
        model = build(descriptor=descriptor)
        self.assert_joint_step(monkeypatch, model, atoms_per_pass, {})

    def test_each_pass_is_released_before_the_next(self, monkeypatch):
        """A sentinel rides in each pass's graph, held by an identity node:
        when a pass begins, every earlier one's must be gone, and all are
        gone after the step."""

        class Sentinel:
            pass

        class Carry(torch.autograd.Function):
            @staticmethod
            def forward(ctx, rows, sentinel):
                ctx.sentinel = sentinel
                return rows.clone()

            @staticmethod
            def backward(ctx, grad):
                return grad, None

        alive = []
        take = RowPasses.take

        def carried(self, p, create_graph=False):
            assert all(ref() is None for ref in alive), f"pass {p}: one is alive"
            sentinel = Sentinel()
            alive.append(weakref.ref(sentinel))
            return Carry.apply(take(self, p, create_graph), sentinel)

        model = pseudo_head(build().train(), 4)
        coord, atype, box, label = TestLoss.labelled(model)
        monkeypatch.setattr(RowPasses, "take", carried)
        monkeypatch.setattr(hessian_module, "ATOMS_PER_PASS", 18)
        out = model(coord, atype, box=box)
        hessian_loss(hessian_rows=4).call(1e-3, 9, out, label)
        assert len(alive) == 4
        assert all(ref() is None for ref in alive)

    def test_the_peak_does_not_grow_with_the_rows(self, monkeypatch):
        """One row per pass: eight rows peak where two do, where the joint
        step's peak grows with them. (Two, not one: every pass but the last
        keeps the first derivative through its backward.)"""
        monkeypatch.setattr(hessian_module, "ATOMS_PER_PASS", 1)
        model = pseudo_head(build().train(), 1)
        coord, atype, box = frame(n_mol=16, box=12.0)
        label = {"find_energy": 0.0, "find_force": 0.0, "find_hessian": 1.0}
        label["energy"] = torch.zeros(1, 1, dtype=DT, device=DEVICE)
        label["force"] = torch.zeros(1, 48, 3, dtype=DT, device=DEVICE)
        label["hessian"] = torch.zeros(1, 144 * 144, dtype=DT, device=DEVICE)

        def peak(rows, by_pass):
            model.hessian_rows = rows
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = model(coord, atype, box=box)
            loss = hessian_loss(hessian_rows=rows)
            call = loss.call if by_pass else functools.partial(joint_loss, loss)
            value, _ = call(1e-3, 48, out, label)
            value.backward()
            del out, value
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - base

        peak(2, by_pass=True)  # the first step's one-time allocations
        two = peak(2, by_pass=True)
        assert peak(8, by_pass=True) < 1.05 * two
        assert peak(8, by_pass=False) > 2.0 * two


@pytest.mark.parametrize(
    "long_range", [True, False], ids=["long-range", "short-range"]
)
def test_a_hessian_pseudo_head_trains_through_the_cli(tmp_path, long_range):
    """``dp train`` with the model's own branch on plain data and a ``same_as``
    pseudo-head on frames that carry a teacher's Hessian: the Hessian term
    is reported for the pseudo-head, and the run restarts. The model may be
    short-range only."""
    from .test_curriculum import dp_train, write_dataset

    plain = write_dataset(tmp_path / "plain")
    labelled = write_dataset(tmp_path / "hess")
    teacher = roughened(get_model(config())).to("cpu").eval()
    coord = np.load(labelled / "set.000/coord.npy")
    atype = torch.tensor([list(map(int, (labelled / "type.raw").read_text().split()))])
    box = torch.eye(3, dtype=DT).unsqueeze(0) * 8.0
    hessians = [
        teacher.hessian(torch.tensor(c, dtype=DT).reshape(1, -1, 3), atype, box)
        .detach()
        .reshape(-1)
        .numpy()
        for c in coord
    ]
    np.save(labelled / "set.000/hessian.npy", np.stack(hessians))

    descriptor = {**copy.deepcopy(DESCRIPTOR), "precision": "float64"}
    main = config(descriptor=descriptor, long_range=long_range)
    main["type_map"] = "tm"
    main["descriptor"] = "des"
    ener = {"type": "ener_lr", "start_pref_e": 1.0, "limit_pref_e": 1.0}
    cfg = {
        "model": {
            "shared_dict": {"tm": ["O", "H"], "des": descriptor},
            "model_dict": {"main": main, "hess": {"same_as": "main"}},
        },
        "learning_rate": {"start_lr": 1e-4, "stop_lr": 1e-5, "decay_steps": 1},
        "loss_dict": {
            "main": dict(ener),
            "hess": {
                **ener,
                "start_pref_h": 1.0,
                "limit_pref_h": 1.0,
                "hessian_rows": 3,
                # Seeded rows for one of the two cases, global for the other.
                **({} if long_range else {"hessian_row_seed": 11}),
            },
        },
        "training": {
            "model_prob": {"main": 0.5, "hess": 0.5},
            "data_dict": {
                key: {"training_data": {"systems": [str(path)], "batch_size": 1}}
                for key, path in (("main", plain), ("hess", labelled))
            },
            "numb_steps": 4,
            "disp_freq": 1,
            "save_freq": 2,
            "seed": 1,
        },
    }
    inp = tmp_path / "input.json"
    inp.write_text(json.dumps(cfg))
    dp_train(str(inp), cwd=tmp_path)
    header = (tmp_path / "lcurve.out").read_text().splitlines()[0]
    assert "rmse_h" in header
    cfg["training"]["numb_steps"] = 6
    inp.write_text(json.dumps(cfg))
    dp_train(str(inp), "--restart", str(tmp_path / "model.ckpt.pt"), cwd=tmp_path)
