# SPDX-License-Identifier: MIT
"""Induced dipoles: every atom's linear response to the long-range field.

What is pinned:
- **The field** is ``-dE/d(mu)`` of the long-range energy, for the 3D sum, a
  slab and a frame with no cell, with and without dipoles and quadrupoles.
- **The model** reports ``alpha_i E_i`` and adds ``-1/2 E_i . alpha_i E_i``
  to the long-range energy; forces and virial are that energy's gradient.
- **The induced dipoles are vectors**: they turn with the frame and the
  energy stays.
- **The Born tensor** gains the derivative of their sum, which sums to zero
  over the atoms.
- **The MD engine is the serial model**: energy, forces, virial, induced
  dipoles and Born tensors, on any number of partitions, with one merged
  backward or separate ones.
- **The plumbing**: the weights receive a gradient, serialization restores
  the head, and what is not supported is refused.
"""

import copy

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.lr.induced import induced_dipoles, long_range_field
from deepmd_lr.lr.multipole import IsolatedMultipoleEnergy, MultipoleLongRangeEnergy

from .test_dpa4 import DESCRIPTOR, derivative, roughened
from .test_joint_model import DESCRIPTOR as DPA4C_DESCRIPTOR
from .test_joint_model import DT, FITTING, frame

HEAD = {
    "neuron": [16, 16],
    "activation_function": "silu",
    "precision": "float64",
    "seed": 5,
}
RECIPROCAL = {"method": "ewald", "alpha": 0.4, "k_cutoff": 5.0}
DESCRIPTORS = {"dpa4": DESCRIPTOR, "dpa4c": DPA4C_DESCRIPTOR}


def config(descriptor: str = "dpa4c", multipole: int = 0, **induced) -> dict:
    long_range = {
        "charge_net": {**HEAD, "seed": 7},
        # A scale that makes the induced energy as large as the rest.
        "induced_dipole": {**HEAD, "seed": 9, "alpha_scale": 0.5, **induced},
        "reciprocal": copy.deepcopy(RECIPROCAL),
    }
    if multipole:
        long_range["multipole_net"] = {**HEAD, "lmax": multipole}
    return {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": copy.deepcopy(DESCRIPTORS[descriptor]),
        "fitting_net": copy.deepcopy(FITTING),
        "long_range": long_range,
    }


def build(descriptor: str = "dpa4c", multipole: int = 0, **induced):
    return roughened(get_model(config(descriptor, multipole, **induced)))


CASES = [
    ("dpa4c", 0, False),
    ("dpa4c", 2, True),
    ("dpa4", 0, True),
    ("dpa4", 1, False),
]


@pytest.fixture(
    params=CASES, ids=lambda c: f"{c[0]}-l{c[1]}-{'aniso' if c[2] else 'iso'}"
)
def model(request):
    descriptor, multipole, anisotropic = request.param
    return build(descriptor, multipole, anisotropic=anisotropic)


def rotation(seed: int = 4) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return torch.tensor(q, dtype=DT, device=DEVICE)


def moments(n: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    cell = np.array([[9.5, 0.0, 0.0], [1.2, 10.1, 0.0], [-0.8, 0.9, 11.0]])
    tensor = lambda a: torch.tensor(a, dtype=DT, device=DEVICE)[None]  # noqa: E731
    charge = rng.normal(0.0, 0.4, n)
    quadrupole = rng.normal(0.0, 0.1, (n, 3, 3))
    quadrupole = 0.5 * (quadrupole + quadrupole.transpose(0, 2, 1))
    quadrupole -= np.trace(quadrupole, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    return {
        "coord": tensor(rng.random((n, 3)) @ cell),
        "charge": tensor(charge - charge.mean()),
        "box": tensor(cell).reshape(1, 9),
        "dipole": tensor(rng.normal(0.0, 0.15, (n, 3))),
        "quadrupole": tensor(quadrupole),
    }


TERMS = {
    "3d": lambda: MultipoleLongRangeEnergy(**RECIPROCAL),
    "slab": lambda: MultipoleLongRangeEnergy(
        **RECIPROCAL, slab_correction=True, pbc=[True, True, False]
    ),
    "isolated": lambda: IsolatedMultipoleEnergy(alpha=0.4),
}


class TestField:
    @pytest.mark.parametrize("boundary", list(TERMS))
    @pytest.mark.parametrize("lmax", [0, 1, 2])
    def test_it_is_the_energy_s_slope_in_the_dipoles(self, boundary, lmax):
        term = TERMS[boundary]().to(DEVICE)
        m = moments()
        box = None if boundary == "isolated" else m["box"]
        dipole = (m["dipole"] if lmax else torch.zeros_like(m["dipole"])).clone()
        dipole.requires_grad_(True)
        extra = {"quadrupole": m["quadrupole"]} if lmax == 2 else {}
        energy = term(m["coord"], m["charge"], box, dipole=dipole, **extra).sum()
        (slope,) = torch.autograd.grad(energy, dipole)
        given = {"dipole": dipole, **extra} if lmax else {}
        field = long_range_field(term, m["coord"], m["charge"], box, **given)
        assert field.shape == dipole.shape
        assert float(field.abs().max()) > 1e-2
        assert torch.allclose(field, -slope, atol=1e-8)

    def test_it_differentiates_three_times(self):
        """A Born loss on induced dipoles takes the field's third derivative."""
        term = TERMS["3d"]().to(DEVICE)
        m = moments()
        coord = m["coord"].clone().requires_grad_(True)
        charge = m["charge"].clone().requires_grad_(True)
        field = long_range_field(term, coord, charge, m["box"], dipole=m["dipole"])
        alpha = torch.full_like(charge, 0.02)
        (first,) = torch.autograd.grad(
            induced_dipoles(field, alpha)[1].sum(), coord, create_graph=True
        )
        (second,) = torch.autograd.grad((first**2).sum(), coord, create_graph=True)
        (third,) = torch.autograd.grad(second.sum(), charge)
        assert torch.isfinite(third).all() and float(third.abs().max()) > 0

    def test_a_cell_too_large_for_the_explicit_sum_is_refused(self, monkeypatch):
        monkeypatch.setattr("deepmd_lr.lr.induced.MAX_FIELD_ELEMENTS", 100)
        m = moments()
        with pytest.raises(ValueError, match="cells of training size"):
            long_range_field(TERMS["3d"](), m["coord"], m["charge"], m["box"])


class TestResponse:
    def test_an_isotropic_and_a_tensor_polarizability(self):
        field = torch.tensor([[1.0, 2.0, -1.0]], dtype=DT)
        induced, energy = induced_dipoles(field, torch.tensor([0.5], dtype=DT))
        assert torch.allclose(induced, 0.5 * field)
        assert torch.allclose(energy, torch.tensor([-1.5], dtype=DT))
        alpha = torch.diag(torch.tensor([1.0, 0.0, 2.0], dtype=DT))[None]
        induced, energy = induced_dipoles(field, alpha)
        assert torch.allclose(induced, torch.tensor([[1.0, 0.0, -2.0]], dtype=DT))
        assert torch.allclose(energy, torch.tensor([-1.5], dtype=DT))

    def test_another_shape_is_refused(self):
        with pytest.raises(ValueError, match="polarizability must have shape"):
            induced_dipoles(torch.zeros(4, 3), torch.zeros(4, 3))


class TestModel:
    def test_it_reports_the_response_and_its_energy(self, model):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        out = model(coord, atype, box=cell)
        alpha, field, induced = (
            out["polarizability"],
            out["field"],
            out["induced_dipole"],
        )
        n = atype.shape[1]
        anisotropic = model.induced_fitting.anisotropic
        assert alpha.shape == ((1, n, 3, 3) if anisotropic else (1, n))
        assert field.shape == induced.shape == (1, n, 3)
        if anisotropic:
            assert torch.allclose(alpha, alpha.transpose(-1, -2), atol=1e-12)
            want = torch.einsum("fiab,fib->fia", alpha, field)
        else:
            want = alpha[..., None] * field
        assert float(induced.abs().max()) > 1e-4
        assert torch.allclose(induced, want, atol=1e-12)

        head, model.induced_fitting = model.induced_fitting, None
        try:
            plain = model(coord, atype, box=cell)
        finally:
            model.induced_fitting = head
        added = out["energy_long_range"] - plain["energy_long_range"]
        assert torch.allclose(
            added.reshape(()), -0.5 * (field * induced).sum(), atol=1e-10
        )
        assert torch.allclose(out["charge"], plain["charge"], atol=1e-12)

    def test_the_induced_dipoles_turn_with_the_frame(self, model):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        turn = rotation()
        out = model(coord, atype, box=cell)
        turned = model(coord @ turn, atype, box=cell @ turn)
        assert torch.allclose(turned["energy"], out["energy"], atol=1e-9)
        assert torch.allclose(
            turned["induced_dipole"], out["induced_dipole"] @ turn, atol=1e-9
        )

    def test_the_force_is_the_energy_s_gradient(self, model):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        force = model(coord, atype, box=cell)["force"]
        for atom, axis in ((0, 0), (4, 1), (11, 2)):

            def energy(h, atom=atom, axis=axis):
                moved = coord.clone()
                moved[0, atom, axis] += h
                return float(model(moved, atype, box=cell)["energy"].detach())

            assert float(force[0, atom, axis]) == pytest.approx(
                -derivative(energy), abs=2e-7
            )

    def test_the_virial_is_the_energy_s_strain_derivative(self, model):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        virial = model(coord, atype, box=cell)["virial"].reshape(3, 3)
        assert torch.allclose(virial, virial.T, atol=1e-10)
        for a, b in ((0, 0), (0, 1), (1, 2)):

            def energy(h, a=a, b=b):
                strain = torch.eye(3, dtype=DT, device=DEVICE)
                strain[a, b] += h / 2
                strain[b, a] += h / 2
                out = model(coord @ strain, atype, box=cell @ strain)
                return float(out["energy"].detach())

            assert float(virial[a, b]) == pytest.approx(-derivative(energy), abs=2e-6)

    def test_a_frame_with_no_cell(self):
        model = build("dpa4c", 1, anisotropic=True)
        model.set_long_range({"method": "isolated"})
        coord, atype, _ = frame(n_mol=4, box=8.0)
        out = model(coord, atype, box=None)
        assert float(out["induced_dipole"].abs().max()) > 1e-4

        def energy(h):
            moved = coord.clone()
            moved[0, 3, 2] += h
            return float(model(moved, atype, box=None)["energy"].detach())

        assert float(out["force"][0, 3, 2]) == pytest.approx(
            -derivative(energy), abs=2e-7
        )


class TestBorn:
    def test_the_tensor_gains_the_derivative_of_the_induced_dipoles(self, model):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        model.compute_born = True
        with_induced = model(coord, atype, box=cell)["born_charge"]
        head, model.induced_fitting = model.induced_fitting, None
        try:
            without = model(coord, atype, box=cell)["born_charge"]
        finally:
            model.induced_fitting = head
        added = with_induced - without
        assert float(added.abs().max()) > 1e-4
        # The acoustic sum rule: moving every atom together induces nothing.
        assert float(added.sum(dim=1).abs().max()) < 1e-9
        for atom, axis in ((1, 0), (9, 2)):

            def total(h, atom=atom, axis=axis):
                moved = coord.clone()
                moved[0, atom, axis] += h
                return model(moved, atype, box=cell)["induced_dipole"][0].sum(dim=0)

            slope = (
                8 * (total(5e-4) - total(-5e-4)) - (total(1e-3) - total(-1e-3))
            ) / (12 * 5e-4)
            assert torch.allclose(added[0, atom, :, axis], slope, atol=2e-7)

    def test_eps_inf_scales_it_with_the_rest(self):
        model = build("dpa4c", 0, anisotropic=False)
        coord, atype, cell = frame(n_mol=4, box=10.0)
        model.compute_born = True
        vacuum = model(coord, atype, box=cell)
        model.eps_inf = 1.8
        screened = model(coord, atype, box=cell)
        factor = 1.8**0.5
        for key in ("born_charge", "induced_dipole"):
            assert torch.allclose(screened[key], factor * vacuum[key], atol=1e-12)
        for key in ("polarizability", "field", "energy"):
            assert torch.allclose(screened[key], vacuum[key], atol=1e-12)


class TestPlumbing:
    def test_a_force_loss_reaches_the_head(self):
        model = build("dpa4c", 1, anisotropic=True).train()
        coord, atype, cell = frame(n_mol=4, box=10.0)
        model.zero_grad()
        (model(coord, atype, box=cell)["force"] ** 2).sum().backward()
        grads = [p.grad for p in model.induced_fitting.parameters() if p.requires_grad]
        assert grads and all(g is not None for g in grads)
        assert max(float(g.abs().max()) for g in grads) > 0

    def test_a_born_loss_reaches_the_head(self):
        model = build("dpa4c", 0, anisotropic=False).train()
        model.compute_born = True
        coord, atype, cell = frame(n_mol=4, box=10.0)
        model.zero_grad()
        (model(coord, atype, box=cell)["born_charge"] ** 2).sum().backward()
        grads = [p.grad for p in model.induced_fitting.parameters() if p.requires_grad]
        assert max(float(g.abs().max()) for g in grads if g is not None) > 0

    @pytest.mark.parametrize("anisotropic", [False, True])
    def test_it_round_trips_through_serialization(self, anisotropic):
        model = build("dpa4c", 1, anisotropic=anisotropic, positive=True)
        coord, atype, cell = frame(n_mol=4, box=10.0)
        data = model.serialize()
        block = data["long_range"]["induced_dipole"]
        assert block["anisotropic"] is anisotropic and block["positive"] is True
        again = BaseModel.deserialize(copy.deepcopy(data)).to(DEVICE).eval()
        assert again.has_induced
        want, got = model(coord, atype, box=cell), again(coord, atype, box=cell)
        for key in ("energy", "force", "induced_dipole", "polarizability"):
            assert torch.allclose(got[key], want[key], atol=1e-10)

    def test_positive_gives_an_energy_that_cannot_be_positive(self):
        for anisotropic in (False, True):
            model = build("dpa4c", 0, anisotropic=anisotropic, positive=True)
            coord, atype, cell = frame(n_mol=6, box=10.0)
            out = model(coord, atype, box=cell)
            per_atom = -0.5 * (out["field"] * out["induced_dipole"]).sum(-1)
            assert float(per_atom.max()) <= 1e-14

    def test_an_anisotropic_head_needs_degree_two(self):
        cfg = config("dpa4", 0, anisotropic=True)
        cfg["descriptor"]["lmax"] = 1
        with pytest.raises(ValueError, match="degree"):
            get_model(cfg)

    def test_the_schema_knows_the_block(self):
        from deepmd.utils.argcheck import normalize

        cfg = {
            "model": config("dpa4c", 0),
            "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-5},
            "loss": {"type": "ener_lr"},
            "training": {
                "training_data": {"systems": ["x"], "batch_size": 1},
                "numb_steps": 1,
            },
        }
        del cfg["model"]["long_range"]["induced_dipole"]["alpha_scale"]
        block = normalize(cfg)["model"]["long_range"]["induced_dipole"]
        assert block["anisotropic"] is True
        assert block["alpha_scale"] == 0.01
        assert block["positive"] is False

    def test_hessians_are_refused(self):
        model = build("dpa4c", 0, anisotropic=False)
        coord, atype, cell = frame(n_mol=2, box=10.0)
        with pytest.raises(NotImplementedError, match="induced dipoles"):
            model.hessian(coord, atype, cell)


def test_training_through_the_cli(tmp_path):
    """`dp train` on a model with induced dipoles: the schema takes the block,
    the head trains, and a restart loads it."""
    import json

    from .test_curriculum import changed, dp_train, write_dataset

    data = write_dataset(tmp_path)
    model = config("dpa4c", 1, anisotropic=True)
    cfg = {
        "model": model,
        "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-4, "decay_steps": 1},
        "loss": {
            "type": "ener",
            "start_pref_e": 1.0,
            "limit_pref_e": 1.0,
            "start_pref_f": 1.0,
            "limit_pref_f": 1.0,
        },
        "training": {
            "training_data": {"systems": [str(data)], "batch_size": 1},
            "numb_steps": 2,
            "save_freq": 1,
            "disp_freq": 1,
            "seed": 1,
        },
    }
    (tmp_path / "input.json").write_text(json.dumps(cfg))

    def weights(step: int) -> dict:
        path = tmp_path / f"model.ckpt-{step}.pt"
        return torch.load(path, map_location="cpu", weights_only=False)["model"]

    dp_train("input.json", cwd=tmp_path)
    first, second = weights(1), weights(2)
    moved = {key for key in changed(first, second) if "induced_fitting" in key}
    assert moved
    cfg["training"]["numb_steps"] = 3
    (tmp_path / "input.json").write_text(json.dumps(cfg))
    dp_train("input.json", "--restart", "model.ckpt-2.pt", cwd=tmp_path)
    assert (tmp_path / "model.ckpt-3.pt").exists()


class TestEngine:
    @pytest.mark.parametrize(
        "case",
        [c for c in CASES if c[0] == "dpa4c"],
        ids=lambda c: f"l{c[1]}-{'aniso' if c[2] else 'iso'}",
    )
    def test_partitions_are_the_serial_model(self, case):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = build(case[0], case[1], anisotropic=case[2])
        system = frame(n_mol=16, box=14.0)
        coord, atype, cell = (t[0].detach().cpu().numpy() for t in system)
        model.compute_born = True
        serial = model(*system[:2], box=system[2])
        model.compute_born = False
        # The model's own explicit sum, on the term that takes dipoles: the
        # field is then the serial model's, number for number.
        term = model.long_range_energy_for(cell, [True] * 3, multipoles=True)
        keys = ["force", "virial", "induced_dipole", "polarizability", "field"]
        for n in (1, 2, 4):
            for merged in (False, True):
                out = to_numpy(
                    evaluate_partitioned(
                        model, coord, atype, cell, n_partitions=n,
                        devices=[DEVICE] * n, compute_virial=True,
                        compute_born=True, merge_backward=merged,
                        long_range_energy=term,
                    )
                )  # fmt: skip
                assert out["energy"] == pytest.approx(float(serial["energy"]), abs=1e-8)
                for key in [*keys, "born_charge"]:
                    reference = serial[key].detach().cpu().numpy()
                    reference = reference.reshape(out[key].shape)
                    assert np.abs(out[key] - reference).max() < 1e-8, (n, merged, key)

    def test_a_term_without_dipoles_is_refused(self):
        from deepmd_lr.nvalchemi import evaluate_partitioned

        model = build("dpa4c", 0, anisotropic=False)
        coord, atype, cell = (t[0].cpu().numpy() for t in frame(n_mol=2, box=10.0))
        with pytest.raises(ValueError, match="multipoles=True"):
            evaluate_partitioned(model, coord, atype, cell)

    def test_the_evaluator_runs_it_on_the_mesh(self):
        from deepmd_lr.nvalchemi import DistributedEvaluator

        model = build("dpa4c", 2, anisotropic=True)
        model.set_long_range(
            {"method": "pme", "alpha": 0.4, "mesh_dimensions": [24] * 3}
        )
        coord, atype, cell = frame(n_mol=16, box=14.0)
        serial = model(coord, atype, box=cell)
        evaluator = DistributedEvaluator(
            model, atype[0].cpu().numpy(), cell[0].cpu().numpy(),
            devices=[DEVICE], memory_headroom=None,
        )  # fmt: skip
        energy, force = evaluator(coord[0])
        # The serial field is the explicit sum, the engine's the mesh's.
        assert energy == pytest.approx(float(serial["energy"]), abs=1e-4)
        assert float((force - serial["force"][0].detach()).abs().max()) < 1e-4
        induced = torch.as_tensor(evaluator.results["induced_dipole"], device=DEVICE)
        assert float((induced - serial["induced_dipole"][0]).abs().max()) < 1e-5
