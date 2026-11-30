# SPDX-License-Identifier: MIT
"""A learned softness shares out the total-charge deficit.

What is pinned:
- **The projection**: equal softness is the uniform projection, the total is
  exact, only ratios matter, and a soft atom takes the deficit.
- **The model**: a new head changes nothing; a charged frame's extra charge
  goes to the atoms in proportion to their softness; forces and virial are
  the energy's gradient; training reaches the head; it round-trips.
- **Sharing**: one softness head per `same_as` / `charge_same_as` group.
- **The engine**: partitions, the merged backward, the Born tensor and a
  short-contact envelope agree with the serial model.
"""

import copy

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.utils.argcheck import normalize

from deepmd_lr.fitting.charge import (
    equilibration_delta,
    project_to_total_charge,
    projection_shift,
)
from deepmd_lr.fitting.softness import SOFTNESS_FLOOR, softness_from_output

from .test_charge_same_as import (
    HEADS,
    normalized,
    two_theory_config,
)
from .test_charge_same_as import (
    build as build_group,
)
from .test_dpa4 import DESCRIPTOR as DPA4_DESCRIPTOR
from .test_dpa4 import derivative, evaluate, roughened
from .test_joint_model import DESCRIPTOR, DT, FITTING, frame

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs on GPU")

SOFT = {
    "neuron": [16, 16],
    "activation_function": "silu",
    "precision": "float64",
    "seed": 9,
}
CHARGE = {**SOFT, "seed": 7}
RECIPROCAL = {"method": "ewald", "alpha": 0.4, "k_cutoff": 5.0}


def config(softness: bool = True, dpa4: bool = False, multipole: int = 0) -> dict:
    descriptor = copy.deepcopy(DESCRIPTOR)
    if dpa4:
        descriptor = {**copy.deepcopy(DPA4_DESCRIPTOR), "n_blocks": 1}
    cfg = {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": copy.deepcopy(FITTING),
        "long_range": {
            "charge_net": copy.deepcopy(CHARGE),
            "reciprocal": copy.deepcopy(RECIPROCAL),
        },
    }
    if softness:
        cfg["long_range"]["softness_net"] = copy.deepcopy(SOFT)
    if multipole:
        cfg["long_range"]["multipole_net"] = {**SOFT, "seed": 5, "lmax": multipole}
    return cfg


def build(**kwargs):
    """A model whose softness differs from atom to atom."""
    return roughened(get_model(config(**kwargs)))


def charged(q: float) -> torch.Tensor:
    return torch.tensor([[q, 1.0]], dtype=DT, device=DEVICE)


# --------------------------------------------------------------------------
# The projection on its own.
# --------------------------------------------------------------------------


def projection_inputs(seed: int = 0, nloc: int = 7):
    """Three frames: neutral, +1 and -2, the last with two padding atoms."""
    rng = np.random.default_rng(seed)
    raw = torch.tensor(rng.normal(size=(3, nloc)), dtype=DT)
    softness = torch.tensor(rng.uniform(0.2, 3.0, size=(3, nloc)), dtype=DT)
    total = torch.tensor([0.0, 1.0, -2.0], dtype=DT)
    mask = torch.ones(3, nloc, dtype=torch.bool)
    mask[2, -2:] = False
    return raw, softness, total, mask


class TestProjection:
    def test_equal_softness_is_the_uniform_projection(self):
        raw, _, total, mask = projection_inputs()
        uniform = project_to_total_charge(raw, total, mask=mask)
        for level in (1.0, 0.3, 17.0):
            equal = torch.full_like(raw, level)
            shared = project_to_total_charge(raw, total, mask=mask, softness=equal)
            torch.testing.assert_close(shared, uniform, atol=1e-14, rtol=0)

    def test_the_total_is_exact_and_padding_takes_nothing(self):
        raw, softness, total, mask = projection_inputs()
        q = project_to_total_charge(raw, total, mask=mask, softness=softness)
        torch.testing.assert_close(q.sum(-1), total, atol=1e-13, rtol=0)
        assert float(q[~mask].abs().max()) == 0.0

    def test_an_envelope_weight_still_carries_the_total(self):
        raw, softness, total, _ = projection_inputs()
        weight = torch.rand(
            raw.shape, dtype=DT, generator=torch.Generator().manual_seed(1)
        )
        q = project_to_total_charge(raw, total, mask=weight, softness=softness)
        torch.testing.assert_close(q.sum(-1), total, atol=1e-13, rtol=0)

    def test_only_ratios_matter(self):
        raw, softness, total, mask = projection_inputs()
        a = project_to_total_charge(raw, total, mask=mask, softness=softness)
        b = project_to_total_charge(raw, total, mask=mask, softness=7.5 * softness)
        torch.testing.assert_close(a, b, atol=1e-14, rtol=0)

    def test_each_atom_receives_its_softness_times_delta(self):
        raw, softness, total, mask = projection_inputs()
        weight = mask.to(DT)
        q = project_to_total_charge(raw, total, mask=mask, softness=softness)
        delta = equilibration_delta(q, raw, weight, softness)
        expected = weight * (raw + softness * delta[:, None])
        torch.testing.assert_close(q, expected, atol=1e-14, rtol=0)
        # The loss's quantity is unchanged: the deficit per atom.
        deficit = (total - (raw * weight).sum(-1)) / weight.sum(-1)
        torch.testing.assert_close(
            projection_shift(q, raw, weight), deficit, atol=1e-14, rtol=0
        )

    def test_a_soft_atom_takes_the_deficit(self):
        raw = torch.zeros(1, 5, dtype=DT)
        softness = torch.tensor([[100.0, 1.0, 1.0, 1.0, 1.0]], dtype=DT)
        q = project_to_total_charge(raw, 1.0, softness=softness)
        assert float(q[0, 0]) == pytest.approx(100 / 104)
        assert float(q[0, 1:].sum()) == pytest.approx(4 / 104)

    def test_it_is_differentiable(self):
        raw, softness, total, mask = projection_inputs(nloc=4)
        raw.requires_grad_(True)
        softness.requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda r, s: project_to_total_charge(r, total, mask=mask, softness=s),
            (raw, softness),
        )

    def test_the_output_is_positive_and_one_at_zero(self):
        out = torch.tensor([-200.0, -5.0, 0.0, 3.0], dtype=DT)
        s = softness_from_output(out)
        assert float(s[2]) == pytest.approx(1.0, abs=1e-15)
        assert float(s.min()) >= SOFTNESS_FLOOR
        assert torch.all(s[1:] > s[:-1])


# --------------------------------------------------------------------------
# The model.
# --------------------------------------------------------------------------


@CUDA
class TestModel:
    def test_a_new_head_changes_nothing(self):
        coord, atype, cell = frame(n_mol=6, box=10.0)
        plain = get_model(config(softness=False)).eval()
        soft = get_model(config()).eval()
        a, b = evaluate(plain, coord, atype, cell), evaluate(soft, coord, atype, cell)
        for key in ("energy", "force", "virial", "charge"):
            torch.testing.assert_close(a[key], b[key], atol=1e-13, rtol=0)
        torch.testing.assert_close(
            b["softness"], torch.ones_like(b["softness"]), atol=1e-15, rtol=0
        )
        assert "softness" not in a

    def test_a_charged_frame_shares_its_charge_by_softness(self):
        """The descriptor here does not see the frame's charge, so the raw
        charges are the same with and without it: the difference is the
        extra charge, and it lands on each atom in proportion to softness."""
        model = build()
        coord, atype, cell = frame(n_mol=6, box=10.0)
        neutral = model(coord, atype, box=cell)
        plus = model(coord, atype, box=cell, charge_spin=charged(1.0))
        assert float(plus["charge"].sum()) == pytest.approx(1.0, abs=1e-12)
        s = plus["softness"][0]
        assert float(s.max() - s.min()) > 1e-3  # a softness that varies
        extra = (plus["charge"] - neutral["charge"])[0]
        torch.testing.assert_close(extra, s / s.sum(), atol=1e-12, rtol=0)

    @pytest.mark.parametrize("q", [0.0, -1.0])
    def test_forces_and_virial_are_the_energy_gradient(self, q):
        model = build()
        coord, atype, cell = frame(n_mol=8, box=10.0)
        state = charged(q)
        out = model(coord, atype, box=cell, charge_spin=state)
        force = out["force"][0]
        for atom, axis in [(0, 0), (7, 1), (13, 2)]:

            def displaced(step, atom=atom, axis=axis):
                moved = coord.clone()
                moved[0, atom, axis] += step
                return float(model(moved, atype, box=cell, charge_spin=state)["energy"])

            assert -derivative(displaced) == pytest.approx(
                float(force[atom, axis]), abs=1e-7
            )

        def strained(step):
            scale = 1 + step
            moved = model(coord * scale, atype, box=cell * scale, charge_spin=state)
            return float(moved["energy"])

        trace = out["virial"].reshape(3, 3).diagonal().sum()
        assert -derivative(strained) == pytest.approx(float(trace), abs=1e-6)

    def test_a_training_step_reaches_the_head(self):
        model = build().train()
        coord, atype, cell = frame(n_mol=6, box=10.0)
        out = model(coord, atype, box=cell, charge_spin=charged(1.0))
        (out["energy"].sum() + out["force"].square().sum()).backward()
        grads = [p.grad for p in model.softness_fitting.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().max()) > 0 for g in grads)

    def test_it_round_trips_through_serialization(self):
        model = build()
        again = BaseModel.deserialize(model.serialize()).to(DEVICE).eval()
        assert again.has_softness
        coord, atype, cell = frame(n_mol=6, box=10.0)
        a = model(coord, atype, box=cell, charge_spin=charged(1.0))
        b = again(coord, atype, box=cell, charge_spin=charged(1.0))
        for key in ("energy", "force", "charge", "softness"):
            torch.testing.assert_close(a[key], b[key], atol=1e-12, rtol=0)

    def test_the_block_is_optional_and_normalizes(self):
        cfg = {
            "model": config(),
            "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-5},
            "loss": {"type": "ener"},
            "training": {
                "training_data": {"systems": ["x"], "batch_size": 1},
                "numb_steps": 1,
            },
        }
        block = normalize(cfg)["model"]["long_range"]["softness_net"]
        assert block["neuron"] == SOFT["neuron"]
        assert not get_model(config(softness=False)).has_softness


@CUDA
class TestBornTensor:
    @staticmethod
    def born(model, coord, atype, cell, **kwargs) -> torch.Tensor:
        model.compute_born = True
        try:
            return model(coord, atype, box=cell, **kwargs)["born_charge"][0]
        finally:
            model.compute_born = False

    def test_equal_softness_gives_the_tensor_without_it(self):
        coord, atype, cell = frame(n_mol=4, box=10.0)
        plain = get_model(config(softness=False)).eval()
        soft = get_model(config()).eval()
        torch.testing.assert_close(
            self.born(soft, coord, atype, cell),
            self.born(plain, coord, atype, cell),
            atol=1e-13,
            rtol=0,
        )

    @pytest.mark.parametrize("q", [0.0, 1.0])
    def test_the_sum_rule_is_the_total_charge(self, q):
        model = build()
        coord, atype, cell = frame(n_mol=4, box=10.0)
        total = self.born(model, coord, atype, cell, charge_spin=charged(q)).sum(0)
        torch.testing.assert_close(
            total, q * torch.eye(3, dtype=DT, device=DEVICE), atol=1e-9, rtol=0
        )


# --------------------------------------------------------------------------
# Sharing.
# --------------------------------------------------------------------------


def with_softness(model: dict, heads=("ttt_dft", "ttt_mace"), **changes) -> dict:
    """``model`` with a softness head on the base branches ``heads``."""
    for key in heads:
        block = model["model_dict"][key]["long_range"]
        block["softness_net"] = {**SOFT, **changes.get(key, {})}
    return model


@CUDA
class TestSharing:
    def test_one_softness_head_for_four_branches(self):
        models, _, _ = build_group(with_softness(two_theory_config()))
        head = models["ttt_dft"].softness_fitting
        assert head is not None
        for key in HEADS[1:]:
            assert models[key].softness_fitting is head, key

    def test_a_head_on_one_side_only_is_refused(self):
        with pytest.raises(ValueError, match="on both branches, or on neither"):
            normalized(with_softness(two_theory_config(), heads=("ttt_dft",)))

    def test_a_different_softness_net_is_refused(self):
        model = with_softness(two_theory_config(), ttt_mace={"neuron": [8]})
        with pytest.raises(ValueError, match=r"softness_net.*differs.*\['neuron'\]"):
            normalized(model)


# --------------------------------------------------------------------------
# The engine.
# --------------------------------------------------------------------------


def host(system):
    coord, atype, cell = system
    return (t[0].cpu().numpy() for t in (coord, atype, cell))


@CUDA
class TestEngine:
    @pytest.mark.parametrize(
        "settings",
        [{}, {"dpa4": True}, {"multipole": 2}],
        ids=["dpa4c", "dpa4", "dpa4c+multipoles"],
    )
    def test_partitions_are_the_serial_model(self, settings):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = build(**settings)
        system = frame(n_mol=16, box=14.0)
        coord, atype, cell = host(system)
        for q in (0.0, 1.0):
            serial = model(*system[:2], box=system[2], charge_spin=charged(q))
            keys = ["force", "virial", "charge", "softness"]
            if settings.get("multipole"):
                keys += ["dipole", "quadrupole"]
            for n in (1, 2, 4):
                for merged in (False, True):
                    out = to_numpy(
                        evaluate_partitioned(
                            model, coord, atype, cell, n_partitions=n,
                            devices=[DEVICE] * n, compute_virial=True,
                            merge_backward=merged, charge_spin=[q, 1.0],
                        )
                    )  # fmt: skip
                    assert out["energy"] == pytest.approx(
                        float(serial["energy"]), abs=1e-8
                    ), (q, n, merged)
                    for key in keys:
                        reference = serial[key].detach().cpu().numpy()
                        reference = reference.reshape(out[key].shape)
                        assert np.abs(out[key] - reference).max() < 1e-8, (
                            q, n, merged, key,
                        )  # fmt: skip

    def test_the_evaluator_and_the_calculator_report_it(self):
        from ase import Atoms

        from deepmd_lr.ase import LongRangeCalculator
        from deepmd_lr.nvalchemi import DistributedEvaluator

        model = build()
        system = frame(n_mol=6, box=10.0)
        coord, atype, cell = host(system)
        serial = evaluate(model, *system)
        softness = serial["softness"][0].detach().cpu().numpy()
        evaluator = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE], memory_headroom=None
        )
        energy, _ = evaluator(coord)
        assert energy == pytest.approx(float(serial["energy"]), abs=1e-8)
        assert np.allclose(evaluator.results["softness"], softness, atol=1e-12)
        atoms = Atoms(
            symbols=["O" if t == 0 else "H" for t in atype],
            positions=coord, cell=cell, pbc=True,
        )  # fmt: skip
        atoms.calc = LongRangeCalculator(model)
        atoms.get_potential_energy()
        assert np.allclose(atoms.calc.results["softness"], softness, atol=1e-12)

    def test_born_tensors_agree_on_every_route(self):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = build()
        system = frame(n_mol=16, box=14.0)
        coord, atype, cell = host(system)
        serial = TestBornTensor.born(model, *system).cpu().numpy()
        for n in (1, 2, 4):
            out = to_numpy(
                evaluate_partitioned(
                    model, coord, atype, cell, n_partitions=n,
                    devices=[DEVICE] * n, compute_born=True,
                )
            )  # fmt: skip
            assert np.abs(out["born_charge"] - serial).max() < 1e-8, n


@CUDA
class TestShortContacts:
    """With a `zbl` block an atom in contact carries no charge, its envelope
    a plain factor in inference whose derivative comes from the contact
    list: the softness rides on the same path."""

    @staticmethod
    def contact_model():
        from .test_zbl import BLOCK

        cfg = config()
        cfg["zbl"] = copy.deepcopy(BLOCK)
        return roughened(get_model(cfg))

    def test_the_contact_frame_agrees_with_partitions_and_differences(self):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        from .test_zbl import contact_frame

        model = self.contact_model()
        coord, atype, cell = contact_frame()
        state = charged(1.0)
        serial = model(coord, atype, box=cell, charge_spin=state)
        assert float(serial["charge"].sum()) == pytest.approx(1.0, abs=1e-12)
        for atom, axis in [(0, 0), (1, 0), (5, 2)]:

            def displaced(step, atom=atom, axis=axis):
                moved = coord.clone()
                moved[0, atom, axis] += step
                return float(model(moved, atype, box=cell, charge_spin=state)["energy"])

            assert -derivative(displaced, h=1e-4) == pytest.approx(
                float(serial["force"][0, atom, axis]), abs=1e-6
            )
        system = tuple(host((coord, atype, cell)))
        born = TestBornTensor.born(model, coord, atype, cell, charge_spin=state)
        serial["born_charge"] = born[None]
        for n in (1, 2):
            out = to_numpy(
                evaluate_partitioned(
                    model, *system, n_partitions=n, devices=[DEVICE] * n,
                    compute_virial=True, compute_born=True, charge_spin=[1.0, 1.0],
                )
            )  # fmt: skip
            for key in ("force", "charge", "born_charge"):
                reference = serial[key].detach().cpu().numpy().reshape(out[key].shape)
                assert np.abs(out[key] - reference).max() < 1e-8, (n, key)


def test_two_theories_share_it_through_the_cli(tmp_path):
    """``dp train`` with two theories on one DPA4C sharing one charge head
    and one softness head (``charge_same_as``), on frames of charge 0 and +1:
    the head trains, a restart works, and both theories read back the same
    softness and charges."""
    import json

    from deepmd_lr.ase import load_model

    from .test_curriculum import dp_train, write_dataset

    data = write_dataset(tmp_path)
    np.save(data / "set.000/charge_spin.npy", np.array([[0.0, 1.0], [1.0, 1.0]] * 2))
    descriptor = {
        **copy.deepcopy(DESCRIPTOR),
        "precision": "float32",
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
    }

    def branch(seed: int, **extra) -> dict:
        return {
            "type": "dp_lr",
            "type_map": "tm",
            "descriptor": "des",
            "fitting_net": {"neuron": [16, 16], "seed": seed},
            "long_range": {
                "charge_net": {"neuron": [16, 16], "seed": 2},
                "softness_net": {"neuron": [16, 16], "seed": 4},
                "reciprocal": {"alpha": 0.4, "mesh_dimensions": [12, 12, 12]},
            },
            **extra,
        }

    heads = ("dft", "mace")
    loss = {"type": "ener_lr", "start_pref_qn": 1.0, "limit_pref_qn": 1.0}
    cfg = {
        "model": {
            "shared_dict": {"tm": ["O", "H"], "des": descriptor},
            "model_dict": {"dft": branch(1), "mace": branch(3, charge_same_as="dft")},
        },
        "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-4, "decay_steps": 1},
        "loss_dict": {head: dict(loss) for head in heads},
        "training": {
            "model_prob": dict.fromkeys(heads, 0.5),
            "data_dict": {
                head: {"training_data": {"systems": [str(data)], "batch_size": 1}}
                for head in heads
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
    checkpoint = tmp_path / "model.ckpt.pt"
    coord, atype, _ = frame(n_mol=2, box=8.0)
    cell = torch.eye(3, dtype=DT).unsqueeze(0) * 8.0
    state = torch.tensor([[1.0, 1.0]], dtype=DT)
    out = {}
    for head in heads:
        model = load_model(str(checkpoint), device="cpu", head=head)
        assert model.has_softness
        out[head] = model(coord.cpu(), atype.cpu(), box=cell, charge_spin=state)
    softness = out["dft"]["softness"]
    # Trained away from the equal shares it started at.
    assert float(softness.max() - softness.min()) > 0
    for key in ("charge", "softness"):
        torch.testing.assert_close(out["dft"][key], out["mace"][key])
    cfg["training"]["numb_steps"] = 6
    inp.write_text(json.dumps(cfg))
    dp_train(str(inp), "--restart", str(checkpoint), cwd=tmp_path)


@CUDA
class TestCompressed:
    @pytest.fixture(autouse=True)
    def level_one(self, monkeypatch):
        from .test_compress import needs_kernel

        if needs_kernel.args[0]:
            pytest.skip(needs_kernel.kwargs["reason"])
        monkeypatch.setenv("DP_CUDA_INFER", "1")

    def test_compressed_matches_uncompressed(self):
        """The head reads the features the compressed kernel returns: the
        same softness, within the tables' error."""
        from .test_compress import cfg32

        cfg = cfg32()
        cfg["long_range"]["softness_net"] = {**SOFT, "precision": "float32"}
        plain = roughened(get_model(cfg))
        packed = get_model(cfg).eval()
        packed.load_state_dict(plain.state_dict())
        packed.enable_compression()
        coord, atype, cell = frame(n_mol=8, box=12.0)
        a = plain(coord, atype, box=cell)
        b = packed(coord, atype, box=cell)
        assert float(a["softness"].max() - a["softness"].min()) > 1e-3
        for key, ceiling in (
            ("energy", 1e-3),
            ("force", 2e-3),
            ("charge", 1e-4),
            ("softness", 1e-4),
        ):
            assert float((a[key] - b[key]).abs().max()) <= ceiling, key
