# SPDX-License-Identifier: MIT
"""Short contacts: DeePMD-kit's bridging for the energy, a shield on the charges.

``bridging_method`` hands close pairs to DeePMD-kit's analytical repulsion and
freezes what the descriptor reads below each pair's data edge. A ``dp_lr``
model builds DeePMD-kit's own bridged composition, on DPA4C and on DPA4, and
switches an atom's charge off across the same window (or across
``long_range.charge_shield``).

An untrained model's data edges are the covalent bond lengths: for O-H the
window runs from 0.7125 to 0.95 angstrom.
"""

import copy
import warnings

import pytest
import torch
from ase.data import chemical_symbols
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.charge_shield import clamp_windows, envelope, uniform_windows
from deepmd_lr.model.lr_model import backbone
from deepmd_lr.neighbors import build_neighbor_graph_fast

from .test_dpa4 import DESCRIPTOR as DPA4
from .test_dpa4 import derivative, evaluate, roughened
from .test_joint_model import DESCRIPTOR as DPA4C
from .test_joint_model import DT, FITTING, LONG_RANGE, frame

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)

KINDS = ("dpa4c", "dpa4")
#: The O-H window of an untrained model, in angstrom.
LO, HI = 0.7125, 0.95


def config(
    kind: str = "dpa4c",
    long_range: bool = True,
    bridging: bool = True,
    model_type: str = "dp_lr",
    **model_keys,
) -> dict:
    cfg = {
        "type": model_type,
        "type_map": ["O", "H"],
        "descriptor": copy.deepcopy(DPA4C if kind == "dpa4c" else DPA4),
        "fitting_net": copy.deepcopy(FITTING),
        **model_keys,
    }
    if kind == "dpa4":
        # DeePMD-kit bridges a DPA4 descriptor with its own energy net only.
        cfg["fitting_net"]["type"] = "dpa4_ener"
    if long_range:
        cfg["long_range"] = copy.deepcopy(LONG_RANGE)
    if bridging:
        cfg["bridging_method"] = "zbl"
    return cfg


def build(kind: str = "dpa4c", **options):
    return roughened(get_model(config(kind, **options)))


def squeezed(r: float):
    """A water box with the first O-H bond set to ``r``."""
    coord, atype, cell = frame(n_mol=6, box=10.0)
    coord = coord.clone()
    coord[0, 1] = coord[0, 0] + torch.tensor([r, 0.0, 0.0], dtype=DT, device=DEVICE)
    return coord, atype, cell


def contact_frame(r: float = 0.8):
    """The periodic water box of the other tests with one O-H pair at ``r``,
    inside the window of an untrained model."""
    coord, atype, cell = frame()
    coord = coord.clone()
    coord[0, 1] = coord[0, 0] + torch.tensor([r, 0.0, 0.0], dtype=DT, device=DEVICE)
    return coord, atype, cell


class TestEnvelope:
    """The stand-alone envelope of :mod:`deepmd_lr.charge_shield`."""

    @staticmethod
    def pair(r: float):
        atype = torch.tensor([0, 1, -1], dtype=torch.int64, device=DEVICE)
        index = torch.tensor([[1, 0, 2], [0, 1, 0]], device=DEVICE)
        vec = torch.zeros((3, 3), dtype=DT, device=DEVICE)
        vec[:2, 0] = r
        mask = torch.ones(3, dtype=torch.bool, device=DEVICE)
        return atype, index, vec, mask

    @pytest.mark.parametrize(
        ("r", "expected"), [(0.5, 0.0), (LO, 0.0), (HI, 1.0), (1.5, 1.0)]
    )
    def test_the_ends_are_exact(self, r, expected):
        windows = uniform_windows(2, LO, HI, device=DEVICE)
        weight = envelope(*self.pair(r), *windows)
        assert weight[:2].tolist() == [expected, expected]
        assert float(weight[2]) == 1.0  # a padded node has no edge that counts

    def test_the_step_is_smooth_across_the_window(self):
        windows = uniform_windows(2, LO, HI, device=DEVICE)
        r = torch.linspace(LO, HI, 41, dtype=DT)
        values = [float(envelope(*self.pair(float(x)), *windows)[0]) for x in r]
        assert values == sorted(values)
        assert 0.4 < values[20] < 0.6  # half way: one half

    def test_the_clamp_windows_follow_its_edges(self):
        clamp = backbone(build()).descriptor.contact_clamp
        lo, hi = clamp_windows(clamp)
        assert float(hi[0, 1]) == pytest.approx(HI)
        assert float(lo[0, 1]) == pytest.approx(LO)
        with torch.no_grad():
            clamp.edges[0, 1] = clamp.edges[1, 0] = 0.84  # what training would set
        lo, hi = clamp_windows(clamp)
        assert (float(lo[0, 1]), float(hi[0, 1])) == pytest.approx((0.63, 0.84))


@pytest.mark.parametrize("kind", KINDS)
class TestBridging:
    def test_without_a_long_range_term_it_is_deepmd_kits_bridged_model(self, kind):
        ours = build(kind, long_range=False)
        theirs = build(kind, long_range=False, model_type="standard")
        assert type(ours).__name__ == "LongRangeEnergyModel"
        assert type(theirs).__name__ != "LongRangeEnergyModel"
        assert type(ours.atomic_model).__name__ == "LinearEnergyAtomicModel"
        for r in (1.0, 0.8, 0.5):
            a, b = evaluate(ours, *squeezed(r)), evaluate(theirs, *squeezed(r))
            for key in ("energy", "force", "virial"):
                assert torch.allclose(a[key], b[key], atol=1e-10), (r, key)

    def test_the_shield_follows_the_contact_clamp(self, kind):
        model = build(kind)
        assert model.charge_shield is None and model.has_charge_envelope
        assert not build(kind, bridging=False).has_charge_envelope

    @pytest.mark.parametrize("r", [LO - 1e-3, 0.5])
    def test_atoms_in_contact_carry_no_charge(self, kind, r):
        charge = evaluate(build(kind), *squeezed(r))["charge"][0]
        assert charge[:2].eq(0).all()
        assert float(charge[2:].abs().max()) > 1e-4
        assert float(charge.sum()) == pytest.approx(0.0, abs=1e-10)

    def test_beyond_the_window_the_shield_changes_nothing(self, kind):
        model = build(kind)
        shielded = evaluate(model, *squeezed(HI + 0.01))
        model.set_charge_shield([0.1, 0.2])  # a window no pair is inside
        plain = evaluate(model, *squeezed(HI + 0.01))
        for key in ("energy", "force", "charge"):
            assert torch.allclose(shielded[key], plain[key], atol=1e-10), key

    @pytest.mark.parametrize("r", [1.0, 0.9, 0.8, 0.6])
    def test_the_force_is_the_gradient_through_the_window(self, kind, r):
        model = build(kind)
        coord, atype, cell = squeezed(r)
        force = evaluate(model, coord, atype, cell)["force"][0, 1, 0]

        def displaced(step):
            moved = coord.clone()
            moved[0, 1, 0] += step
            return float(evaluate(model, moved, atype, cell)["energy"].sum())

        assert -derivative(displaced, 2e-4) == pytest.approx(float(force), abs=5e-6)

    def test_born_charges_are_differentiable_in_the_weights(self, kind):
        """What a Born loss on a shielded model needs: the projection's shift
        is held fixed in the positions, not in the weights. The oxygen touches
        both its hydrogens: with one contact per atom the shift's term cancels
        in the pair form and any treatment of it passes."""
        model = build(kind)
        model.compute_born = True
        model.train()
        coord, atype, cell = squeezed(0.8)
        coord[0, 2] = coord[0, 0] + torch.tensor(
            [0.0, 0.85, 0.0], dtype=DT, device=DEVICE
        )
        born = evaluate(model, coord, atype, cell)["born_charge"]
        probe = torch.randn_like(born)
        (probe * born).sum().backward()
        parameter = next(model.charge_fitting.parameters())
        analytic = float(parameter.grad.reshape(-1)[0])
        assert analytic != 0.0
        model.eval()

        def loss(step):
            with torch.no_grad():
                parameter.reshape(-1)[0] += step
            try:
                born = evaluate(model, coord, atype, cell)["born_charge"]
                return float((probe * born).sum())
            finally:
                with torch.no_grad():
                    parameter.reshape(-1)[0] -= step

        assert analytic == pytest.approx(derivative(loss, 1e-5), rel=1e-5)

    def test_the_shield_has_its_own_key(self, kind):
        model = build(kind)
        model.set_charge_shield([0.6, 1.0])
        assert evaluate(model, *squeezed(0.6))["charge"][0, :2].eq(0).all()
        again = BaseModel.deserialize(model.serialize()).to(DEVICE).eval()
        assert again.charge_shield == (0.6, 1.0)
        assert type(again.atomic_model).__name__ == "LinearEnergyAtomicModel"
        a, b = evaluate(model, *squeezed(0.8)), evaluate(again, *squeezed(0.8))
        for key in ("energy", "force", "charge"):
            assert torch.allclose(a[key], b[key], atol=1e-10), key
        model.set_charge_shield(None)  # back to the clamp's windows
        assert model.charge_shield is None and model.has_charge_envelope

    def test_the_config_key_overrides_the_clamp(self, kind):
        cfg = config(kind)
        cfg["long_range"]["charge_shield"] = [0.7, 0.9]
        assert get_model(cfg).charge_shield == (0.7, 0.9)
        del cfg["bridging_method"]  # a shield without bridging
        model = get_model(cfg)
        assert model.charge_shield == (0.7, 0.9) and model.has_charge_envelope

    def test_the_periodic_table_type_map_is_accepted(self, kind):
        """The converter's type maps start with ASE's placeholder "X", which
        DeePMD-kit's bridging does not know as an element."""
        cfg = config(kind)
        cfg["type_map"] = list(chemical_symbols)[:19]
        with warnings.catch_warnings():
            # X has no nucleus: its own screening length must not warn on
            # every build and load.
            warnings.simplefilter("error", RuntimeWarning)
            model = roughened(get_model(cfg))
            BaseModel.deserialize(model.serialize())
        coord, atype, cell = squeezed(0.8)
        atype = torch.where(atype == 0, 8, 1)  # O and H by atomic number
        out = evaluate(model, coord, atype, cell)
        assert torch.isfinite(out["force"]).all()
        assert float(out["charge"].sum()) == pytest.approx(0.0, abs=1e-10)


class TestKeys:
    @pytest.mark.parametrize(
        ("radii", "message"),
        [([0.8, 0.5], "r_lo < r_hi"), ([0.5, 9.0], "beyond the cutoff"), (0.5, "r_lo")],
    )
    def test_bad_radii_are_refused(self, radii, message):
        with pytest.raises(ValueError, match=message):
            build(bridging=False).set_charge_shield(radii)

    def test_a_bridged_model_without_a_clamp_needs_its_own_window(self):
        """``bridging_clamp: null`` leaves no data edges to shield across."""
        cfg = config()
        cfg["bridging_clamp"] = None
        with pytest.raises(ValueError, match="charge_shield"):
            get_model(cfg)
        cfg["long_range"]["charge_shield"] = [0.6, 0.85]
        assert get_model(cfg).has_charge_envelope
        get_model(config(long_range=False, bridging_clamp=None))  # no charges

    def test_the_zbl_block_is_refused_with_what_replaces_it(self):
        cfg = config(bridging=False)
        cfg["zbl"] = {}
        with pytest.raises(ValueError, match="bridging_method"):
            get_model(cfg)

    def test_a_serialized_zbl_block_is_dropped_with_a_warning(self):
        data = build(bridging=False).serialize()
        data["zbl"] = {"window": [0.6, 0.85]}
        with pytest.warns(UserWarning, match="`zbl` block is gone"):
            model = BaseModel.deserialize(data)
        assert not model.has_charge_envelope

    def test_the_schema_takes_the_keys(self):
        from deepmd.utils.argcheck import normalize

        cfg = {
            "model": {
                "type": "dp_lr",
                "type_map": ["O", "H"],
                "descriptor": {"type": "dpa4c", "rcut": 6.0},
                "fitting_net": {},
                "long_range": {
                    **copy.deepcopy(LONG_RANGE),
                    "charge_shield": [0.5, 0.8],
                },
                "bridging_method": "ZBL",
                "bridging_clamp": 0.7,
            },
            "learning_rate": {"start_lr": 1e-3},
            "loss": {"type": "ener_lr"},
            "training": {"training_data": {"systems": ["./data"]}, "numb_steps": 1},
        }
        model = normalize(cfg)["model"]
        assert model["bridging_method"] == "ZBL" and model["bridging_clamp"] == 0.7
        assert model["long_range"]["charge_shield"] == [0.5, 0.8]
        assert model["zbl"] is None

    def test_two_theories_on_one_charge_head_need_one_shield(self):
        from deepmd_lr.same_as import _short_contacts

        plain, bridged = config(bridging=False), config()
        assert _short_contacts(plain) != _short_contacts(bridged)
        assert _short_contacts(bridged) == _short_contacts(config())
        shielded = config(bridging=False)
        shielded["long_range"]["charge_shield"] = [0.5, 0.8]
        assert _short_contacts(shielded) != _short_contacts(plain)
        # Only what sets the windows counts: not the potential, its
        # truncation, the case of a name or a default written out.
        same = config(bridging_clamp=0.75, bridging_support=3, bridging_truncation=1.3)
        same["bridging_method"] = "NLH"
        assert _short_contacts(same) == _short_contacts(bridged)
        assert _short_contacts(config(bridging_clamp=0.7)) != _short_contacts(bridged)
        assert _short_contacts(config(bridging_clamp=None)) == _short_contacts(plain)

    def test_a_checkpoint_without_its_data_edges_is_refused(self, tmp_path):
        """DeePMD-kit's clamp would fill in the covalent edges it starts from
        and load a model that reads distances its weights never saw."""
        from deepmd_lr.ase import load_model

        cfg = config()
        model = get_model(cfg)
        state = {"model.Default." + k: v for k, v in model.state_dict().items()}
        state["_extra_state"] = {"model_params": cfg}
        path = tmp_path / "model.ckpt.pt"
        torch.save({"model": state}, path)
        loaded = load_model(str(path), device="cpu")
        assert loaded.has_charge_envelope
        del state["model.Default.atomic_model.models.0.descriptor.contact_clamp.edges"]
        torch.save({"model": state}, path)
        with pytest.raises(ValueError, match="contact clamp"):
            load_model(str(path), device="cpu")


class TestEngine:
    """The MD evaluator on a bridged DPA4C model with a pair in contact."""

    @staticmethod
    def crowded():
        coord, atype, cell = frame(n_mol=40, box=16.0)
        coord = coord.clone()
        coord[0, 1] = coord[0, 0] + torch.tensor(
            [0.8, 0.0, 0.0], dtype=DT, device=DEVICE
        )
        return coord, atype, cell

    @pytest.mark.parametrize("n", [1, 2, 4])
    @pytest.mark.parametrize("born", [False, True])
    def test_partitions_reproduce_the_serial_model(self, n, born):
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = build()
        coord, atype, cell = self.crowded()
        model.compute_born = born
        try:
            serial = evaluate(model, coord, atype, cell)
        finally:
            model.compute_born = False
        out = to_numpy(
            evaluate_partitioned(
                model,
                coord[0].cpu().numpy(),
                atype[0].cpu().numpy(),
                cell[0].cpu().numpy(),
                n_partitions=n,
                devices=[DEVICE] * n,
                compute_born=born,
            )
        )
        keys = ("force", "charge", "born_charge") if born else ("force", "charge")
        for key in keys:
            expected = serial[key][0].detach().cpu().numpy()
            assert abs(out[key] - expected).max() < 1e-8, key
        assert out["energy"] == pytest.approx(float(serial["energy"].sum()), abs=1e-8)
        assert float(abs(out["charge"][:2]).max()) < float(abs(out["charge"]).max())

    def test_the_envelope_on_a_graph_is_the_models(self):
        model = build()
        coord, atype, cell = self.crowded()
        graph = build_neighbor_graph_fast(coord, atype, cell, 6.0)
        weight = model.charge_envelope(
            atype.reshape(-1), graph.edge_index, graph.edge_vec, graph.edge_mask
        )
        assert 0.0 < float(weight[0]) < 1.0 and 0.0 < float(weight[1]) < 1.0
        # The other molecules are placed at random: a few overlap, most do not.
        assert float(weight.eq(1).double().mean()) > 0.8
        expected = envelope(
            atype.reshape(-1),
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            *model.charge_windows(DEVICE),
        )
        assert torch.equal(weight, expected)
