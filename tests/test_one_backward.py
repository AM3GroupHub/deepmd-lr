# SPDX-License-Identifier: MIT
"""One backward through the descriptor for both energies.

DeePMD-kit's graph lower differentiates the short-range energy as soon as it
has it, before the long-range term exists, and the charge response then went
through the descriptor a second time. The model's lower now leaves that
backward to whoever adds the long-range term.

What is pinned:
- **The serial forward defers**: the lower returns no force of its own, and
  the energies, forces, virials, charges and Born tensors are those of the
  lower's own backward, with a total charge, a short-contact term or a
  multipole head as without.
- **Training**: the weight gradient of a loss on energies, forces and virials
  (and Born tensors) is the same, so a training run takes the same steps.
- **What does not defer**: a short-range model, and an atomic virial.
- **The MD evaluator**: with a short-contact term and at any inference level
  the forces come from one merged backward too.
"""

import contextlib
import copy

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model import edge_transform_output
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.model.lr_model import LongRangeEnergyModel

from .test_dpa4 import roughened
from .test_joint_model import DESCRIPTOR, DT, FITTING, LONG_RANGE, build, frame
from .test_multipole_model import config as multipole_config
from .test_zbl import BLOCK, contact_frame

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)

KEYS = ("energy", "force", "virial", "charge")


def with_zbl():
    cfg = {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": copy.deepcopy(DESCRIPTOR),
        "fitting_net": copy.deepcopy(FITTING),
        "long_range": copy.deepcopy(LONG_RANGE),
        "zbl": copy.deepcopy(BLOCK),
    }
    return get_model(cfg).eval()


def charged(q: float) -> torch.Tensor:
    return torch.tensor([[q, 1.0]], dtype=DT, device=DEVICE)


@contextlib.contextmanager
def separate_backwards(monkeypatch):
    """The forward as it was: the lower differentiates the short-range energy
    itself, and the long-range term takes a backward of its own."""

    @contextlib.contextmanager
    def no_deferral(self):
        yield {}

    with monkeypatch.context() as patch:
        patch.setattr(LongRangeEnergyModel, "_deferring_backward", no_deferral)
        yield


@contextlib.contextmanager
def counting_lower_backwards(monkeypatch):
    """How often DeePMD-kit's lower differentiated an energy itself."""
    calls = []
    original = edge_transform_output.edge_energy_deriv

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(edge_transform_output, "edge_energy_deriv", counted)
        yield calls


def both_routes(model, monkeypatch, coord, atype, cell, **kwargs):
    """The outputs of the merged backward and of the separate ones, and how
    often the lower ran a backward of its own in each."""
    out, lower = {}, {}
    for merged in (True, False):
        route = contextlib.nullcontext() if merged else separate_backwards(monkeypatch)
        with route, counting_lower_backwards(monkeypatch) as calls:
            out[merged] = model(coord, atype, box=cell, **kwargs)
        lower[merged] = len(calls)
    return out, lower


def assert_same(a, b, keys, atol=1e-10):
    for key in keys:
        difference = float((a[key] - b[key]).abs().max())
        assert difference < atol, (key, difference)


class TestSerialForward:
    def test_the_lower_leaves_its_backward_to_the_long_range_term(self, monkeypatch):
        model = roughened(build())
        out, lower = both_routes(model, monkeypatch, *frame(n_mol=6, box=11.0))
        assert lower == {True: 0, False: 1}
        assert float(out[True]["force"].abs().max()) > 1e-3
        assert_same(out[True], out[False], KEYS)

    def test_a_total_charge_changes_nothing_about_it(self, monkeypatch):
        model = roughened(build())
        out, lower = both_routes(
            model, monkeypatch, *frame(n_mol=6, box=11.0), charge_spin=charged(1.0)
        )
        assert lower == {True: 0, False: 1}
        assert_same(out[True], out[False], KEYS)

    def test_several_frames_at_once(self, monkeypatch):
        model = roughened(build())
        frames = [frame(n_mol=4, seed=seed) for seed in range(3)]
        coord, atype, cell = (torch.cat(parts) for parts in zip(*frames, strict=True))
        out, lower = both_routes(model, monkeypatch, coord, atype, cell)
        assert lower == {True: 0, False: 1}
        assert out[True]["force"].shape == (3, 12, 3)
        assert_same(out[True], out[False], KEYS)

    def test_born_tensors_take_their_own_backward_afterwards(self, monkeypatch):
        model = roughened(build())
        model.compute_born = True
        out, lower = both_routes(model, monkeypatch, *frame(n_mol=6, box=11.0))
        assert lower == {True: 0, False: 1}
        assert_same(out[True], out[False], (*KEYS, "born_charge"))

    @pytest.mark.parametrize("training", [False, True])
    def test_with_a_short_contact_term(self, monkeypatch, training):
        """In inference the envelope is a plain weight from a list of
        contacts, in training a function of every edge: either way the
        short-range energy it weighs rides the merged backward."""
        model = roughened(with_zbl()).train(training)
        out, lower = both_routes(model, monkeypatch, *contact_frame())
        assert lower == {True: 0, False: 1}
        assert_same(out[True], out[False], KEYS)

    def test_with_a_multipole_head(self, monkeypatch):
        model = roughened(get_model(multipole_config()).eval())
        out, lower = both_routes(model, monkeypatch, *frame(n_mol=6, box=11.0))
        assert lower == {True: 0, False: 1}
        assert_same(out[True], out[False], (*KEYS, "dipole", "quadrupole"))

    def test_a_short_range_model_keeps_the_lowers_backward(self, monkeypatch):
        model = roughened(build(long_range=False))
        with counting_lower_backwards(monkeypatch) as calls:
            model(*frame()[:2], box=frame()[2])
        assert len(calls) == 1

    def test_an_atomic_virial_is_still_refused_after_the_lower_ran(self, monkeypatch):
        model = roughened(build())
        coord, atype, cell = frame()
        with counting_lower_backwards(monkeypatch) as calls:
            with pytest.raises(NotImplementedError, match="do_atomic_virial"):
                model(coord, atype, box=cell, do_atomic_virial=True)
        assert len(calls) == 1


class TestTraining:
    @pytest.mark.parametrize("born", [False, True])
    def test_the_weight_gradient_is_the_same(self, monkeypatch, born):
        """The loss differentiates the forces again: through one backward's
        graph now, where it was two, with the same result."""
        model = roughened(build()).train()
        model.compute_born = born
        frames = [frame(n_mol=4, seed=seed) for seed in range(2)]
        coord, atype, cell = (torch.cat(parts) for parts in zip(*frames, strict=True))
        gradients = {}
        for merged in (True, False):
            route = (
                contextlib.nullcontext() if merged else separate_backwards(monkeypatch)
            )
            model.zero_grad()
            with route:
                out = model(coord, atype, box=cell)
            loss = (
                1e-3 * out["energy"].abs().sum()
                + out["force"].abs().sum()
                + 1e-2 * out["virial"].abs().sum()
            )
            if born:
                loss = loss + out["born_charge"].abs().sum()
            loss.backward()
            gradients[merged] = {
                name: parameter.grad.clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
        assert gradients[True].keys() == gradients[False].keys()
        scale = max(float(g.abs().max()) for g in gradients[False].values())
        assert scale > 1e-3
        for name, reference in gradients[False].items():
            difference = float((gradients[True][name] - reference).abs().max())
            assert difference < 1e-10 * scale, (name, difference)


class TestEvaluator:
    @staticmethod
    def host(system):
        return (t[0].cpu().numpy() for t in system)

    @staticmethod
    def crowded():
        """A box big enough to partition, with one O-H pair in its window."""
        coord, atype, cell = frame(n_mol=40, box=16.0)
        coord = coord.clone()
        coord[0, 1] = coord[0, 0] + torch.tensor(
            [0.78, 0.0, 0.0], dtype=DT, device=DEVICE
        )
        return coord, atype, cell

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_a_short_contact_term_merges_too(self, n):
        """The lower adds the term's own force as a value; everything else
        comes from the one merged backward."""
        from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

        model = roughened(with_zbl())
        coord, atype, cell = self.host(self.crowded())
        out = {
            merged: to_numpy(
                evaluate_partitioned(
                    model,
                    coord,
                    atype,
                    cell,
                    n_partitions=n,
                    devices=[DEVICE] * n,
                    compute_virial=True,
                    merge_backward=merged,
                )
            )
            for merged in (False, True)
        }
        assert "force_charge_response" in out[False]
        assert "force_charge_response" not in out[True]
        for key in ("energy", "force", "virial", "charge"):
            difference = np.abs(out[True][key] - out[False][key]).max()
            assert difference < 1e-9, (n, key, difference)
        serial = model(*self.crowded()[:2], box=self.crowded()[2])
        force = serial["force"][0].detach().cpu().numpy()
        assert np.abs(out[True]["force"] - force).max() < 1e-9

    def test_the_inference_level_does_not_split_the_backward(self, monkeypatch):
        """The fused operators of ``DP_CUDA_INFER=2`` serve no long-range
        model, so there is nothing to give up by deferring at that level."""
        from deepmd_lr.nvalchemi import evaluate_partitioned

        monkeypatch.setenv("DP_CUDA_INFER", "2")
        model = roughened(build())
        coord, atype, cell = self.host(frame(n_mol=40, box=16.0))
        arguments = (model, coord, atype, cell)
        out = evaluate_partitioned(*arguments, devices=[DEVICE], merge_backward=True)
        assert "force_charge_response" not in out
        monkeypatch.setenv("DP_CUDA_INFER", "0")
        reference = evaluate_partitioned(*arguments, devices=[DEVICE])
        assert "force_charge_response" in reference
        assert float((out["force"] - reference["force"]).abs().max()) < 1e-9
