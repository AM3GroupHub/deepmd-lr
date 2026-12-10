# SPDX-License-Identifier: MIT
"""DPA4C with several blocks: a descriptor that passes messages.

From DeePMD-kit 3.2.1 a DPA4C takes ``n_blocks``. Every block after the
first reads its neighbours' states, so an atom's energy and charge reach one
more shell per block, and what this package assumes of a one-block DPA4C has
to hold for the reach or be refused: partitions get a deeper halo (one
message-passing block only, as on DPA4), the Born tensor takes its pair form,
and the compressed kernel, which DeePMD-kit runs for several blocks on its
export route alone, is not offered in this engine.
"""

import copy

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.compress import compress_model
from deepmd_lr.model.lr_model import message_blocks, receptive_hops

from .test_dpa4 import derivative, evaluate, roughened
from .test_hessian import assert_hessian
from .test_joint_model import DESCRIPTOR, DT, FITTING, LONG_RANGE, frame

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)

RCUT = 4.0


def build(blocks: int = 2, long_range: bool = True, rcut=RCUT, moments: int = 0):
    cfg = {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": {**copy.deepcopy(DESCRIPTOR), "rcut": rcut, "n_blocks": blocks},
        "fitting_net": copy.deepcopy(FITTING),
    }
    if long_range:
        cfg["long_range"] = copy.deepcopy(LONG_RANGE)
        cfg["long_range"]["reciprocal"] = {
            "alpha": 0.4,
            "mesh_dimensions": [24, 24, 24],
        }
        if moments:
            cfg["long_range"]["multipole_net"] = {
                "neuron": [16, 16],
                "precision": "float64",
                "seed": 4,
                "lmax": moments,
            }
    return roughened(get_model(cfg))


def lattice(n_mol: int = 160, box: float = 24.0, seed: int = 0):
    """Water-like molecules on a jittered grid: a box wide enough for
    partitions whose halo is two cutoffs deep."""
    rng = np.random.default_rng(seed)
    sites = np.array(
        [(i, j, k) for i in range(6) for j in range(6) for k in range(6)], dtype=float
    )
    rng.shuffle(sites)
    coords = []
    for site in sites[:n_mol]:
        o = (site + 0.5) * (box / 6) + rng.uniform(-0.5, 0.5, size=3)
        coords += [o, o + [0.96, 0.0, 0.0], o + [-0.24, 0.93, 0.0]]
    coord = torch.tensor(np.array(coords), dtype=DT, device=DEVICE).unsqueeze(0)
    atype = torch.tensor([0, 1, 1] * n_mol, device=DEVICE).unsqueeze(0)
    cell = (torch.eye(3, dtype=DT, device=DEVICE) * box).unsqueeze(0)
    return coord, atype, cell


def host(system):
    return (t[0].cpu().numpy() for t in system)


@pytest.mark.parametrize(
    ("blocks", "rcut"), [(1, RCUT), (2, RCUT), (2, [4.0, 3.0]), (3, RCUT)]
)
def test_the_reach_is_one_shell_per_block(blocks, rcut):
    model = build(blocks, long_range=False, rcut=rcut)
    assert message_blocks(model) == blocks - 1
    assert receptive_hops(model) == blocks


def test_the_force_is_the_energy_gradient():
    model = build()
    coord, atype, cell = frame(n_mol=6, box=10.0)
    force = evaluate(model, coord, atype, cell)["force"][0, 1, 0]

    def displaced(step):
        moved = coord.clone()
        moved[0, 1, 0] += step
        return float(evaluate(model, moved, atype, cell)["energy"].sum())

    assert -derivative(displaced, 2e-4) == pytest.approx(float(force), abs=2e-6)


def test_the_hessian_is_exact():
    model = build(rcut=6.0)
    assert_hessian(model, *frame(n_mol=3, box=10.0), rel=1e-6)


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("born", [False, True])
def test_partitions_reproduce_the_serial_model(n, born):
    """A halo two cutoffs deep: every owned atom sees what it sees in the
    whole system, its charge and its dipole included."""
    from deepmd_lr.nvalchemi import evaluate_partitioned, to_numpy

    model = build(moments=1)
    system = lattice()
    model.compute_born = born
    try:
        serial = evaluate(model, *system)
    finally:
        model.compute_born = False
    out = to_numpy(
        evaluate_partitioned(
            model,
            *host(system),
            n_partitions=n,
            devices=[DEVICE] * n,
            compute_born=born,
            compute_virial=True,
        )
    )
    keys = ["force", "virial", "charge", "dipole"] + (["born_charge"] if born else [])
    for key in keys:
        expected = serial[key][0].detach().cpu().numpy()
        assert abs(out[key] - expected.reshape(out[key].shape)).max() < 1e-8, key
    assert out["energy"] == pytest.approx(float(serial["energy"].sum()), abs=1e-8)


def test_three_blocks_run_on_one_device():
    """Partitions are offered for one message-passing block, as on DPA4; a
    deeper model runs on one device, which has no halo."""
    from deepmd_lr.nvalchemi import DistributedEvaluator, evaluate_partitioned

    model = build(3)
    system = lattice()
    coord, atype, cell = host(system)
    with pytest.raises(NotImplementedError, match="one such block only"):
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=2, devices=[DEVICE] * 2
        )
    model.compute_born = True
    try:
        serial = evaluate(model, *system)
    finally:
        model.compute_born = False
    evaluator = DistributedEvaluator(
        model, atype, cell, devices=[DEVICE], compute_born=True, memory_headroom=None
    )
    energy, force = evaluator(coord)
    assert energy == pytest.approx(float(serial["energy"]), abs=1e-8)
    for key, value in (("force", force.cpu().numpy()), ("born_charge", None)):
        value = np.asarray(evaluator.results[key]) if value is None else value
        expected = serial[key][0].detach().cpu().numpy()
        assert abs(value - expected.reshape(value.shape)).max() < 1e-8, key


def test_the_compressed_kernel_is_for_the_export_route(monkeypatch):
    """DeePMD-kit's neighbour-graph operator compiles one block. Compressed
    for this engine, a deeper descriptor would build its tables and run the
    uncompressed equations: refused, at the switch and at the call."""
    model = build(long_range=False)
    with pytest.raises(NotImplementedError, match="several blocks"):
        compress_model(model, True)
    # Compressed for an export all the same (`dp compress` does this), it
    # must not be evaluated here.
    descriptor = model.atomic_model.descriptor
    monkeypatch.setattr(descriptor, "compress", True, raising=False)
    with pytest.raises(NotImplementedError, match="several blocks"):
        evaluate(model, *frame(n_mol=6, box=10.0))
