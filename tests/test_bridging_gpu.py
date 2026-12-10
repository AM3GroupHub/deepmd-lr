# SPDX-License-Identifier: MIT
"""A bridged model on the inference routes: compressed, partitioned, exported.

DeePMD-kit's bridging lives in its own composition (the learned model beside
an analytical pair term), and the charge shield is a function of the same
edges. Every route a plain model takes has to carry both: the compressed
kernel, which reads the contact clamp's edges; the engine's partitions; and,
for a short-range model, the files ``dp freeze`` and ``dp compress`` write.
"""

import numpy as np
import pytest
import torch
from deepmd.pt_expt.kernels.dpa4c.graph_compress import op_available
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.compress import compress_model
from deepmd_lr.nvalchemi import DistributedEvaluator

from .test_bridging import build, config, contact_frame
from .test_dpa4 import roughened

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def fused_config(lr: bool = False) -> dict:
    """The bridged test model in the form DeePMD-kit compresses and its
    fused operators serve: float32, and a fitting net without the per-layer
    timestep, which those operators do not implement."""
    cfg = config("dpa4c", long_range=lr)
    cfg["descriptor"]["precision"] = "float32"
    cfg["fitting_net"]["precision"] = "float32"
    cfg["fitting_net"]["resnet_dt"] = False
    if lr:
        cfg["long_range"]["charge_net"]["precision"] = "float32"
    return cfg


def twins(lr: bool):
    """The same weights twice: one stays as it is, the reference."""
    cfg = fused_config(lr)
    base = roughened(get_model(cfg))
    model = get_model(cfg).eval()
    model.load_state_dict(base.state_dict(), strict=True)
    return base, model


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("lr", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("r", [0.85, 0.6], ids=["in_the_window", "below_it"])
def test_serial_compressed_and_partitioned_agree(monkeypatch, lr, compressed, r, level):
    """Level 2 is DeePMD-kit's fused energy/force pipeline for a short-range
    model; a long-range model shares its backbone with the charge head and
    stays at 1."""
    if lr and level == 2:
        pytest.skip("a long-range model is evaluated at level 1")
    if compressed and not op_available():
        pytest.skip("compiled DPA4C compression operator required")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    base, model = twins(lr)
    # Two O-H pairs at the same distance, a cutoff apart: inside the clamp's
    # window, or below it, where the charges are exactly zero.
    xyz = np.array([[0.2, 1, 1], [0.2 + r, 1, 1], [6.5, 1, 1], [6.5 + r, 1, 1]])
    types = np.array([0, 1, 0, 1], dtype=np.int64)
    box = np.eye(3) * 14
    coord = torch.tensor(xyz, dtype=torch.float64, device=DEVICE)[None]
    atype = torch.tensor(types, device=DEVICE)[None]
    cell = torch.tensor(box, dtype=torch.float64, device=DEVICE)[None]
    keys = ["energy", "force", "virial"]
    if lr:
        base.compute_born = model.compute_born = True
        keys += ["charge", "born_charge"]
    reference = base(coord, atype, box=cell)
    monkeypatch.setenv("DP_CUDA_INFER", str(level))
    if compressed:
        compress_model(model, True)
    calls = []
    if compressed and level == 1:
        import deepmd.pt_expt.kernels.dpa4c.graph_compress as gc

        kernel = gc.dpa4c_graph_compress
        monkeypatch.setattr(
            gc,
            "dpa4c_graph_compress",
            lambda *args, **kwargs: calls.append(1) or kernel(*args, **kwargs),
        )
    actual = model(coord, atype, box=cell)
    if compressed and level == 1:
        # The kernel, not the uncompressed fallback: DeePMD-kit's own forward
        # gives a bridged composition no CSR views, and the lower adds them.
        assert len(calls) == 1
    for key in keys:
        # DeePMD-kit's fused pipeline returns a float32 model's numbers as
        # float32; every other route widens them.
        torch.testing.assert_close(
            actual[key], reference[key], atol=2e-4, rtol=2e-5, check_dtype=False
        )
    # One physical device twice: ownership and halos, not multi-GPU speed.
    evaluator = DistributedEvaluator(
        model,
        types,
        box,
        devices=[DEVICE, DEVICE],
        compute_virial=True,
        compute_born=lr,
        memory_headroom=None,
    )
    evaluator(xyz)
    for key in keys:
        np.testing.assert_allclose(
            np.asarray(evaluator.results[key]).reshape(-1),
            reference[key].detach().cpu().numpy().reshape(-1),
            atol=2e-4,
            rtol=2e-5,
            err_msg=key,
        )


def test_the_compiled_exports_keep_the_term(tmp_path, monkeypatch):
    """The files LAMMPS loads, made as ``dp freeze`` and ``dp compress`` make
    them and read back through DeePMD-kit's own loader, for a short-range
    ``dp_lr`` model with bridging."""
    from deepmd.infer import DeepPot
    from deepmd.pt_expt.entrypoints.compress import enable_compression as dp_compress
    from deepmd.pt_expt.utils.serialization import deserialize_to_file

    if not op_available():
        pytest.skip("compiled DPA4C compression operator required")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    model = roughened(get_model(fused_config()))
    # Two frames, as a trace is made on several. In each, one O-H pair in
    # its window and one below it, and an atom in neither.
    xyz = [
        [[0.2, 1, 1], [1.05, 1, 1], [6.5, 1, 1], [7.1, 1, 1], [3.3, 4, 4]],
        [[0.2, 1, 1], [1.00, 1, 1], [6.5, 1, 1], [7.0, 1, 1], [3.3, 4, 5]],
    ]
    coord = torch.tensor(xyz, dtype=torch.float64, device=DEVICE)
    atype = torch.tensor([[0, 1, 0, 1, 0]] * 2, device=DEVICE)
    cell = torch.eye(3, dtype=torch.float64, device=DEVICE).repeat(2, 1, 1) * 14
    reference = model(coord, atype, box=cell, do_atomic_virial=True)
    assert (reference["energy"][0] - reference["energy"][1]).abs().item() > 0.1

    def check(path):
        energy, force, virial, atom_energy, atom_virial = DeepPot(path).eval(
            coord.cpu().numpy(),
            cell.cpu().numpy(),
            atype[0].cpu().numpy(),
            atomic=True,
        )
        expected = {
            "energy": energy,
            "force": force,
            "virial": virial,
            "atom_energy": atom_energy,
            "atom_virial": atom_virial,
        }
        for key, value in expected.items():
            np.testing.assert_allclose(
                np.asarray(value).reshape(-1),
                reference[key].detach().cpu().numpy().reshape(-1),
                atol=2e-4,
                rtol=2e-5,
                err_msg=f"{path}: {key}",
            )

    monkeypatch.delenv("DP_CUDA_INFER")
    frozen, compressed = str(tmp_path / "frozen.pt2"), str(tmp_path / "compressed.pt2")
    deserialize_to_file(frozen, {"model": model.serialize()}, lower_kind="auto")
    check(frozen)
    dp_compress(frozen, compressed)
    check(compressed)


@pytest.mark.parametrize("partitions", [1, 2])
@pytest.mark.parametrize("r", [0.85, 0.6])
def test_charged_filter_fallback_agrees_across_partitions(partitions, r):
    model = build()
    model.charge_filter = (100.0, 1.0)
    coord, atype, cell = contact_frame(r)
    state = torch.tensor([[1.0, 0.0]], dtype=coord.dtype, device=DEVICE)
    reference = model(coord, atype, box=cell, charge_spin=state)
    xyz, types, box = (x[0].cpu().numpy() for x in (coord, atype, cell))
    evaluator = DistributedEvaluator(
        model,
        types,
        box,
        devices=[DEVICE] * partitions,
        charge_spin=[1.0, 0.0],
        charge_filter=model.charge_filter,
        compute_virial=True,
        memory_headroom=None,
    )
    evaluator(xyz)
    for key in ("energy", "force", "virial", "charge"):
        np.testing.assert_allclose(
            np.asarray(evaluator.results[key]).reshape(-1),
            reference[key].detach().cpu().numpy().reshape(-1),
            atol=1e-8,
            rtol=1e-8,
        )
    assert np.asarray(evaluator.results["charge"]).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("filtered", [False, True])
def test_md_rejects_a_fully_closed_charged_frame(filtered):
    """Both atoms of a charged dimer in contact: no atom is left to carry
    the charge, and the run stops at once."""
    from ase import Atoms

    from deepmd_lr.nvalchemi import MDInstabilityError, VelocityVerlet

    model = build()
    xyz = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
    atoms = Atoms("OH", positions=xyz, cell=np.eye(3) * 14, pbc=True)
    evaluator = DistributedEvaluator(
        model,
        np.array([0, 1]),
        atoms.cell.array,
        devices=[DEVICE, DEVICE],
        charge_spin=[1.0, 0.0],
        charge_filter=(100.0, 1.0) if filtered else None,
        memory_headroom=None,
    )
    md = VelocityVerlet(evaluator, atoms, timestep=0.1, logfile=None)
    with pytest.raises(MDInstabilityError, match="non-finite energy"):
        md.run(1)
    assert md.nsteps == 0


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_the_md_step_reads_the_host_no_more_often(compress, filtered):
    """The shield is arithmetic on the device: a step with it makes the same
    number of downloads as one without (`tests/test_sync.py`)."""
    from .test_compress import build32
    from .test_sync import assert_downloads, count_syncs, system

    if compress and not op_available():
        pytest.skip("compiled DPA4C compression operator required")
    coord, atype, cell = system()
    model = build32(long_range=True)
    model.set_charge_shield([0.6, 0.85])
    evaluator = DistributedEvaluator(
        model,
        atype,
        cell,
        devices=[DEVICE],
        memory_headroom=None,
        compress=compress,
        charge_spin=[1.0, 0.0] if filtered else None,
        charge_filter=(100.0, 1.0) if filtered else None,
    )
    assert_downloads(count_syncs(evaluator, coord), 1 if compress else 2)
