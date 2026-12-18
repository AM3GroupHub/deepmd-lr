# SPDX-License-Identifier: MIT
"""The order in which a partitioned step queues its work.

Several devices overlap only if each has its work before it is needed, and
two things decide that: a cross-device copy runs on the *source* device's
stream, behind whatever was queued there before it, and one host thread
queues every device in turn. One GPU cannot show the overlap, so what is
pinned here is the order itself.

What is pinned:
- **Every search before any forward**: each device builds its neighbour list
  while the host queues the forwards of the devices before it.
- **The rows from the gather device before any backward**: the ``dE/dq`` of
  every partition's atoms leaves the gather device before that device is
  given the first partition's backward, behind which it would otherwise
  wait.
- **A partition is sent its own rows**: the atoms it holds, in node order,
  rather than every atom; a graph built from them is the graph built from the
  whole system, and a partition on the gather device is sent nothing.
- **The heads run on the owned atoms**: the energy head and the charge head
  of a partition are given its owned nodes' rows of the descriptor, not its
  ghosts'; the whole system on one device is given every atom, as before.
"""

import numpy as np
import pytest
import torch
from deepmd.pt_expt.utils.env import DEVICE

from deepmd_lr.model.lr_model import LongRangeEnergyModel
from deepmd_lr.nvalchemi import driver, evaluate_partitioned, partition_system
from deepmd_lr.nvalchemi.nlist import GpuNeighborList

from .test_dpa4 import roughened
from .test_joint_model import build, frame

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine runs on GPU"
)

RCUT = 6.0


@pytest.fixture(scope="module")
def host():
    """Coordinates, types and cell of a box big enough to partition."""
    return tuple(t[0].cpu().numpy() for t in frame(n_mol=40, box=16.0))


def logged(monkeypatch, log: list, owner, name: str, label: str) -> None:
    """Append ``label`` to ``log`` at every call of ``owner.name``."""
    original = getattr(owner, name)

    def wrapper(*args, **kwargs):
        log.append(label)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapper)


class TestLaunchOrder:
    @pytest.mark.parametrize("long_range", [False, True])
    @pytest.mark.parametrize("n", [2, 4])
    def test_every_search_is_queued_before_any_forward(
        self, monkeypatch, host, long_range, n
    ):
        model = roughened(build(long_range=long_range))
        log: list = []
        logged(monkeypatch, log, GpuNeighborList, "search", "search")
        logged(
            monkeypatch,
            log,
            LongRangeEnergyModel,
            "forward_common_lower_graph",
            "forward",
        )
        evaluate_partitioned(
            model, *host, n_partitions=n, devices=[DEVICE] * n, merge_backward=True
        )
        assert log == ["search"] * n + ["forward"] * n

    @pytest.mark.parametrize("born", [False, True])
    @pytest.mark.parametrize("n", [2, 4])
    def test_the_rows_leave_before_any_backward(self, monkeypatch, host, born, n):
        model = roughened(build())
        log: list = []
        logged(monkeypatch, log, driver, "_sent_ahead", "sent")
        logged(monkeypatch, log, driver, "scatter_edge_gradient", "backward")
        out = evaluate_partitioned(
            model,
            *host,
            n_partitions=n,
            devices=[DEVICE] * n,
            compute_born=born,
            merge_backward=True,
        )
        assert log == ["sent"] + ["backward"] * n
        assert float(out["force"].abs().max()) > 1e-3

    def test_the_rows_are_every_partition_s_own(self, host):
        """``_sent_ahead`` hands partition ``k`` the derivatives of the atoms
        it owns, in its own order, on its own device."""
        coord, atype, cell = host
        model = roughened(build())
        parts = partition_system(coord, cell, RCUT, 3)
        run = driver._prepared(
            model,
            coord,
            atype,
            cell,
            3,
            [DEVICE] * 3,
            (True,) * 3,
            torch.float64,
            parts,
            {},
            False,
        )
        rng = np.random.default_rng(0)
        dE_dq = torch.as_tensor(rng.normal(size=len(coord)), device=DEVICE)

        class Item:
            envelope = dipole = quadrupole = polarizability = None

            def __init__(self, part):
                self.part = part
                self.raw = torch.zeros(part.n_owned, dtype=torch.float32, device=DEVICE)

        sent = driver._sent_ahead(
            run, [Item(part) for part in parts], dE_dq, None, (None, None, None)
        )
        for part, (weights, through, slopes) in zip(parts, sent, strict=True):
            assert weights.dtype == torch.float32
            assert through is None and slopes == (None, None, None)
            np.testing.assert_allclose(
                weights.cpu().numpy(), dE_dq.cpu().numpy()[part.owned], rtol=1e-6
            )


class TestRowsOfAPartition:
    def test_a_graph_from_its_own_rows_is_the_graph_from_every_atom(self, host):
        coord, atype, cell = host
        whole = torch.as_tensor(coord, device=DEVICE)
        for part in partition_system(coord, cell, RCUT, 4, skin=1.0):
            ids = part.views(DEVICE)["ids"]
            assert ids.shape[0] == part.n_node < 4 * len(coord)
            graphs = []
            for rows in (None, whole[ids]):
                graph, node_type, node_coord = driver.partition_graph(
                    part, coord, atype, RCUT, DEVICE, rows=rows
                )
                # The list fills a row in whatever order its kernel found the
                # neighbours, so the edges are compared in a fixed one; a node
                # set carries its images explicitly, so a pair names one edge.
                index = graph.edge_index[:, graph.edge_mask]
                order = torch.argsort(index[1] * part.n_node + index[0])
                graphs.append(
                    tuple(
                        t.detach().clone()
                        for t in (
                            node_type,
                            node_coord,
                            index[:, order],
                            graph.edge_vec[graph.edge_mask][order],
                        )
                    )
                )
            assert graphs[0][2].shape[1] > 0
            for a, b in zip(*graphs, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_only_a_partition_on_another_device_is_sent_rows(self, host):
        """A partition on the gather device gathers from the coordinates that
        are already there; one elsewhere gets its nodes' rows, and nothing
        more. (The CPU stands in for a second device: nothing is evaluated.)"""
        coord, atype, cell = host
        model = roughened(build())
        parts = partition_system(coord, cell, RCUT, 2, skin=1.0)
        run = driver._prepared(
            model,
            coord,
            atype,
            cell,
            2,
            [DEVICE, "cpu"],
            (True,) * 3,
            torch.float64,
            parts,
            {},
            False,
        )
        assert run.rows[0] is None
        there = run.rows[1]
        assert there.device.type == "cpu" and there.shape == (parts[1].n_node, 3)
        np.testing.assert_array_equal(there.numpy(), coord[parts[1].global_ids()])

    def test_the_node_offsets_are_one_array(self, host):
        """``owned_shift`` and ``shift`` are views of ``node_shift``, so a new
        cell written through them is the node set's new offsets."""
        coord, _, cell = host
        part = partition_system(coord + 2 * cell[1], cell, RCUT, 2)[0]
        v = part.views(DEVICE)
        both = torch.cat([v["owned_shift"], v["shift"]])
        torch.testing.assert_close(v["node_shift"], both, rtol=0, atol=0)
        assert float(v["owned_shift"].abs().max()) > 1.0
        stretched = torch.as_tensor(cell * 1.01, device=DEVICE)
        part.set_cell_device(stretched)
        images = torch.cat([v["owned_image"], v["ghost_image"]])
        torch.testing.assert_close(v["node_shift"], images @ stretched)


class TestHeadsOnOwnedAtoms:
    @staticmethod
    def rows_seen(monkeypatch, model) -> dict:
        """How many nodes each head was given, per call, by head."""
        from deepmd_lr.model.lr_model import backbone

        heads = {"energy": backbone(model).fitting_net, "charge": model.charge_fitting}
        seen = {name: [] for name in heads}
        for name, head in heads.items():
            original = type(head).call_graph

            def spy(self, descriptor, atype, *args, _o=original, _n=name, **kwargs):
                if self is heads[_n]:
                    seen[_n].append((descriptor.shape[0], atype.shape[0]))
                return _o(self, descriptor, atype, *args, **kwargs)

            monkeypatch.setattr(type(head), "call_graph", spy)
        return seen

    @pytest.mark.parametrize("merged", [True, False])
    def test_a_partition_s_heads_see_its_owned_nodes(self, monkeypatch, host, merged):
        coord, atype, cell = host
        model = roughened(build())
        parts = partition_system(coord, cell, RCUT, 3, skin=1.0)
        assert all(part.n_node > 2 * part.n_owned for part in parts)
        # The model's own forward: no partitions, no ghosts, every atom.
        whole = frame(n_mol=40, box=16.0)
        serial = model(*whole[:2], box=whole[2])
        seen = self.rows_seen(monkeypatch, model)
        out = evaluate_partitioned(
            model,
            coord,
            atype,
            cell,
            devices=[DEVICE] * 3,
            partitions=parts,
            compute_virial=True,
            merge_backward=merged,
        )
        owned = [(part.n_owned, part.n_owned) for part in parts]
        assert seen == {"energy": owned, "charge": owned}
        for key in ("energy", "force", "charge"):
            reference = serial[key][0].detach().reshape(out[key].shape)
            difference = float((out[key].detach() - reference).abs().max())
            assert difference < 1e-9, (key, difference)

    def test_one_device_gives_the_heads_every_atom(self, monkeypatch, host):
        from deepmd_lr.nvalchemi.partition import whole_system

        coord, atype, cell = host
        model = roughened(build())
        seen = self.rows_seen(monkeypatch, model)
        evaluate_partitioned(
            model,
            coord,
            atype,
            cell,
            devices=[DEVICE],
            partitions=[whole_system(len(coord), True, cell)],
            merge_backward=True,
        )
        n = len(coord)
        assert seen == {"energy": [(n, n)], "charge": [(n, n)]}

    def test_the_ghosts_rows_of_the_energy_head_are_zeros(self):
        """What the lower's ownership mask would have made of them."""
        from deepmd_lr.model.lr_model import backbone

        model = roughened(build())
        fitting = backbone(model).fitting_net
        rng = np.random.default_rng(1)
        descriptor = torch.as_tensor(
            rng.normal(size=(7, fitting.dim_descrpt)),
            dtype=next(fitting.parameters()).dtype,
            device=DEVICE,
        )
        types = torch.as_tensor([0, 1, 1, 0, 1, 1, 0], device=DEVICE)
        every = fitting.call_graph(descriptor, types)
        with model._fitting_owned_nodes(4):
            leading = fitting.call_graph(descriptor, types)
        assert "call_graph" not in vars(fitting)
        assert every.keys() == leading.keys()
        for key, value in every.items():
            assert leading[key].shape == value.shape
            torch.testing.assert_close(leading[key][:4], value[:4], rtol=1e-6, atol=0)
            assert float(leading[key][4:].abs().max()) == 0.0
            assert float(value[4:].abs().max()) > 0.0
