# SPDX-License-Identifier: MIT
"""Forces and the virial from one gradient on the edge vectors.

Everything this package differentiates through the descriptor -- the atomic
energies, the charges, the moments -- depends on the positions through the
edge vectors of a neighbour graph alone. One backward onto those vectors is
therefore enough for the force and the virial of any sum of such terms, and
DeePMD-kit already has the operator that turns that gradient into them. This
module is the one place that picks it: the fused CUDA scatter when the graph
carries its CSR views and nothing has to be differentiated again, the
array-API scatter otherwise (training, a graph without the views, a CPU).
"""

from typing import (
    Any,
)

import torch
from deepmd.dpmodel.utils.neighbor_graph.derivatives import (
    edge_force_virial,
)
from deepmd.kernels.cuda.edge_force_virial import (
    edge_force_virial as fused_edge_force_virial,
)
from deepmd.kernels.cuda.edge_force_virial import (
    op_available as fused_scatter_available,
)
from deepmd.kernels.utils import (
    cuda_infer_level,
)

__all__ = ["scatter_edge_gradient"]


def scatter_edge_gradient(
    g_e: torch.Tensor,
    graph: Any,
    n_cap: int,
    *,
    differentiable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The force on every node and the virial of every frame from ``g_e``,
    the gradient of an energy with respect to ``graph.edge_vec``.

    Parameters
    ----------
    g_e
        ``(E, 3)``, in the dtype of ``graph.edge_vec``.
    graph
        The ``NeighborGraph`` the energy was evaluated on. An edge vector is
        ``r_src - r_dst``, so an edge pulls its two ends by ``-g_e`` and
        ``+g_e``, and deforms with the cell as its vector does.
    n_cap
        Nodes on the graph's node axis.
    differentiable
        Whether the result is differentiated again (training): the array-API
        scatter keeps the graph, the fused operator does not.

    Returns
    -------
    force
        ``(n_cap, 3)``: minus the gradient with respect to the nodes.
    virial
        ``(nf, 3, 3)``, in DeePMD-kit's ``energy_derv_c_redu`` convention.
    """
    views = (
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
    )
    if (
        not differentiable
        and cuda_infer_level() >= 1
        and all(view is not None for view in views)
        and fused_scatter_available()
    ):
        force, _, virial, _ = fused_edge_force_virial(
            g_e,
            graph.edge_vec,
            graph.edge_index,
            graph.edge_mask,
            *views,
            graph.n_node,
            graph.edge_vec.new_empty(0),
            n_cap,
            False,
        )
        return force, virial
    force, _, virial = edge_force_virial(
        g_e,
        graph.edge_vec,
        graph.edge_index,
        graph.edge_mask,
        graph.n_node,
        node_capacity=n_cap,
    )
    return force, virial
