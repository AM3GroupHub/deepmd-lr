# SPDX-License-Identifier: MIT
"""Scatter an edge-energy gradient using DeePMD-kit's force/virial operators.

Use the fused operator for inference with CSR views; retain the array-API
autograd path for training and graphs without those views.
"""

from typing import (
    Any,
)

import torch
from deepmd.dpmodel.utils.neighbor_graph.derivatives import (
    edge_force_virial,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    edge_force_virial as fused_edge_force_virial,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    op_available as fused_scatter_available,
)
from deepmd.pt_expt.kernels.utils import (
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
    """Return node forces ``(n_cap, 3)`` and frame virials ``(nf, 3, 3)``.

    ``g_e = dE/d(graph.edge_vec)`` has shape ``(E, 3)`` and the vectors'
    dtype. With ``edge_vec = r_src - r_dst``, each edge contributes ``-g_e``
    to its source and ``+g_e`` to its destination. The virial follows
    DeePMD-kit's ``energy_derv_c_redu`` convention. ``differentiable=True``
    preserves the graph for training's second backward.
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
