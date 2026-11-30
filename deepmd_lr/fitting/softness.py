# SPDX-License-Identifier: MIT
r"""How a frame's total-charge deficit is shared out: a learned softness.

The charge head's raw charges :math:`r_i` rarely sum to the frame's total
charge :math:`Q`, and the projection adds the deficit back. Without this head
every atom takes an equal share. With it every atom takes a share in
proportion to a softness :math:`s_i > 0` predicted from its environment:

.. math::
    q_i = w_i \bigl(r_i + s_i \delta\bigr),
    \qquad
    \delta = \frac{Q - \sum_j w_j r_j}{\sum_j w_j s_j},

with :math:`w_i` the mask and the short-contact envelope. In the language of
charge equilibration :math:`r_i = -\chi_i / \eta_i` and :math:`s_i = 1/\eta_i`:
this is the closed-form solution of a charge equilibration whose energy has
no Coulomb coupling between atoms, the scheme QET calls LQeq
(arXiv:2511.07249). It costs two sums per frame and no reciprocal-space
evaluation. A soft atom (a metal's, say) takes up the charge a frame gains or
loses; a hard one keeps what the charge head gave it.

Only ratios of softness matter: scaling every :math:`s_i` by one factor
leaves the charges unchanged. The head is therefore learned from frames where
the deficit is not zero, such as charged frames. The ``ener_lr`` loss drives
the deficit of neutral frames to zero, so there the head receives little
signal and the projection stays close to the uniform one.

The head's output :math:`o_i` becomes :math:`s_i = \operatorname{softplus}(o_i
+ c) + s_\text{min}`, with :math:`c` chosen so that :math:`o_i = 0` gives
:math:`s_i = 1`. A new head starts with its output layer at zero
(:func:`zero_output_layer`): every softness is 1, the uniform projection, so
adding the head changes nothing until it has learned something.
"""

import math
from typing import (
    Any,
)

import torch
from deepmd.dpmodel.common import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.fitting.base_fitting import (
    BaseFitting,
)

#: The name of the head's output, and of its fitting type.
SOFTNESS_VAR_NAME = "softness"

#: The smallest softness. It keeps the sum the deficit is divided by away from
#: zero, and bounds the ratio of two atoms' shares at about 1/SOFTNESS_FLOOR.
SOFTNESS_FLOOR = 1e-3

#: The shift that makes an output of zero a softness of exactly one.
_ONE = math.log(math.expm1(1.0 - SOFTNESS_FLOOR))


def softness_from_output(output: torch.Tensor) -> torch.Tensor:
    """The softness from the head's output: positive, and 1 at 0."""
    return torch.nn.functional.softplus(output + _ONE) + SOFTNESS_FLOOR


def zero_output_layer(head: torch.nn.Module) -> int:
    """Set the last layer of each of ``head``'s per-type networks to zero, so
    that its output is zero (the head's per-type bias starts at zero too).
    Returns how many tensors were set."""
    params = dict(head.named_parameters())
    depth: dict[str, int] = {}
    for name in params:
        net, sep, rest = name.partition(".layers.")
        if sep:
            depth[net] = max(depth.get(net, -1), int(rest.split(".")[0]))
    zeroed = 0
    with torch.no_grad():
        for name, param in params.items():
            net, sep, rest = name.partition(".layers.")
            if sep and int(rest.split(".")[0]) == depth[net]:
                param.zero_()
                zeroed += 1
    return zeroed


class SoftnessFittingNetDP(InvarFitting):
    __doc__ = r"""Fit every atom's softness, the share it takes of its frame's
        total-charge deficit (see :mod:`deepmd_lr.fitting.softness`).

        One raw output per atom; :func:`softness_from_output` makes it a
        softness.

        """ + (InvarFitting.__doc__ or "")

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        # Mutable defaults mirror deepmd's own fitting signatures verbatim.
        neuron: list[int] = [128, 128, 128],  # noqa: B006
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        rcond: float | None = None,
        trainable: list[bool] | None = None,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        mixed_types: bool = True,
        exclude_types: list[int] = [],  # noqa: B006
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            var_name=SOFTNESS_VAR_NAME,
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=1,
            neuron=neuron,
            resnet_dt=resnet_dt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            rcond=rcond,
            trainable=trainable,
            activation_function=activation_function,
            precision=precision,
            mixed_types=mixed_types,
            exclude_types=exclude_types,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
            **kwargs,
        )

    def serialize(self) -> dict:
        return {**super().serialize(), "type": SOFTNESS_VAR_NAME}

    @classmethod
    def deserialize(cls, data: dict) -> "SoftnessFittingNetDP":
        """``var_name`` and ``dim_out`` are constants of this class, as in
        :class:`~deepmd_lr.fitting.charge.ChargeFittingNetDP`."""
        data = data.copy()
        data.pop("var_name", None)
        data.pop("dim_out", None)
        return super().deserialize(data)


@BaseFitting.register(SOFTNESS_VAR_NAME)
@torch_module
class SoftnessFittingNet(SoftnessFittingNetDP):
    """PyTorch (pt_expt) binding of :class:`SoftnessFittingNetDP`."""
