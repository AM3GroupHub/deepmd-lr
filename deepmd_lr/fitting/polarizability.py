# SPDX-License-Identifier: MIT
r"""Atomic polarizabilities for the induced dipoles
(:mod:`deepmd_lr.lr.induced`).

An invariant fitting net predicts, for every atom, one number :math:`a_i`
and, for an anisotropic polarizability, one coefficient per ``l = 2`` channel
of the descriptor:

.. math::
    \alpha_i = s\,a_i \quad\text{(isotropic)}, \qquad
    \alpha_i = s\Bigl(a_i\,\mathbf 1
        + \frac1{C_2}\sum_c b_c(\mathcal D_i)\,X^{(2)}_{i,c}\Bigr)
    \quad\text{(anisotropic)}

with :math:`s` the fixed ``alpha_scale``. The tensor is symmetric and turns
with the frame by construction. ``positive`` squares the scaled value:
:math:`\alpha_i^2`, or :math:`\alpha_i\alpha_i^\mathsf{T}` for a tensor, as
mace-er and eSEN-ER do. In e angstrom^2/V.
"""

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
POLARIZABILITY_VAR_NAME = "polarizability"

#: What multiplies the head's output by default, in e angstrom^2/V.
DEFAULT_ALPHA_SCALE = 0.01


def polarizability_from(
    coefficient: torch.Tensor,
    tensors: torch.Tensor | None,
    scale: float,
    positive: bool,
) -> torch.Tensor:
    """Polarizabilities ``(N,)``, or ``(N, 3, 3)`` with ``tensors``, the
    descriptor's ``l = 2`` features ``(N, 3, 3, C_2)``, from the head's
    coefficients ``(N, 1)`` or ``(N, 1 + C_2)``."""
    isotropic = scale * coefficient[:, 0]
    if tensors is None:
        return isotropic * isotropic if positive else isotropic
    eye = torch.eye(3, dtype=coefficient.dtype, device=coefficient.device)
    matrix = isotropic[:, None, None] * eye + torch.einsum(
        "nc,nabc->nab",
        scale * coefficient[:, 1:] / tensors.shape[-1],
        tensors.to(coefficient),
    )
    return matrix @ matrix.transpose(1, 2) if positive else matrix


class PolarizabilityFittingNetDP(InvarFitting):
    __doc__ = r"""Fit the atomic polarizabilities of the induced dipoles.

        One output for the isotropic part and, with ``anisotropic``, one per
        ``l = 2`` channel of the descriptor (``channels`` of them).

        """ + (InvarFitting.__doc__ or "")

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        anisotropic: bool = True,
        channels: int = 0,
        alpha_scale: float = DEFAULT_ALPHA_SCALE,
        positive: bool = False,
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
        self.anisotropic = bool(anisotropic)
        self.channels = int(channels) if self.anisotropic else 0
        if self.anisotropic and self.channels < 1:
            raise ValueError(
                "an anisotropic polarizability needs the descriptor's l = 2 "
                f"channels, got channels = {channels!r}"
            )
        if not float(alpha_scale) > 0.0:
            raise ValueError(
                f"induced_dipole.alpha_scale must be positive, got {alpha_scale!r}"
            )
        self.alpha_scale = float(alpha_scale)
        self.positive = bool(positive)
        super().__init__(
            var_name=POLARIZABILITY_VAR_NAME,
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=1 + self.channels,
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

    @property
    def lmax(self) -> int:
        """The highest degree of the descriptor's features the head reads."""
        return 2 if self.anisotropic else 0

    def serialize(self) -> dict:
        return {
            **super().serialize(),
            "type": POLARIZABILITY_VAR_NAME,
            "anisotropic": self.anisotropic,
            "channels": self.channels,
            "alpha_scale": self.alpha_scale,
            "positive": self.positive,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "PolarizabilityFittingNetDP":
        """``var_name`` and ``dim_out`` are constants of this class, as in
        :class:`~deepmd_lr.fitting.charge.ChargeFittingNetDP`."""
        data = data.copy()
        data.pop("var_name", None)
        data.pop("dim_out", None)
        return super().deserialize(data)


@BaseFitting.register(POLARIZABILITY_VAR_NAME)
@torch_module
class PolarizabilityFittingNet(PolarizabilityFittingNetDP):
    """PyTorch (pt_expt) binding of :class:`PolarizabilityFittingNetDP`."""
