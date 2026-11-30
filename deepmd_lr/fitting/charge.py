# SPDX-License-Identifier: MIT
"""Environment-dependent partial charges for the long-range term.

DPA4C takes the *total* charge of a frame as an input condition (see
``deepmd.utils.charge_state``); it emits no per-atom charges. PME needs
per-atom charges, so this module adds a second head on the shared descriptor
that predicts them.

Where the total-charge constraint is applied, and why not here
--------------------------------------------------------------
Physically the charges must satisfy :math:`\\sum_i q_i = Q_\\text{total}`.
That constraint is a per-frame reduction, and a fitting net cannot express it:
on the graph route ``call_graph`` receives the flat node axis ``(N,)`` with no
frame structure at all -- it reuses the dense forward by treating each node as
its own single-atom frame -- so it cannot tell which atoms share a frame, and
``charge_spin`` is never passed to a fitting in the first place.

So the head here predicts *raw* charges, and :func:`project_to_total_charge`
is applied one level up, at the model, where both the frame structure and
``charge_spin`` are available. Keeping the projection a separate pure function
also makes it testable on its own, independently of any network.
"""

import math
from typing import (
    Any,
)

import array_api_compat
import torch
from deepmd.dpmodel.array_api import (
    Array,
)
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

#: Name of the per-atom variable this head produces, and the key it is
#: registered and serialized under.
CHARGE_VAR_NAME = "charge"


def resolve_charge_spin(
    model: Any,
    charge_spin: Any,
    nf: int,
    ref: torch.Tensor,
) -> torch.Tensor | None:
    """Resolve explicit/default frame conditions on the caller's device."""
    if charge_spin is None:
        charge_spin = model.get_default_chg_spin()
    if charge_spin is None:
        return None
    condition = torch.as_tensor(charge_spin, dtype=ref.dtype, device=ref.device)
    if condition.numel() not in (2, 2 * nf):
        raise ValueError(
            "charge_spin must hold one [charge, multiplicity] pair per frame"
        )
    condition = condition.reshape(-1, 2).expand(nf, 2)
    # A compressed DPA4C reads the charge state baked into its tables and
    # ignores the runtime condition; a request that differs would be honoured
    # by the projection and silently dropped by the descriptor.
    folded = getattr(model, "_compressed_charge_spin", None)
    if folded is not None and not torch.equal(
        condition, condition.new_tensor(folded).expand_as(condition)
    ):
        raise ValueError(
            f"charge_spin {condition[0].tolist()} differs from the state "
            f"{list(folded)} folded into the compressed tables, which the "
            "kernel reads instead of the runtime condition. Compress with "
            "charge_spin set to this run's state, or run uncompressed."
        )
    return condition


def projection_shift(
    charge: torch.Tensor, raw_charge: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    """The uniform shift the total-charge projection applied, per frame.

    :func:`project_to_total_charge` adds the same amount to every real atom
    of a frame, ``(Q - sum_j raw_j) / N``; this returns it, shape ``(nf,)``,
    measured from the two charge sets so it holds for any mask. It is the
    per-atom gap between the raw and the projected charges, and the quantity
    the ``ener_lr`` loss penalises (:mod:`deepmd_lr.loss` says why).

    ``mask`` may be a weight in [0, 1] rather than a boolean, as the
    projection's may: with ``q_i = w_i (raw_i + shift)`` the shift is
    ``sum_i (q_i - w_i raw_i) / sum_i w_i`` over the atoms that carry weight.

    With a softness the deficit is not shared equally, and this stays what it
    measures, the deficit per atom ``(Q - sum_i w_i raw_i) / sum_i w_i``;
    :func:`equilibration_delta` gives what each unit of softness received.
    """
    if mask is None:
        return (charge - raw_charge).mean(dim=-1)
    weight = mask.to(charge.dtype)
    carried = ((charge - raw_charge * weight) * (weight > 0)).sum(dim=-1)
    total = weight.sum(dim=-1)
    return torch.where(
        total > 0, carried / torch.where(total > 0, total, torch.ones_like(total)), 0.0
    )


def _known_neutral(total_charge: Any) -> bool:
    """Whether the total charge is the plain number zero, known without
    asking a device: a tensor's value is not looked at."""
    return not hasattr(total_charge, "shape") and total_charge == 0


def check_charge_filter(charge_filter: Any) -> tuple[float, float] | None:
    """Validate ``charge_filter = (c_t, delta)``: finite, ``0 < delta <= c_t``.

    ``None`` and ``False`` both return None (no filter)."""
    if charge_filter is None or charge_filter is False:
        return None
    try:
        c_t, delta = (float(x) for x in charge_filter)
    except (TypeError, ValueError):
        raise ValueError("charge_filter must be a pair (c_t, delta)") from None
    if not (math.isfinite(c_t) and math.isfinite(delta) and 0.0 < delta <= c_t):
        raise ValueError(
            f"charge_filter needs finite 0 < delta <= c_t, got c_t={c_t}, delta={delta}"
        )
    return c_t, delta


def charge_filter_weight(
    charge: torch.Tensor, c_t: float, delta: float
) -> torch.Tensor:
    """The filter's weight: 0 for ``|q| <= c_t - delta``, 1 for ``|q| >= c_t + delta``,
    and ``35 u^4 - 84 u^5 + 70 u^6 - 20 u^7`` between, with
    ``u = (|q| - c_t + delta) / (2 delta)`` -- C^3 at both ends."""
    u = torch.clamp((charge.abs() - (c_t - delta)) / (2.0 * delta), 0.0, 1.0)
    u2 = u * u
    return u2 * u2 * (35.0 - 84.0 * u + 70.0 * u2 - 20.0 * u2 * u)


def filter_charges(
    charge: torch.Tensor,
    total_charge: Any,
    charge_filter: tuple[float, float],
    mask: torch.Tensor | None = None,
    *,
    fallback_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Switch small charges off, smoothly, and restore the total on the rest.

    Used in training and inference when configured on the model, or as a
    simulation override. Below a threshold an atom's charge is exactly zero,
    so a bulk whose atoms each carry a little charge carries none.

    With ``x = |q_i|`` and ``u = (x - c_t + delta) / (2 delta)`` clipped to
    [0, 1], the weight is

    .. math:: y_i = 35 u^4 - 84 u^5 + 70 u^6 - 20 u^7,

    exactly 0 for ``|q| <= c_t - delta``, exactly 1 for ``|q| >= c_t + delta``,
    and C^3 in between, so forces and the Hessian stay continuous. The frame's
    total charge is then restored on the atoms that keep charge, in proportion
    to their weight,

    .. math:: q'_i = y_i q_i + y_i (Q - \sum_j y_j q_j) / \sum_j y_j ,

    so an atom switched off stays exactly at zero. A frame with no atom left
    above the threshold spreads ``Q`` uniformly, as the plain projection does,
    or according to ``fallback_weight`` when the projection was weighted.

    ``charge`` is ``(nf, nloc)`` and already satisfies the total; ``mask``
    marks the real atoms. Differentiable, so autograd carries the filter into
    the charge-response force. ``fallback_weight`` is the full weight passed
    to the projection, including zeros for padding and excluded atoms. It
    affects only the fallback, so the surviving charges are not reweighted.
    """
    dtype = charge.dtype
    weight = torch.ones_like(charge) if mask is None else mask.to(dtype)
    y = charge_filter_weight(charge, *charge_filter) * weight
    kept = y * charge
    if not hasattr(total_charge, "shape"):
        total = torch.full(
            charge.shape[:-1], float(total_charge), dtype=dtype, device=charge.device
        )
    else:
        total = torch.as_tensor(total_charge, dtype=dtype, device=charge.device)
        total = total.reshape(-1).expand(charge.shape[0])
    deficit = total - kept.sum(dim=-1)
    y_sum = y.sum(dim=-1)
    # A known neutral total makes every empty-filter fallback exactly zero.
    # Keep that common path independent of the envelope's autograd graph.
    if fallback_weight is None or _known_neutral(total_charge):
        n_real = torch.clamp(weight.sum(dim=-1), min=1.0)
    else:
        weight = fallback_weight.to(dtype)
        n_real = weight.sum(dim=-1)
        n_real = torch.where(n_real > 0, n_real, torch.ones_like(n_real))
    any_kept = y_sum > 0
    share = torch.where(
        any_kept[:, None],
        y / torch.where(any_kept, y_sum, torch.ones_like(y_sum))[:, None],
        weight / n_real[:, None],
    )
    return kept + share * deficit[:, None]


def charge_mask(model: Any, atype: torch.Tensor) -> torch.Tensor:
    """Atoms eligible to carry charge, including fitting-type exclusions."""
    mask = model.atomic_model.make_atom_mask(atype).bool()
    for atom_type in model.charge_fitting.exclude_types:
        mask = mask & (atype != atom_type)
    return mask


def project_to_total_charge(
    raw_charge: Array,
    total_charge: Array | float = 0.0,
    mask: Array | None = None,
    softness: Array | None = None,
) -> Array:
    r"""Shift raw per-atom charges so each frame carries its total charge.

    .. math::
        q_i = \tilde q_i + \frac{Q_\text{total} - \sum_j \tilde q_j}{N}

    The deficit is spread uniformly over the real atoms of the frame. This is
    the cheapest constraint that is exact, differentiable everywhere, and
    permutation-equivariant -- an important combination, because the charges
    are trained through the PME energy and any non-differentiable projection
    (clamping, rounding, a hard renormalization by division) would either
    block gradients or bias them.

    With a ``softness`` (:mod:`deepmd_lr.fitting.softness`) the deficit is
    shared in proportion to it instead, ``q_i = w_i (raw_i + s_i delta)`` with
    ``delta = (Q - sum_j w_j raw_j) / sum_j w_j s_j``: the closed-form charge
    equilibration. Equal softness everywhere is the uniform projection.

    Note the constraint is enforced *exactly*, not as a penalty term: a
    penalty would let a frame drift off-neutral during training, and a
    non-neutral cell makes the Ewald reciprocal sum conditionally convergent,
    which is exactly the pathology the term is meant to avoid.

    Parameters
    ----------
    raw_charge
        Unconstrained per-atom charges, shape ``(nf, nloc)``.
    total_charge
        Target total charge per frame: a scalar applied to every frame, or an
        array of shape ``(nf,)``. Defaults to 0.0 (neutral).
    mask
        Optional ``(nf, nloc)`` mask of real atoms; falsy entries are treated
        as padding, take no share of the deficit, and are returned as zero.
        ``None`` means every atom is real. A weight in [0, 1] is taken as it
        is, ``q_i = w_i (raw_i + shift)`` with the shift fixed by the total:
        that is how the short-contact envelope switches an atom's charge off
        (:mod:`deepmd_lr.zbl`), smoothly and whatever offset the raw charges
        carry.
    softness
        Optional ``(nf, nloc)`` positive weights of each atom's share of the
        deficit. ``None`` shares it equally.

    Returns
    -------
    Array
        Constrained charges, shape ``(nf, nloc)``. Summing over ``nloc``
        reproduces ``total_charge`` for frames with nonzero total weight.
        Floating weights that are all zero cannot carry a nonzero total:
        that frame returns NaN charges. Neutral frames and all-padding
        boolean masks still return zeros. No device-to-host check is needed.
    """
    xp = array_api_compat.array_namespace(raw_charge)
    dtype = raw_charge.dtype

    if mask is None:
        weight = xp.ones_like(raw_charge)
    else:
        weight = xp.astype(mask, dtype)

    # Padding atoms must not contribute to the sum they are being corrected by.
    masked = raw_charge * weight
    current = xp.sum(masked, axis=-1)  # (nf,)
    # What takes the deficit: the real atoms equally, or by their softness.
    share = weight if softness is None else weight * xp.astype(softness, dtype)
    capacity = xp.sum(share, axis=-1)  # (nf,)

    target = total_charge
    if not hasattr(target, "shape"):
        target = xp.full_like(current, target)
    else:
        target = xp.astype(xp.reshape(target, (-1,)), dtype)

    # Keep empty neutral/padding frames differentiable with a safe denominator.
    safe = xp.where(capacity > 0, capacity, xp.ones_like(capacity))
    empty = xp.zeros_like(capacity)
    if (
        mask is not None
        and xp.isdtype(mask.dtype, "real floating")
        and not _known_neutral(total_charge)
    ):
        # A closed envelope cannot carry Q != 0. Fail through non-finite
        # outputs (as ZBL contact overflow does), without synchronizing CUDA.
        empty = xp.where(target == 0, empty, xp.full_like(empty, float("nan")))
    shift = xp.where(capacity > 0, (target - current) / safe, empty)

    if softness is None:
        return (raw_charge + shift[..., None]) * weight
    return (raw_charge + xp.astype(softness, dtype) * shift[..., None]) * weight


def equilibration_delta(
    charge: torch.Tensor,
    raw_charge: torch.Tensor,
    mask: torch.Tensor | None,
    softness: torch.Tensor | None = None,
) -> torch.Tensor:
    """The deficit per unit softness the projection shared out, ``(nf,)``.

    With ``q_i = w_i (raw_i + s_i delta)`` this is ``delta = sum_i (q_i - w_i
    raw_i) / sum_i w_i s_i``, measured from the two charge sets as
    :func:`projection_shift` measures the shift. Without a softness it is that
    shift. The Born tensor and the short-contact gradient hold it fixed.
    """
    if softness is None:
        return projection_shift(charge, raw_charge, mask)
    weight = torch.ones_like(charge) if mask is None else mask.to(charge.dtype)
    carried = ((charge - raw_charge * weight) * (weight > 0)).sum(dim=-1)
    capacity = (weight * softness.to(charge.dtype)).sum(dim=-1)
    return torch.where(
        capacity > 0,
        carried / torch.where(capacity > 0, capacity, torch.ones_like(capacity)),
        0.0,
    )


class ChargeFittingNetDP(InvarFitting):
    # Compose rather than replace the base documentation, matching how
    # EnergyFittingNet extends InvarFitting.
    __doc__ = r"""Fit raw per-atom partial charges.

        :math:`\tilde q_i = F_\theta(\mathcal D_i)`.

        The output is deliberately unconstrained; the total-charge constraint is
        applied by :func:`project_to_total_charge` at the model level, for the
        reasons given in this module's docstring.

        """ + (InvarFitting.__doc__ or "")

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        # Mutable defaults mirror deepmd's own fitting signatures verbatim
        # (InvarFitting, EnergyFittingNet); matching them keeps this head
        # drop-in wherever a built-in fitting is accepted.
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
            var_name=CHARGE_VAR_NAME,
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
        """Serialize, tagging the wire format with this fitting's own type."""
        return {**super().serialize(), "type": CHARGE_VAR_NAME}

    @classmethod
    def deserialize(cls, data: dict) -> "ChargeFittingNetDP":
        """Drop the fields this subclass fixes, then defer to the base.

        ``var_name`` and ``dim_out`` are constants of this class, not
        constructor arguments, so they must be removed before the base
        deserializer forwards the dict as keyword arguments -- otherwise they
        collide with the values ``__init__`` passes up.

        Everything else is left alone deliberately: ``@class``, ``type``,
        ``@variables`` and ``nets`` are popped by ``GeneralFitting``, and
        ``@version`` is checked by ``InvarFitting``. Popping ``type`` here
        would starve that base pop, which has no default and raises KeyError.
        """
        data = data.copy()
        data.pop("var_name", None)
        data.pop("dim_out", None)
        return super().deserialize(data)


@BaseFitting.register(CHARGE_VAR_NAME)
@torch_module
class ChargeFittingNet(ChargeFittingNetDP):
    """PyTorch (pt_expt) binding of :class:`ChargeFittingNetDP`."""
