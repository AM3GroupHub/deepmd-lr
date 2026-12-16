# SPDX-License-Identifier: MIT
"""The ``ener_lr`` loss: DeePMD-kit's energy loss plus a charge-neutrality
term and, optionally, a term on labelled Born effective charges.

Why the term exists
-------------------
The charge head's raw charges are projected onto the frame's total charge
by adding one constant to every atom (``project_to_total_charge``). Any
constant in the raw charges is therefore invisible to the energy, and a
training frame of a single material leaves that material's raw offset free.
A trained C/Si model came out with raw charges of +0.84963 e in bulk diamond
and +0.84664 e in bulk silicon: harmless in each bulk, but at an interface
the projection subtracts their common mean, leaving every C atom slightly
positive and every Si atom slightly negative. That separation grows with
the thickness of the materials, not with the interface area, and the
long-range forces it drives broke MD on the longer cells.

The penalty pins the free constant instead of leaving it to chance. With
``delta_f = (Q_f - sum_i raw_i) / N_f``, the shift the projection applied
to every atom of frame ``f`` (the model's ``charge_projection_shift``), the
term is

    pref_qn * mean_f delta_f^2          (loss_func "mse")
    pref_qn * mean_f |delta_f|          (loss_func "mae")

so the raw charges are driven to satisfy the constraint by themselves and
the projection becomes a small correction. Frames of each material then fix
that material's offset near zero, and offsets can no longer differ between
materials by more than the term allows. Nothing in the architecture changes,
and inference is untouched: the projection still enforces the total charge
exactly.

``pref_qn`` follows DeePMD-kit's schedule, ``limit + (start - limit) *
lr / start_lr``. The term is dimensionless per atom and needs no label.

The Born term
-------------
Energies and forces see the charges only through an energy quadratic in
them, which fixes neither their sign nor much of how they respond to a
displacement. ``pref_bec`` adds, on frames that carry a ``born_charge``
label (``born_charge.npy``, nine numbers per atom, ``[polarization,
displacement]``, in e),

    pref_bec * mean (s Z_model - Z_label)^2        (loss_func "mse")
    pref_bec * mean |s Z_model - Z_label|          (loss_func "mae")

over every atom and component, where ``Z_model`` is the model's own Born
tensor (:mod:`deepmd_lr.born`) and ``s = bec_scale`` the factor between
model and reference charges, ``sqrt(eps_inf)``; it is a setting, not fitted,
so the term fixes the sign and the size of the charges as well as their
response. Frames of a system without the label contribute nothing. The
tensor is differentiated once more for the gradient, as the forces are.

The Hessian term
----------------
``start_pref_h``/``limit_pref_h``, DeePMD-kit's own prefactors, supervise
the Hessian against a ``hessian`` label (``hessian.npy``, ``(3N, 3N)`` per
frame in eV/A^2, e.g. a teacher's) by ``hessian_rows`` random rows per step
rather than all ``3N``: each row is one more backward pass, and a full
Hessian costs ``3N`` of them. The rows are drawn afresh every step, shared by
the frames of the batch (with ``hessian_row_seed`` by a generator of their
own: the same rows at the same step in every run with that seed, and fixed
rows in validation), and the term

    pref_h * mean (H_rows - H_label_rows)^2        (loss_func "mse")

estimates the full Hessian's mean square error without bias. A row has about
as many significant elements whatever the cell size, so this mean over all
``3N`` of them weakens as ``1/N``; ``hessian_norm: "row"`` sums over each row
instead (and averages over rows and frames), ``3N`` times the mean, which
weighs cells of different sizes alike. The model
computes them (:mod:`deepmd_lr.hessian`) only when this loss asks it to, and
only as a ``same_as`` pseudo-head of the main branch, whose data are the
Hessian-labelled systems: then no other system loads a ``(3N)^2`` label or
pays for rows. Elsewhere the model refuses at the first step.

The model reports the passes that build the rows, not the rows. In a
training step this loss differentiates the term into the weights itself, one
pass at a time, each pass dropped before the next is built, and adds it to
the returned loss without a graph; the trainer's backward then takes the
other terms. Only one pass's second-order graph is alive at a time, so the
memory does not grow with ``hessian_rows``, and the gradient is the same to
round-off. In evaluation the loss only measures the rows.
"""

from __future__ import annotations

from typing import Any

from deepmd.dpmodel.loss.ener import EnergyLoss
from deepmd.utils.data import DataRequirementItem

__all__ = ["LOSS_TYPE", "LongRangeEnergyLoss", "install"]

#: The loss ``type`` that selects this class.
LOSS_TYPE = "ener_lr"

#: The model output the term reads, ``(nf,)``.
SHIFT_KEY = "charge_projection_shift"

#: The Born tensors: the model's output and the label of the same name,
#: ``(nf, nloc, 3, 3)`` and ``(nf, nloc * 9)``.
BORN_KEY = "born_charge"

#: The Hessian rows the model reports, as the passes that build them
#: (:class:`deepmd_lr.hessian.RowPasses`), and the label they are compared
#: with, ``(nf, (3 nloc)^2)``.
ROWS_KEY = "hessian_rows"
HESSIAN_KEY = "hessian"

#: Rows per step when ``hessian_rows`` is not given.
DEFAULT_HESSIAN_ROWS = 4
#: ``hessian_norm``: the mean over a row's elements, or their sum.
HESSIAN_NORMS = ("element", "row")


class LongRangeEnergyLoss(EnergyLoss):
    """:class:`EnergyLoss` plus ``pref_qn`` times the squared (or absolute)
    shift the neutrality projection applied; see the module docstring.

    Parameters
    ----------
    start_pref_qn, limit_pref_qn
        The prefactor of the charge-neutrality term at the start and at the
        end of training. Both zero leaves exactly the ``ener`` loss.
    start_pref_bec, limit_pref_bec
        The prefactor of the Born term at the start and at the end of
        training. Both zero leaves it out.
    bec_scale
        The factor from the model's Born tensors to the labels',
        ``sqrt(eps_inf)``.
    hessian_rows
        Rows of each frame's Hessian supervised per step when
        ``start_pref_h``/``limit_pref_h`` are set; at least ``3N`` gives all.
    hessian_row_seed
        Draw those rows from a generator of their own, seeded with this and
        the training step; None (default) uses PyTorch's global generator.
    hessian_norm
        ``"element"`` (default): the mean over the rows' elements. ``"row"``:
        the sum over each row, averaged over rows and frames, which does not
        weaken with the cell size.
    **kwargs
        Everything :class:`EnergyLoss` takes.
    """

    def __init__(
        self,
        *args: Any,
        start_pref_qn: float = 0.0,
        limit_pref_qn: float = 0.0,
        start_pref_bec: float = 0.0,
        limit_pref_bec: float = 0.0,
        bec_scale: float = 1.0,
        hessian_rows: int = DEFAULT_HESSIAN_ROWS,
        hessian_row_seed: int | None = None,
        hessian_norm: str = "element",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if start_pref_qn < 0 or limit_pref_qn < 0:
            raise ValueError("start_pref_qn and limit_pref_qn must be >= 0")
        if start_pref_bec < 0 or limit_pref_bec < 0:
            raise ValueError("start_pref_bec and limit_pref_bec must be >= 0")
        if not bec_scale > 0:
            raise ValueError(f"bec_scale must be positive, got {bec_scale!r}")
        if int(hessian_rows) < 1:
            raise ValueError(f"hessian_rows must be >= 1, got {hessian_rows!r}")
        if hessian_norm not in HESSIAN_NORMS:
            raise ValueError(
                f"hessian_norm must be one of {HESSIAN_NORMS}, got {hessian_norm!r}"
            )
        self.hessian_norm = hessian_norm
        self.hessian_rows = int(hessian_rows)
        self.hessian_row_seed = (
            None if hessian_row_seed is None else int(hessian_row_seed)
        )
        self.start_pref_qn = float(start_pref_qn)
        self.limit_pref_qn = float(limit_pref_qn)
        self.has_qn = self.start_pref_qn != 0.0 or self.limit_pref_qn != 0.0
        self.start_pref_bec = float(start_pref_bec)
        self.limit_pref_bec = float(limit_pref_bec)
        self.bec_scale = float(bec_scale)
        self.has_bec = self.start_pref_bec != 0.0 or self.limit_pref_bec != 0.0

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        requirement = list(super().label_requirement)
        if self.has_bec:
            requirement.append(
                DataRequirementItem(
                    BORN_KEY, ndof=9, atomic=True, must=False, high_prec=False
                )
            )
        return requirement

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Any],
        label_dict: dict[str, Any],
        mae: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        loss, more_loss = super().call(
            learning_rate, natoms, model_dict, label_dict, mae=mae
        )
        if not (self.has_qn or self.has_bec or self.has_h):
            return loss, more_loss
        import array_api_compat

        lr_ratio = learning_rate / self.starter_learning_rate

        def scheduled(start: float, limit: float) -> float:
            """A prefactor on the learning-rate schedule, as upstream's."""
            return limit + (start - limit) * lr_ratio

        absolute = self.loss_func == "mae"
        if self.has_qn:
            if SHIFT_KEY not in model_dict:
                raise ValueError(
                    f"loss '{LOSS_TYPE}' with a charge-neutrality prefactor needs "
                    "a 'dp_lr' model with a `long_range` block: this model "
                    f"reports no `{SHIFT_KEY}`, so it has no charges to constrain"
                )
            shift = model_dict[SHIFT_KEY]
            xp = array_api_compat.array_namespace(shift)
            shift = xp.astype(xp.reshape(shift, (-1,)), loss.dtype)
            pref = scheduled(self.start_pref_qn, self.limit_pref_qn)
            l2, l1 = xp.mean(shift * shift), xp.mean(xp.abs(shift))
            loss = loss + pref * (l1 if absolute else l2)
            more_loss["rmse_qn"] = xp.sqrt(l2)
            if mae or absolute:
                more_loss["mae_qn"] = l1
        if self.has_bec:
            if BORN_KEY not in model_dict:
                raise ValueError(
                    f"loss '{LOSS_TYPE}' with a Born prefactor needs a 'dp_lr' "
                    "model with a `long_range` block that computes its Born "
                    f"tensors: this model reports no `{BORN_KEY}`"
                )
            born = model_dict[BORN_KEY]
            xp = array_api_compat.array_namespace(born)
            found = label_dict[f"find_{BORN_KEY}"]
            label = xp.reshape(label_dict[BORN_KEY], born.shape)
            diff = xp.astype(self.bec_scale * born - label, loss.dtype)
            pref = scheduled(self.start_pref_bec, self.limit_pref_bec)
            l2, l1 = xp.mean(diff * diff), xp.mean(xp.abs(diff))
            loss = loss + found * pref * (l1 if absolute else l2)
            more_loss["rmse_bec"] = self.display_if_exist(xp.sqrt(l2), found)
            if mae or absolute:
                more_loss["mae_bec"] = self.display_if_exist(l1, found)
        if self.has_h:
            if ROWS_KEY not in model_dict:
                raise ValueError(
                    f"loss '{LOSS_TYPE}' with a Hessian prefactor needs a 'dp_lr' "
                    f"model that reports `{ROWS_KEY}`: this one does not. The "
                    "model reports them only when this loss sets its "
                    "`hessian_rows`"
                )
            import torch

            from deepmd_lr.hessian import supervise_by_pass

            passes = model_dict[ROWS_KEY]
            found = float(label_dict[f"find_{HESSIAN_KEY}"])
            # "row": the sum over each row's 3N elements instead of their mean.
            # The errors reported below stay per element either way.
            per_row = passes.shape[1] if self.hessian_norm == "row" else 1
            weight = found * scheduled(self.start_pref_h, self.limit_pref_h) * per_row
            if found:
                # In training the term goes into the weights here, pass by
                # pass, and joins the loss without a graph; in evaluation the
                # rows are only measured.
                l2, l1 = supervise_by_pass(
                    passes,
                    label_dict[HESSIAN_KEY],
                    weight if passes.model.training else 0.0,
                    absolute=absolute,
                    dtype=loss.dtype,
                )
            else:
                # No label: no rows are computed.
                l2 = l1 = torch.zeros((), dtype=loss.dtype, device=passes.rows.device)
            xp = array_api_compat.array_namespace(l2)
            loss = loss + weight * (l1 if absolute else l2)
            more_loss["rmse_h"] = self.display_if_exist(xp.sqrt(l2), found)
            if mae or absolute:
                more_loss["mae_h"] = self.display_if_exist(l1, found)
        # Upstream's aggregate is sqrt of the whole objective; keep it so.
        more_loss["rmse"] = xp.sqrt(loss)
        self.l2_l = loss
        self.l2_more = more_loss
        return loss, more_loss

    def serialize(self) -> dict:
        data = super().serialize()
        data["@class"] = "LongRangeEnergyLoss"
        data["start_pref_qn"] = self.start_pref_qn
        data["limit_pref_qn"] = self.limit_pref_qn
        data["start_pref_bec"] = self.start_pref_bec
        data["limit_pref_bec"] = self.limit_pref_bec
        data["bec_scale"] = self.bec_scale
        data["hessian_rows"] = self.hessian_rows
        data["hessian_row_seed"] = self.hessian_row_seed
        data["hessian_norm"] = self.hessian_norm
        return data

    @classmethod
    def deserialize(cls, data: dict) -> LongRangeEnergyLoss:
        data = data.copy()
        prefs = {
            "start_pref_qn": data.pop("start_pref_qn", 0.0),
            "limit_pref_qn": data.pop("limit_pref_qn", 0.0),
            "start_pref_bec": data.pop("start_pref_bec", 0.0),
            "limit_pref_bec": data.pop("limit_pref_bec", 0.0),
            "bec_scale": data.pop("bec_scale", 1.0),
            "hessian_rows": data.pop("hessian_rows", DEFAULT_HESSIAN_ROWS),
            "hessian_row_seed": data.pop("hessian_row_seed", None),
            "hessian_norm": data.pop("hessian_norm", "element"),
        }
        data["@class"] = "EnergyLoss"
        base = EnergyLoss.deserialize(data).serialize()
        base.pop("@class"), base.pop("@version")
        return cls(**base, **prefs)


def install() -> None:
    """Let ``pt_expt``'s loss factory build ``ener_lr``. Idempotent.

    Upstream's ``get_loss`` is a fixed if/elif over its own types, read from
    the training module at call time by the trainer and by ``dp change-bias``,
    so wrapping the module attribute reaches both.
    """
    from deepmd.pt_expt.train import training as _training

    current = _training.get_loss
    if getattr(current, "_deepmd_lr_patched", False):
        return

    def get_loss(
        loss_params: dict[str, Any], start_lr: float, _ntypes: int, _model: Any
    ) -> Any:
        if loss_params.get("type") == LOSS_TYPE:
            params = dict(loss_params)
            params.pop("type")
            params["starter_learning_rate"] = start_lr
            loss = LongRangeEnergyLoss(**params)
            if loss.has_bec:
                # The model computes its Born tensors only when asked to.
                if getattr(_model, "charge_fitting", None) is None:
                    raise ValueError(
                        f"loss '{LOSS_TYPE}' with a Born prefactor needs a "
                        "'dp_lr' model with a `long_range` block"
                    )
                _model.compute_born = True
            if loss.has_h:
                # The model computes Hessian rows only when asked to; DeePMD-kit's
                # pt_expt trainer never turns its own Hessian on.
                if not hasattr(_model, "hessian_rows"):
                    raise ValueError(
                        f"loss '{LOSS_TYPE}' with a Hessian prefactor needs a "
                        "'dp_lr' model"
                    )
                _model.hessian_rows = loss.hessian_rows
                _model.hessian_row_seed = loss.hessian_row_seed
            return loss
        return current(loss_params, start_lr, _ntypes, _model)

    get_loss._deepmd_lr_patched = True  # type: ignore[attr-defined]
    get_loss.__wrapped__ = current  # type: ignore[attr-defined]
    get_loss.__doc__ = current.__doc__
    _training.get_loss = get_loss
    _wrap_train_step(_training.Trainer)


def _wrap_train_step(trainer_cls: Any) -> None:
    """Tell :mod:`deepmd_lr.hessian` the step being taken, for seeded rows."""
    from deepmd_lr.hessian import set_step

    original = trainer_cls.train_step

    def train_step(self: Any, task: Any, step: int) -> Any:
        set_step(step)
        return original(self, task, step)

    train_step.__doc__ = original.__doc__
    trainer_cls.train_step = train_step
