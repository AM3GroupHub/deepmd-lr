# SPDX-License-Identifier: MIT
"""Input-schema arguments for the ``dp_lr`` model type, the charge head and
the ``ener_lr`` loss.

DeePMD-kit validates the input JSON against a ``dargs`` schema before
building anything, so a type missing from it is rejected at ``dp train``.
``deepmd.utils.argcheck``'s ``ArgsPlugin`` registries extend the schema from
a plugin.
"""

from dargs import (
    Argument,
)
from deepmd.utils.argcheck import (
    _bridging_method_args,
    descrpt_variant_type_args,
    fitting_args_plugin,
    fitting_variant_type_args,
    loss_args_plugin,
    loss_ener,
    model_args_plugin,
)

from deepmd_lr.fitting.charge import (
    CHARGE_VAR_NAME,
)
from deepmd_lr.loss import (
    LOSS_TYPE,
)
from deepmd_lr.lr.isolated import (
    DEFAULT_MAX_ISOLATED_ATOMS,
)
from deepmd_lr.lr.term import (
    DEFAULT_ACCURACY,
    DEFAULT_ALPHA,
    DEFAULT_SPLINE_ORDER,
    MAX_SPLINE_ORDER,
)
from deepmd_lr.model.lr_model import (
    _LEGACY_RECIPROCAL_KEY,
    _RETIRED_ZBL_KEY,
    LONG_RANGE_KEY,
    MODEL_TYPE,
    RECIPROCAL_KEY,
)
from deepmd_lr.same_as import (
    CHARGE_SAME_AS_KEY,
    SAME_AS_KEY,
)


@model_args_plugin.register(MODEL_TYPE)
def dp_lr_model_args() -> Argument:
    """Schema for ``model.type: "dp_lr"``.

    Mirrors the built-in ``standard`` model through the same variant
    helpers, so every descriptor and fitting DeePMD-kit knows stays
    available. ``model_branch_alias`` and ``info`` are repeated because a
    ``dp_lr`` branch of a multi-task ``model_dict`` is validated against
    *this* schema, which would otherwise refuse them in strict mode.
    """
    return Argument(
        MODEL_TYPE,
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [descrpt_variant_type_args()],
                doc="The descriptor of atomic environment.",
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [fitting_variant_type_args()],
                doc="The fitting of physical properties. Must be an energy fitting.",
            ),
            Argument(
                "model_branch_alias",
                list[str],
                optional=True,
                default=[],
                doc=(
                    "List of aliases for this model branch. Multiple aliases "
                    "can be defined, and any alias can reference this branch "
                    "throughout the model usage. Used only in multi-task "
                    "models."
                ),
            ),
            Argument(
                "info",
                dict,
                optional=True,
                default={},
                doc=(
                    "Dictionary of metadata for this model or model branch. "
                    "Store arbitrary key-value pairs with model- or "
                    "branch-specific information. Used in both single- and "
                    "multi-task models."
                ),
            ),
            Argument(
                SAME_AS_KEY,
                str,
                optional=True,
                default=None,
                doc=(
                    "Name of another branch in `model_dict` that this branch "
                    "is a copy of. The two share every trainable parameter -- "
                    "descriptor, fitting net, charge head and per-type energy "
                    "offsets are the same objects -- and differ only in "
                    "`long_range.reciprocal`. This is how one set of weights "
                    "is trained on a dataset mixing bulk and slab systems: "
                    "the long-range term holds no weights, so only the sum "
                    "over periodic images has to differ. Such a branch may "
                    "set only `long_range`, `model_branch_alias` and `info`; "
                    "everything else is inherited."
                ),
            ),
            Argument(
                CHARGE_SAME_AS_KEY,
                str,
                optional=True,
                default=None,
                doc=(
                    "Name of another base branch in `model_dict` whose charge "
                    "head this branch uses. This branch keeps its own energy "
                    "fitting net and energy zero (a different level of theory), "
                    "but the per-atom charges -- and with them the long-range "
                    "term, which holds no weights -- are one shared model. Both "
                    "branches must share the descriptor (one `shared_dict` "
                    "entry), and write an identical `charge_net` block and the "
                    "same alpha; `same_as` links of either branch follow it."
                ),
            ),
            # DeePMD-kit's own short-contact keys, for DPA4C and DPA4:
            # `bridging_method` and its `bridging_*` options.
            *_bridging_method_args(),
            Argument(
                _RETIRED_ZBL_KEY,
                [dict, None],
                optional=True,
                default=None,
                doc=(
                    "Removed. Short contacts are DeePMD-kit's "
                    "`bridging_method` now; the model refuses this block and "
                    "says what to write instead."
                ),
            ),
            _long_range_args(),
        ],
        doc=(
            "Energy model with an explicit long-range electrostatic term "
            "(PME or Ewald via nvalchemi-toolkit-ops, or the isolated term for "
            "systems without a cell). Without a `long_range` block it is "
            "exactly the standard energy model."
        ),
    )


@fitting_args_plugin.register(CHARGE_VAR_NAME)
def charge_fitting_args() -> list[Argument]:
    """Schema for ``fitting_net.type: "charge"``: the energy fitting net's
    knobs minus the energy-specific (``atom_ener``, ``tot_ener_zero``) and
    fixed (``var_name``, ``dim_out``) ones. A list, so ``ArgsPlugin`` names
    the block from the registration key, as for the built-in fitting nets.
    """
    return [
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[128, 128, 128],
            doc="The number of neurons in each hidden layer of the charge head.",
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc="The activation function in the charge head.",
        ),
        Argument(
            "resnet_dt",
            bool,
            optional=True,
            default=True,
            doc='Whether to use a "Timestep" in the skip connection.',
        ),
        Argument(
            "precision",
            str,
            optional=True,
            default="default",
            doc="The precision of the charge head parameters.",
        ),
        Argument(
            "numb_fparam",
            int,
            optional=True,
            default=0,
            doc="The dimension of the frame parameter.",
        ),
        Argument(
            "numb_aparam",
            int,
            optional=True,
            default=0,
            doc="The dimension of the atomic parameter.",
        ),
        Argument(
            "trainable",
            [bool, list[bool]],
            optional=True,
            default=True,
            doc="Whether the parameters in the charge head are trainable.",
        ),
        Argument(
            "seed",
            [int, list[int], None],
            optional=True,
            doc="Random seed for parameter initialization of the charge head.",
        ),
        Argument(
            "exclude_types",
            list[int],
            optional=True,
            default=[],
            doc="Atoms of the listed types are given zero charge.",
        ),
    ]


def _reciprocal_args() -> list[Argument]:
    """The settings of ``long_range.reciprocal``: the sum, then each method's
    own (refused under another method), then the boundary and the isolated
    kernel."""
    return [
        Argument(
            "method",
            str,
            optional=True,
            default="pme",
            doc="How to evaluate the long-range sum. Under periodic "
            "boundary conditions: 'pme' (mesh + FFT, O(N log N)) or "
            "'ewald' (explicit k-vector sum, exact but much slower -- "
            "114 ms vs 3 ms at 2048 atoms); both compute the same "
            "quantity, so use 'ewald' to check a 'pme' setting, not for "
            "production. A frame with no periodic axis is summed by the "
            "isolated term, q_i q_j erf(alpha r) / r over every pair, "
            "whatever the method: the same quantity again (the periodic "
            "result converges onto it as the cell grows), so a shared "
            "descriptor sees the same erfc(alpha r) / r remainder either "
            "way. 'isolated' makes that the only sum, for a model that "
            "never sees a periodic frame; it takes `alpha` and the "
            "isolated-kernel settings, and refuses every periodic one.",
        ),
        Argument(
            "alpha",
            float,
            optional=True,
            default=DEFAULT_ALPHA,
            doc="Ewald splitting parameter in inverse angstrom. Unlike a "
            "full Ewald sum this is a real modelling choice: the network "
            "learns the erfc(alpha r) / r remainder, which must have decayed "
            "inside the descriptor cutoff -- alpha 0.4 leaves erfc(2.4) = "
            "7e-4 at a 6 angstrom cutoff. It must match between training "
            "and any later MD.",
        ),
        Argument(
            "mesh_spacing",
            [float, None],
            optional=True,
            default=None,
            doc="method='pme' only. Reciprocal-mesh spacing in angstrom; "
            "the mesh is ceil(L / spacing), a step function of the cell, "
            "so prefer `mesh_dimensions` if the cell can change. Defaults "
            "to 1.0 when no mesh is given.",
        ),
        Argument(
            "mesh_dimensions",
            [list[int], None],
            optional=True,
            default=None,
            doc="method='pme' only. Fixed reciprocal-mesh dimensions "
            "[nx, ny, nz], overriding `mesh_spacing`. Prefer this under "
            "NPT: a spacing-derived mesh jumps a whole grid point when a "
            "cell length crosses a multiple of the spacing, making the "
            "energy discontinuous there.",
        ),
        Argument(
            "spline_order",
            int,
            optional=True,
            default=DEFAULT_SPLINE_ORDER,
            doc="method='pme' only. B-spline interpolation order, between "
            f"3 and {MAX_SPLINE_ORDER}: at 7 and above the underlying library "
            "silently drops the reciprocal-space sum.",
        ),
        Argument(
            "k_cutoff",
            [float, None],
            optional=True,
            default=None,
            doc="method='ewald' only. Largest |k| included, in inverse "
            "angstrom. null derives it from `alpha` and `accuracy` as "
            "2 alpha sqrt(-ln(accuracy)).",
        ),
        Argument(
            "accuracy",
            float,
            optional=True,
            default=DEFAULT_ACCURACY,
            doc="method='ewald' only. Target accuracy used to derive "
            "`k_cutoff` when it is not given.",
        ),
        Argument(
            "slab_correction",
            bool,
            optional=True,
            default=False,
            doc="Add the Yeh-Berkowitz correction for a 2D-periodic slab. "
            "A slab in a padded box still interacts with its images through "
            "the vacuum; with a net dipole that error is large and more "
            "vacuum barely helps. Requires `pbc` with one axis false. Leave "
            "off for a genuinely 3D-periodic system.",
        ),
        Argument(
            "pbc",
            [list[bool], None],
            optional=True,
            default=None,
            doc="Periodicity per axis, e.g. [true, true, false] for a slab "
            "stacked along z. Defaults to fully periodic. Must have "
            "exactly one false entry when `slab_correction` is on, and "
            "none when it is off.",
        ),
        Argument(
            "isolated_kernel",
            str,
            optional=True,
            default="auto",
            doc="How a frame with no periodic axis is summed (any method: "
            "such a frame always takes the isolated sum at this alpha). "
            "'dense': every pair at once, O(N^2) memory, any derivative "
            "order (force training, Hessians), refused above "
            "`max_isolated_atoms`. 'chunked': row blocks, O(1024 N) memory, "
            "first derivatives only. 'auto': dense up to "
            "`max_isolated_atoms`, chunked beyond. The MD engine always "
            "runs the chunked kernel.",
        ),
        Argument(
            "max_isolated_atoms",
            int,
            optional=True,
            default=DEFAULT_MAX_ISOLATED_ATOMS,
            doc="Largest number of isolated atoms in one call (all frames "
            "of a batch) the dense kernel takes; see `isolated_kernel`.",
        ),
    ]


def _long_range_args() -> Argument:
    """Schema for the optional ``long_range`` block. Without it ``dp_lr`` is
    exactly the standard energy model."""
    charge_net = Argument(
        "charge_net",
        dict,
        charge_fitting_args(),
        doc="The head predicting per-atom charges from the shared descriptor.",
    )
    reciprocal = Argument(
        RECIPROCAL_KEY,
        dict,
        _reciprocal_args(),
        alias=[_LEGACY_RECIPROCAL_KEY],
        optional=True,
        default={},
        doc="Reciprocal-space (long-range) electrostatics. Only the "
        "long-range half of the Ewald decomposition is computed here; the "
        "screened real-space half is already inside the descriptor cutoff "
        "and is left to the network. Parameters belonging to the other "
        "`method` are rejected rather than ignored.",
    )
    charge_filter = Argument(
        "charge_filter",
        [list[float], None],
        optional=True,
        default=None,
        doc="[c_t, delta] in e, or null. After the neutrality projection, charges "
        "with |q| <= c_t - delta are set exactly to zero and those above c_t + "
        "delta kept, with a C^3 polynomial between; the total is restored on the "
        "atoms that keep charge. Part of the model: applied in training and in "
        "every simulation, and saved with it, so a bulk whose atoms carry a "
        "little charge each carries none. Born charges and fields are refused "
        "with it. See deepmd_lr.fitting.charge.filter_charges.",
    )
    charge_shield = Argument(
        "charge_shield",
        [list[float], None],
        optional=True,
        default=None,
        doc="[r_lo, r_hi] in angstrom, or null. An atom's charge is switched "
        "off at a short contact: weighted by the product over its neighbours "
        "of a C2 step from 0 at r_lo to 1 at r_hi, inside the total-charge "
        "projection, so the other atoms carry the total. By default a model "
        "with `bridging_method` uses, for each pair of elements, the window "
        "across which DeePMD-kit's contact clamp freezes what the descriptor "
        "reads, and a model without it shields nothing; give this key for "
        "one window of your own, with or without bridging.",
    )
    charge_head_only = Argument(
        "train_charge_head_only",
        bool,
        optional=True,
        default=False,
        doc="Freeze the short-range model -- descriptor, energy fitting net "
        "and, with `bridging_method`, the bridged composition -- so that only "
        "the charge head trains. The middle stage of the SR -> LR -> FT "
        "curriculum: on a converged short-range model the charges are fitted "
        "to what it left unexplained, before everything is trained together. "
        "A training switch only; it changes nothing in a model that is "
        "evaluated.",
    )
    multipole_net = Argument(
        "multipole_net",
        [dict, None],
        [
            Argument(
                "lmax",
                int,
                optional=True,
                default=1,
                doc="The highest atomic moment: 1 gives every atom a dipole, "
                "2 a traceless quadrupole as well.",
            ),
            *charge_fitting_args(),
        ],
        optional=True,
        default=None,
        doc="A head giving every atom a dipole (and a quadrupole) beside its "
        "charge, which enter the long-range energy with it and, the dipoles, "
        "the Born tensor. The moments are the descriptor's own equivariant "
        "channels mixed with coefficients this net fits on the invariant "
        "features, so they rotate with the frame by construction. Needs a "
        "`dpa4` descriptor whose last degree is at least `lmax`, or a "
        "`dpa4c` one; with `reciprocal.method: \"pme\"` give a mesh about "
        "twice as fine as charges need. The other keys are the charge "
        "head's.",
    )
    induced_dipole = Argument(
        "induced_dipole",
        [dict, None],
        [
            Argument(
                "anisotropic",
                bool,
                optional=True,
                default=True,
                doc="A symmetric 3 x 3 polarizability: a number times the "
                "identity plus the descriptor's `l = 2` channels mixed with "
                "fitted coefficients. Needs a `dpa4` descriptor whose last "
                "degree is at least 2, or a `dpa4c` one. False gives one "
                "number per atom.",
            ),
            Argument(
                "alpha_scale",
                float,
                optional=True,
                default=0.01,
                doc="What multiplies the head's output, in e angstrom^2/V; "
                "fixed for the life of the model.",
            ),
            Argument(
                "positive",
                bool,
                optional=True,
                default=False,
                doc="Square the scaled polarizability (`A A^T` for a tensor), "
                "so that the induced energy cannot be positive.",
            ),
            *charge_fitting_args(),
        ],
        optional=True,
        default=None,
        doc="A head giving every atom a polarizability `alpha_i`, and with it "
        "a dipole induced by the long-range field of the model's charges "
        "(and dipoles and quadrupoles): `alpha_i E_i`, with the energy "
        "`-1/2 E_i . alpha_i E_i`. A linear response, not self-consistent. "
        "The induced dipoles enter the Born tensor. The model's own forward "
        "sums the field over explicit k-vectors, for cells of training size; "
        "the MD engine takes it from the mesh. Hessians refuse it. The other "
        "keys are the charge head's.",
    )
    return Argument(
        LONG_RANGE_KEY,
        dict,
        [
            charge_net,
            reciprocal,
            charge_filter,
            charge_shield,
            charge_head_only,
            multipole_net,
            induced_dipole,
        ],
        optional=True,
        default=None,
        doc="The long-range electrostatic term. Omit for a pure short-range "
        "model identical to the standard energy model.",
    )


@loss_args_plugin.register(LOSS_TYPE)
def ener_lr_loss_args() -> list[Argument]:
    """The ``ener`` loss's arguments plus the charge-neutrality prefactors."""
    doc = (
        "Prefactor of the charge-neutrality term, the mean over frames of the "
        "squared shift the total-charge projection applied to every atom "
        "(absolute shift under `loss_func: mae`). It drives the raw charges "
        "to satisfy the constraint by themselves, so that a constant the "
        "projection would remove cannot differ between materials and charge "
        "an interface's bulks. Needs a `dp_lr` model with a `long_range` "
        "block. Scheduled as the other prefactors: limit + (start - limit) * "
        "lr / start_lr."
    )
    bec = (
        "Prefactor of the Born term: the mean over atoms and components of "
        "the squared difference (absolute under `loss_func: mae`) between "
        "bec_scale times the model's Born effective charge tensors and the "
        "`born_charge` label (born_charge.npy, nine numbers per atom, in e). "
        "Systems without the label contribute nothing. Needs a `dp_lr` model "
        "with a `long_range` block. Scheduled as the other prefactors."
    )
    return [
        *loss_ener(),
        Argument("start_pref_qn", [float, int], optional=True, default=0.0,
                 doc=f"{doc} This is the value at the start of training."),
        Argument("limit_pref_qn", [float, int], optional=True, default=0.0,
                 doc=f"{doc} This is the value at the end of training."),
        Argument("start_pref_bec", [float, int], optional=True, default=0.0,
                 doc=f"{bec} This is the value at the start of training."),
        Argument("limit_pref_bec", [float, int], optional=True, default=0.0,
                 doc=f"{bec} This is the value at the end of training."),
        Argument("bec_scale", [float, int], optional=True, default=1.0,
                 doc="The factor from the model's Born tensors to the labels', "
                 "sqrt(eps_inf): the Born term compares bec_scale * Z_model "
                 "with the label. A setting, not fitted."),
        Argument("hessian_rows", int, optional=True, default=4,
                 doc="With `start_pref_h`/`limit_pref_h`: how many rows of each "
                 "frame's Hessian the term compares with the `hessian` label "
                 "(hessian.npy, (3N, 3N) per frame in eV/A^2) per step, drawn "
                 "at random afresh every step. Each row costs one more "
                 "backward pass; at least 3N supervises every row. The "
                 "Hessian prefactors are accepted only in the loss of a "
                 "`same_as` pseudo-head of the main branch, whose data are "
                 "the Hessian-labelled systems; elsewhere training refuses "
                 "at the first step."),
        Argument("hessian_row_seed", [int, None], optional=True, default=None,
                 doc="Draw the Hessian rows from a random generator of their "
                 "own, seeded with this number and the training step. The "
                 "rows of a step are then the same in every run with this "
                 "seed, whatever else the runs draw (a sweep of `pref_h`), "
                 "and validation uses one fixed set of rows. By default the "
                 "rows come from PyTorch's global generator."),
        Argument("hessian_norm", str, optional=True, default="element",
                 doc="How the Hessian term is normalised. `element` (default): "
                 "the mean over all 3N elements of the sampled rows. `row`: "
                 "the sum over each row, averaged over rows and frames, 3N "
                 "times the mean. A row has about as many significant "
                 "elements whatever the cell size, so `element` weakens the "
                 "term as 1/N and `row` weighs cells of different sizes "
                 "alike; with `row`, lower `pref_h` by about 3N of the cell "
                 "it was tuned on. `rmse_h` stays per element."),
    ]
