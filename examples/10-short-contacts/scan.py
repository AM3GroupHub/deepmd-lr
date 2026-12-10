# SPDX-License-Identifier: MIT
"""Push one pair of every kind together inside a frame.

    python scan.py model.ckpt.pt frame.xyz --png scan.png

For every pair of elements in the frame, the first atom of one and a
neighbour of the other are brought from their own distance down to 0.3
covalent bond lengths. A bonded pair is compressed by moving the one atom
along the bond; for any other pair the nearest neighbour in another molecule
is taken and its whole molecule moves, rigid, so that nothing inside either
molecule is distorted on the way.

Printed for every pair: its data edge (below it the descriptor reads a
clamped distance and DeePMD-kit's repulsion carries the energy), the window
across which the charges are switched off, and on the way in the energy
change, its long-range part and the two charges. What moves can meet a third
atom before the pair itself closes; the energy then shows that contact.
"""

import argparse
import itertools

import numpy as np
from ase.io import read
from ase.neighborlist import build_neighbor_list, natural_cutoffs
from deepmd.utils.element_radii import covalent_radii_from_type_map
from scipy.sparse.csgraph import connected_components

from deepmd_lr.ase import LongRangeCalculator, load_model


def molecules(frame) -> np.ndarray:
    """The molecule of every atom: the sets connected by covalent bonds."""
    # No skin: ASE's default 0.3 A would tie hydrogen-bonded molecules together.
    bonds = build_neighbor_list(
        frame,
        natural_cutoffs(frame, mult=1.2),
        skin=0.0,
        self_interaction=False,
        bothways=True,
    )
    return connected_components(bonds.get_connectivity_matrix())[1]


def evaluate(calc, atoms) -> tuple:
    """Energy, its long-range part, and the charges (or None)."""
    atoms = atoms.copy()
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    results = calc.results
    return energy, results.get("energy_long_range", 0.0), results.get("charges")


def scan(calc, frame, a: str, b: str, bond_length: float, n: int) -> dict:
    """Bring the first ``a`` atom and a ``b`` together."""
    symbols = np.array(frame.get_chemical_symbols())
    molecule = molecules(frame)
    i = int(np.flatnonzero(symbols == a)[0])
    others = np.flatnonzero(symbols == b)
    others = others[others != i]
    distance = frame.get_distances(i, others, mic=True)
    apart = others[molecule[others] != molecule[i]]
    if distance.min() < 1.2 * bond_length or len(apart) == 0:
        j = int(others[distance.argmin()])
        moved = [j]
    else:
        j = int(apart[frame.get_distances(i, apart, mic=True).argmin()])
        moved = np.flatnonzero(molecule == molecule[j]).tolist()
    bond = frame.get_distance(i, j, mic=True, vector=True)
    r0 = float(np.linalg.norm(bond))
    start = evaluate(calc, frame)
    out = {"r": np.linspace(r0, 0.3 * bond_length, n), "rows": []}
    for r in out["r"]:
        atoms = frame.copy()
        atoms.positions[moved] += bond / r0 * (r - r0)
        energy, long_range, charges = evaluate(calc, atoms)
        q_i, q_j = (np.nan, np.nan) if charges is None else charges[[i, j]]
        out["rows"].append((energy - start[0], long_range - start[1], q_i, q_j))
    return out


def plot(report: dict, path: str) -> None:
    """One panel per pair: the energy change, the window shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(report), figsize=(4.2 * len(report), 3.4), squeeze=False
    )
    for ax, (name, entry) in zip(axes[0], report.items(), strict=True):
        ax.plot(entry["r"], [row[0] for row in entry["rows"]], lw=2)
        ax.axvspan(*entry["window"], color="0.9", lw=0)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("pair distance (A)")
    axes[0, 0].set_ylabel("energy change (eV)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="training checkpoint")
    parser.add_argument("frame", help="structure file holding the frame")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--head", help="branch of a multi-head checkpoint")
    parser.add_argument("--points", type=int, default=29)
    parser.add_argument("--png")
    args = parser.parse_args()

    frame = read(args.frame, index=args.index)
    model = load_model(args.model, head=args.head)
    windows = model.charge_windows()
    if windows is None:
        raise SystemExit(
            "this model has no short-contact treatment: train it with "
            "`bridging_method`, or set `long_range.charge_shield`"
        )
    type_map = list(model.get_type_map())
    calc = LongRangeCalculator(model)
    report = {}
    elements = sorted(set(frame.get_chemical_symbols()))
    for a, b in itertools.combinations_with_replacement(elements, 2):
        k, m = type_map.index(a), type_map.index(b)
        window = [float(table[k, m]) for table in windows]
        bond_length = float(covalent_radii_from_type_map([a, b]).sum())
        entry = scan(calc, frame, a, b, bond_length, args.points)
        entry["window"] = window
        report[f"{a}-{b}"] = entry
        print(
            f"\n{a}-{b}: charges switched off from {window[1]:.3f} A down to "
            f"{window[0]:.3f} A (covalent bond length {bond_length:.3f} A)"
        )
        print("      r       dE  long-range     q_i     q_j")
        for r, row in zip(entry["r"], entry["rows"], strict=True):
            print(
                f"  {r:5.3f} {row[0]:8.3f} {row[1]:11.3f} {row[2]:7.3f} {row[3]:7.3f}"
            )
    if args.png:
        plot(report, args.png)


if __name__ == "__main__":
    main()
