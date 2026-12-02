# SPDX-License-Identifier: MIT
"""Write this example's two files: a teacher's labels on water.

``bulk.xyz`` holds periodic water frames with the teacher's energies and
forces. ``clusters.xyz`` holds water clusters, cut from other frames of the
same set, with the teacher's energies, forces and Hessians; the Hessian is
the per-atom array ``hessian`` that ``scripts/xyz_to_deepmd.py`` converts.
The teacher is MACE-MH-1, one head for everything, so both files describe
one potential energy surface.

Run in an environment with ``mace-torch`` and ``ase``::

    python make_data.py water.xyz mace-mh-1.model

``water.xyz`` is any extxyz of periodic water: the shipped files came from
192-atom frames of the group's RPBE-D3 water set, whose own labels are not
used.
"""

import argparse

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def molecules(atoms: Atoms) -> list[list[int]]:
    """``[O, H, H]`` index triples: every H with its nearest O, under the
    minimum image."""
    symbols = atoms.get_chemical_symbols()
    o = [i for i, s in enumerate(symbols) if s == "O"]
    owner = {i: [] for i in o}
    for j in (i for i, s in enumerate(symbols) if s == "H"):
        owner[o[int(np.argmin(atoms.get_distances(j, o, mic=True)))]].append(j)
    out = [[i, *owner[i]] for i in o]
    if any(len(m) != 3 for m in out):
        raise ValueError("a molecule without exactly two hydrogens")
    return out


def cluster(atoms: Atoms, n_mol: int, rng: np.random.Generator) -> Atoms:
    """The ``n_mol`` molecules nearest a random one, made whole around it,
    centred, without periodicity."""
    mols = molecules(atoms)
    centre = mols[rng.integers(len(mols))][0]
    near = np.argsort(atoms.get_distances(centre, [m[0] for m in mols], mic=True))
    origin = atoms.positions[centre]
    symbols, positions = [], []
    for k in near[:n_mol]:
        for i in mols[k]:
            vec = atoms.get_distances(centre, [i], mic=True, vector=True)[0]
            symbols.append(atoms.get_chemical_symbols()[i])
            positions.append(origin + vec)
    out = Atoms(symbols, positions=np.array(positions))
    out.positions -= out.positions.mean(axis=0)
    return out


def labelled(calc, atoms: Atoms, hessian: bool) -> Atoms:
    """``atoms`` with the teacher's energy and forces, and with ``hessian``
    its Hessian as each atom's three rows."""
    atoms.calc = calc
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    out = atoms.copy()
    if hessian:
        n = len(atoms)
        # MACE returns d2E/dx2 as (3N, N, 3); checked against the forces below.
        matrix = np.asarray(calc.get_hessian(atoms)).reshape(3 * n, 3 * n)
        out.arrays["hessian"] = matrix.reshape(n, 9 * n)
    out.calc = SinglePointCalculator(out, energy=energy, forces=forces)
    return out


def check_hessian(calc, atoms: Atoms, h: float = 1e-4) -> float:
    """Largest difference between the teacher's Hessian and ``-dF/dx`` by
    central differences, relative to its largest element."""
    n = len(atoms)
    hessian = labelled(calc, atoms.copy(), True).arrays["hessian"].reshape(3 * n, 3 * n)
    reference = np.zeros_like(hessian)
    for k in range(3 * n):
        moved = atoms.copy()
        moved.calc = calc
        moved.positions.reshape(-1)[k] += h
        plus = moved.get_forces().reshape(-1)
        moved.positions.reshape(-1)[k] -= 2 * h
        minus = moved.get_forces().reshape(-1)
        reference[k] = -(plus - minus) / (2 * h)
    return float(np.abs(hessian - reference).max() / np.abs(reference).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("xyz", help="periodic water frames, extxyz")
    parser.add_argument("model", help="MACE-MH-1 model file")
    parser.add_argument("--head", default="matpes_r2scan")
    parser.add_argument("--bulk", type=int, default=24, help="periodic frames")
    parser.add_argument("--clusters", type=int, default=20)
    parser.add_argument("--molecules", type=int, default=8, help="per cluster")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from mace.calculators import MACECalculator

    calc = MACECalculator(
        model_paths=args.model, device="cuda", default_dtype="float64", head=args.head
    )
    rng = np.random.default_rng(args.seed)
    frames = read(args.xyz, index=":")
    order = rng.permutation(len(frames))
    bulk = [labelled(calc, frames[i], False) for i in order[: args.bulk]]
    sources = order[args.bulk : args.bulk + args.clusters]
    shapes = [cluster(frames[i], args.molecules, rng) for i in sources]
    error = check_hessian(calc, shapes[0])
    print(f"teacher Hessian vs -dF/dx: {error:.1e} relative")
    if error > 1e-5:
        raise SystemExit("the teacher's Hessian is not d2E/dx2 in this layout")
    clusters = [labelled(calc, atoms, True) for atoms in shapes]
    write("bulk.xyz", bulk, format="extxyz")
    write("clusters.xyz", clusters, format="extxyz")
    print(
        f"bulk.xyz: {len(bulk)} periodic frames of {len(bulk[0])} atoms; "
        f"clusters.xyz: {len(clusters)} clusters of {len(clusters[0])} atoms"
    )


if __name__ == "__main__":
    main()
