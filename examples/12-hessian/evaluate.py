# SPDX-License-Identifier: MIT
"""Compare a trained model's Hessians and forces with the teacher's on the
held-out clusters, ``data/hessian/valid``.

    python evaluate.py model.ckpt.pt
"""

import sys
from pathlib import Path

import numpy as np
import torch

from deepmd_lr.ase import load_model

DATA = Path(__file__).resolve().parent / "data/hessian/valid"

model = load_model(sys.argv[1], head="hess")
device = next(model.parameters()).device
# The system's type.raw indexes its own type_map.raw; the model has its own.
names = (DATA / "type_map.raw").read_text().split()
index = {name: i for i, name in enumerate(model.get_type_map())}
types = [index[names[t]] for t in np.loadtxt(DATA / "type.raw", dtype=int)]
atype = torch.tensor([types], device=device)
n = atype.shape[1]
coords = np.load(DATA / "set.000/coord.npy")
forces = np.load(DATA / "set.000/force.npy")
labels = np.load(DATA / "set.000/hessian.npy")
h_err, f_err = [], []
for coord, force, label in zip(coords, forces, labels, strict=True):
    x = torch.tensor(coord, dtype=torch.float64, device=device).reshape(1, n, 3)
    hessian = model.hessian(x, atype, None)[0].detach().cpu().numpy()
    predicted = model(x, atype, box=None)["force"].detach().cpu().numpy()
    h_err.append(hessian.reshape(-1) - label)
    f_err.append(predicted.reshape(-1) - force)
rms = lambda e: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))  # noqa: E731
print(f"{len(coords)} clusters of {n} atoms")
print(f"Hessian RMSE {rms(h_err):.3f} eV/A^2   force RMSE {rms(f_err):.3f} eV/A")
