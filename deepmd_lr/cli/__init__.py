# SPDX-License-Identifier: MIT
"""The ``deepmd-lr`` command: the data and checkpoint tools of this package.

    deepmd-lr xyz-to-deepmd traj.xyz -o data
    deepmd-lr graft-short-range --short-range sr.ckpt.pt --input input.json \
        --out init.ckpt.pt
    deepmd-lr calibrate-born model.pt valid_BEC.xyz test_BEC.xyz

Training, freezing and testing stay DeePMD-kit's own ``dp --pt-expt``.
"""

import importlib
import sys

__all__ = ["TOOLS", "main"]

#: Subcommand: the module that implements it, and what it does.
TOOLS = {
    "xyz-to-deepmd": (
        "deepmd_lr.cli.xyz_to_deepmd",
        "convert a trajectory ASE reads into a DeePMD-kit training system",
    ),
    "graft-short-range": (
        "deepmd_lr.cli.graft_short_range",
        "start a long-range model from a trained short-range checkpoint",
    ),
    "calibrate-born": (
        "deepmd_lr.cli.calibrate_born",
        "fit the scale and sign of the Born charges to DFPT labels",
    ),
}


def _usage() -> str:
    width = max(map(len, TOOLS))
    rows = "\n".join(f"  {name:<{width}}  {text}" for name, (_, text) in TOOLS.items())
    return (
        "usage: deepmd-lr <command> [options]\n\n"
        f"commands:\n{rows}\n\n"
        "`deepmd-lr <command> --help` describes one command."
    )


def main(argv: list[str] | None = None) -> int:
    """Run one tool; the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(_usage(), file=sys.stderr)
        return 2
    if argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if argv[0] in ("-V", "--version"):
        from deepmd_lr import __version__

        print(f"deepmd-lr {__version__}")
        return 0
    name, rest = argv[0], argv[1:]
    if name not in TOOLS:
        print(f"deepmd-lr: unknown command {name!r}\n\n{_usage()}", file=sys.stderr)
        return 2
    importlib.import_module(TOOLS[name][0]).main(rest)
    return 0
