# SPDX-License-Identifier: MIT
"""The ``deepmd-lr`` command: one entry point for the package's tools."""

import pytest

from deepmd_lr import __version__
from deepmd_lr.cli import TOOLS, main


def test_the_usage_lists_every_tool(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in TOOLS:
        assert name in out


def test_no_command_or_an_unknown_one_is_an_error(capsys):
    assert main([]) == 2
    assert main(["xyz2dp"]) == 2
    assert "unknown command 'xyz2dp'" in capsys.readouterr().err


def test_the_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"deepmd-lr {__version__}"


@pytest.mark.parametrize("name", list(TOOLS))
def test_each_tool_takes_its_arguments_from_the_command(capsys, name):
    """The arguments after the command name reach the tool, whose help
    carries the command's own name."""
    with pytest.raises(SystemExit) as stop:
        main([name, "--help"])
    assert stop.value.code == 0
    assert f"usage: deepmd-lr {name}" in capsys.readouterr().out
