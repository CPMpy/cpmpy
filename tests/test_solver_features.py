"""Solver capability declarations, the version CLI, and the docs table."""
from pathlib import Path

import cpmpy as cp
from cpmpy.cli import command_version
from cpmpy.solvers.solver_interface import SolverFeature, SolverInterface
from cpmpy.solvers.utils import SolverLookup


# Capability cells previously written in docs/index.rst.
# SCIP also lists FLOBJ: its interface accepts FloatSum objectives.
EXPECTED = {
    "ortools": "SAT ASAT ALLSAT - OPT FLOBJ - PAR",
    "pumpkin": "SAT ASAT ALLSAT - OPT - PROOF",
    "gcs": "SAT ISAT ALLSAT - OPT - PROOF",
    "choco": "SAT ISAT ALLSAT - OPT",
    "cpo": "SAT - OPT - PAR",
    "minizinc": "SAT - OPT FLOBJ",
    "z3": "SAT ASAT ISAT - OPT FLOBJ",
    "hexaly": "SAT ISAT ALLSAT - OPT IOPT FLOBJ",
    "highs": "SAT ISAT - OPT IOPT FLOBJ - PAR",
    "scip": "SAT ISAT - OPT IOPT FLOBJ - PAR",
    "gurobi": "SAT ISAT - OPT IOPT FLOBJ - PAR",
    "cplex": "SAT - OPT IOPT FLOBJ - PAR",
    "exact": "SAT ASAT ISAT ALLSAT - OPT IOPT - PROOF",
    "rc2": "OPT",
    "hermax": "SAT ASAT ISAT - OPT",
    "pindakaas": "SAT ASAT ISAT",
    "pysat": "SAT ASAT ISAT",
    "pysdd": "SAT ISAT ALLSAT - KC",
}


def test_capability_strings_match_the_feature_table():
    declared = {name: solver.capability_string() for name, solver in SolverLookup.base_solvers()}
    assert declared == EXPECTED


def test_supports_matches_the_capability_string():
    for _name, solver in SolverLookup.base_solvers():
        cell = solver.capability_string()
        for feature in SolverFeature:
            assert solver.supports(feature) == (feature.value in cell.split())


def test_empty_interface_advertises_nothing():
    assert SolverInterface.capability_string() == ""
    assert SolverInterface.supports(SolverFeature.SAT) is False


def test_docs_table_has_a_substitution_per_solver():
    rst = (Path(__file__).resolve().parents[1] / "docs" / "index.rst").read_text()
    for name, _solver in SolverLookup.base_solvers():
        assert f"|caps-{name}|" in rst


def test_version_features_flag_prints_capabilities(capsys):
    command_version(type("Args", (), {"features": True})())
    out = capsys.readouterr().out
    assert "CPMpy version:" in out
    assert "Capabilities" in out
    for name, cell in EXPECTED.items():
        assert name in out
        assert cell in out


def test_version_without_features_skips_the_capability_table(capsys):
    command_version(type("Args", (), {"features": False})())
    out = capsys.readouterr().out
    assert "CPMpy version:" in out
    assert "Capabilities" not in out
    assert cp.SolverLookup.lookup("ortools").capability_string() not in out
