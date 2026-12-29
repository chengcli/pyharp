import json
import sys

import numpy as np
import pytest

from pyharp.spectra.config import SpectralBandConfig, SpectroscopyConfig
from pyharp.spectra.exomol_lines import find_exomol_line_lists
from pyharp.spectra.exomol_stream import stream_cross_sections
from pyharp.spectra.hitran_molecule_utils import stream_exomol_lines
from pyharp.spectra.pyexocross_lines import pyexocross_cross_sections
from test_exomol_stream import CONSTANTS, hapi, write_line_list

STATES = [(300.0, 0.1), (1500.0, 1.0), (300.0, 10.0), (700.0, 1.0)]


def test_missing_package_is_explained(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyexocross", None)
    write_line_list(tmp_path)
    with pytest.raises(RuntimeError, match="pip install pyexocross"):
        pyexocross_cross_sections(
            find_exomol_line_lists(tmp_path, "CO"), np.arange(100.0, 110.0), STATES,
            species_name="CO", molecule_id=5, diluent={"h2": 1.0}, abundance=hapi.abundance,
        )


def test_irregular_grid_is_rejected():
    with pytest.raises(ValueError, match="regular"):
        pyexocross_cross_sections(
            [], np.array([1.0, 2.0, 4.0]), STATES, species_name="CO", molecule_id=5, diluent={"h2": 1.0},
            abundance=hapi.abundance,
        )


STATES_FIELDS = [{"name": name, "cfmt": cfmt} for name, cfmt in (("ID", "%12d"), ("E", "%12.6f"), ("gtot", "%6d"), ("J", "%7d"))]


# Self broadening has no file, so that the .def default stands in.
@pytest.mark.parametrize("diluent", [{"h2": 1.0}, {"h2": 0.7, "he": 0.2, "self": 0.1}])
def test_matches_the_compiled_kernel(tmp_path, diluent):
    pytest.importorskip("pyexocross")
    for seed, iso in enumerate(("12C-16O", "13C-16O")):
        write_line_list(tmp_path, iso, seed=seed)
        # The two codes differ for J pairs (a1), for J beyond the table and, by m, for |dJ| = 2: list every J.
        (tmp_path / f"{iso}__H2.broad").write_text("".join(f"a0 {0.08 - 0.001 * k:.4f} {0.6 - 0.01 * k:.3f} {k}\n" for k in range(31)))
        (tmp_path / f"{iso}__He.broad").write_text("".join(f"a0 {0.04 + 0.001 * k:.4f} 0.5 {k}\n" for k in range(31)))
        definition = {
            "isotopologue": {"mass_in_Da": hapi.molecularMass(5, seed + 1)},
            "dataset": {"states": {"states_file_fields": STATES_FIELDS}},
        }
        (tmp_path / f"{iso}__Test.def.json").write_text(json.dumps(definition))
    line_lists = find_exomol_line_lists(tmp_path, "CO")
    grid = np.linspace(100.013, 260.013, 1601)  # no point lies exactly at the cutoff of a line
    common = dict(molecule_id=5, diluent=diluent, abundance=hapi.abundance)
    got = pyexocross_cross_sections(line_lists, grid, STATES, species_name="CO", **common)
    expected = stream_cross_sections(line_lists, grid, STATES, **common, **CONSTANTS).cross_section
    assert (expected.max(axis=1) > 0.0).all()
    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=1e-9 * expected.max())


def test_bands_are_computed_separately_and_h2o_gets_no_mt_ckd(tmp_path, monkeypatch):
    write_line_list(tmp_path, "1H2-16O")
    calls = []

    def fake(line_lists, grid, states, **options):
        calls.append(grid)
        return np.ones((len(states), grid.size)) * grid[0]

    monkeypatch.setattr("pyharp.spectra.hitran_molecule_utils.pyexocross_cross_sections", fake)
    config = SpectroscopyConfig(
        output_path=tmp_path / "unused.nc", hitran_cache_dir=tmp_path, species_name="H2O",
        line_source="exomol", line_engine="cpp", exomol_dir=tmp_path,  # PyExoCross is the default
    )
    bands = [SpectralBandConfig("a", 100.0, 110.0, 1.0), SpectralBandConfig("b", 200.0, 210.0, 0.5)]
    result = stream_exomol_lines(config, bands, [(300.0, 1.0e5)])
    assert [grid.size for grid in calls] == [11, 21]
    assert [providers[0].sigma_cm2_molecule[-1] for providers in result] == [100.0, 200.0]
    assert not result[0][0].fits_mt_ckd
