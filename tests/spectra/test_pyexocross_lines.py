import bz2
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from pyharp.spectra.config import SpectralBandConfig, SpectroscopyConfig
from pyharp.spectra.exomol_lines import find_exomol_line_lists
from pyharp.spectra.exomol_stream import stream_cross_sections
from pyharp.spectra.hitran_molecule_utils import stream_exomol_lines
from pyharp.spectra.pyexocross_lines import pyexocross_cross_sections
from pyharp.spectra.spectrum import compute_absorption_spectrum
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


def write_common_line_list(directory, iso="12C-16O", seed=0):
    """Write a line list that the two codes read alike."""
    write_line_list(directory, iso, seed=seed)
    # The two codes differ for J pairs (a1), for J beyond the table and, by m, for |dJ| = 2: list every J.
    (directory / f"{iso}__H2.broad").write_text("".join(f"a0 {0.08 - 0.001 * k:.4f} {0.6 - 0.01 * k:.3f} {k}\n" for k in range(31)))
    (directory / f"{iso}__He.broad").write_text("".join(f"a0 {0.04 + 0.001 * k:.4f} 0.5 {k}\n" for k in range(31)))
    definition = {
        "isotopologue": {"mass_in_Da": hapi.molecularMass(5, seed + 1)},
        "dataset": {"states": {"states_file_fields": STATES_FIELDS}},
    }
    (directory / f"{iso}__Test.def.json").write_text(json.dumps(definition))


def compute(directory, grid, states, *, kernel=False, diluent={"h2": 1.0}, **options):
    line_lists = find_exomol_line_lists(directory, "CO")
    options |= dict(molecule_id=5, diluent=diluent, abundance=hapi.abundance)
    if kernel:
        return stream_cross_sections(line_lists, grid, states, **options, **CONSTANTS).cross_section
    return pyexocross_cross_sections(line_lists, grid, states, species_name="CO", **options)


GRID = np.linspace(100.013, 260.013, 1601)  # no point lies exactly at the cutoff of a line


# Self broadening has no file, so that the .def default stands in.
@pytest.mark.parametrize("diluent", [{"h2": 1.0}, {"h2": 0.7, "he": 0.2, "self": 0.1}])
def test_matches_the_compiled_kernel(tmp_path, diluent):
    pytest.importorskip("pyexocross")
    for seed, iso in enumerate(("12C-16O", "13C-16O")):
        write_common_line_list(tmp_path, iso, seed)
    got = compute(tmp_path, GRID, STATES, diluent=diluent)
    expected = compute(tmp_path, GRID, STATES, diluent=diluent, kernel=True)
    assert (expected.max(axis=1) > 0.0).all()
    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=1e-9 * expected.max())


# The .pf file lists every 100 K and differs from the sum over the states, which PyExoCross uses elsewhere.
@pytest.mark.parametrize("threshold", [0.0, 1e-22])
def test_the_pf_file_is_used_at_every_temperature(tmp_path, threshold):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    states = [(1000.0, 1.0), (1000.5, 1.0), (1050.0, 1.0)]
    got = compute(tmp_path, GRID, states, intensity_threshold=threshold)
    expected = compute(tmp_path, GRID, states, intensity_threshold=threshold, kernel=True)
    everything = compute(tmp_path, GRID, states, kernel=True)
    assert np.array_equal(expected, everything) == (threshold == 0.0)
    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=1e-9 * expected.max())
    with pytest.raises(ValueError, match="3500 K lies outside"):
        compute(tmp_path, GRID, [(3500.0, 1.0)])


def test_ranges_isotopologues_and_states_without_lines_are_zero(tmp_path):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    alone = compute(tmp_path, GRID, [(1000.0, 1.0)])
    assert alone.max() > 0.0
    # above every line, but within the last transition file, and above that file
    for start in (398.0 + 26.0, 5000.0):
        np.testing.assert_array_equal(compute(tmp_path, np.arange(start, start + 5.0), [(1000.0, 1.0)]), 0.0)

    write_common_line_list(tmp_path, "13C-16O", 1)
    for path in tmp_path.glob("13C-16O*.trans.bz2"):  # one line at 1.9 * 2 = 3.8 cm^-1
        path.write_bytes(bz2.compress(b"           2            1 1.0E+00\n"))
    np.testing.assert_array_equal(compute(tmp_path, GRID, [(1000.0, 1.0)]), alone)


def test_a_state_that_underflows_is_zero(tmp_path):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    path = tmp_path / "12C-16O__Test.states.bz2"  # exp(-c2 * 60000 / 100) underflows
    rows = [line.split() for line in bz2.decompress(path.read_bytes()).decode().splitlines()]
    path.write_bytes(bz2.compress("".join(f"{i} {float(e) + 60000.0:.6f} {g} {j}\n" for i, e, g, j in rows).encode()))
    got = compute(tmp_path, GRID, [(100.0, 1.0), (1000.0, 1.0)])
    assert got[0].max() == 0.0 and got[1].max() > 0.0


def test_empty_levels_at_an_unlisted_temperature_give_zero(tmp_path):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    path = tmp_path / "12C-16O__Test.states.bz2"  # the sum over the states is exactly zero at 100.5 K
    rows = [line.split() for line in bz2.decompress(path.read_bytes()).decode().splitlines()]
    path.write_bytes(bz2.compress("".join(f"{i} {float(e) + 60000.0:.6f} {g} {j}\n" for i, e, g, j in rows).encode()))
    for threshold in (0.0, 1e-30):
        np.testing.assert_array_equal(compute(tmp_path, GRID, [(100.5, 1.0)], intensity_threshold=threshold), 0.0)


@pytest.mark.parametrize("folder", ["work", "with space"])
def test_the_temporary_folder_is_made_in_the_work_folder(tmp_path, monkeypatch, folder):
    write_common_line_list(tmp_path)
    used = []
    fake = types.ModuleType("pyexocross")

    def cross_sections(**options):
        used.append(options["read_path"])
        raise ValueError("Empty result with the input filter values.")

    fake.cross_sections = cross_sections
    monkeypatch.setitem(sys.modules, "pyexocross", fake)
    assert compute(tmp_path, GRID, STATES, work_dir=tmp_path / folder).max() == 0.0
    # PyExoCross does not quote the path in its shell command.
    assert used and all((str(tmp_path / folder) in path) == (folder == "work") for path in used)


def test_a_full_disk_is_reported(tmp_path, monkeypatch):
    write_common_line_list(tmp_path)
    fake = types.ModuleType("pyexocross")

    def cross_sections(**options):
        (Path(options["read_path"]) / "CO" / "decompressed").mkdir(exist_ok=True)
        return types.SimpleNamespace(data={})

    fake.cross_sections = cross_sections
    monkeypatch.setitem(sys.modules, "pyexocross", fake)
    monkeypatch.setattr("pyharp.spectra.pyexocross_lines.shutil.disk_usage", lambda path: types.SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="is full"):
        compute(tmp_path, GRID, STATES)


@pytest.mark.parametrize("species, iso", [("H2O", "1H2-16O"), ("CO", "12C-16O")])
def test_the_library_function_uses_the_engine(tmp_path, monkeypatch, species, iso):
    write_line_list(tmp_path, iso)
    monkeypatch.setattr(
        "pyharp.spectra.hitran_molecule_utils.pyexocross_cross_sections",
        lambda line_lists, grid, states, **options: np.full((len(states), grid.size), 3.0),
    )
    config = SpectroscopyConfig(
        output_path=tmp_path / "unused.nc", hitran_cache_dir=tmp_path / "h", species_name=species,
        line_source="exomol", line_engine="cpp", exomol_dir=tmp_path,
    )
    spectrum = compute_absorption_spectrum(config, SpectralBandConfig("a", 100.0, 110.0, 1.0), 300.0, 1.0e5)
    np.testing.assert_array_equal(spectrum.sigma_line_cm2_molecule, 3.0)
    np.testing.assert_array_equal(spectrum.sigma_cia_cm2_molecule, 0.0)  # no MT_CKD for H2O


def test_transition_files_of_any_name_are_read(tmp_path):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    states = [(1000.0, 1.0)]
    expected = compute(tmp_path, GRID, states)
    for names in (("0000-0200", "0200-0400"), ("A-X", "ERJ")):
        for path, name in zip(sorted(tmp_path.glob("*.trans.bz2")), names):
            path.rename(tmp_path / f"12C-16O__Test__{name}.trans.bz2")
        np.testing.assert_allclose(compute(tmp_path, GRID, states), expected, rtol=1e-12)


def test_a_single_point_is_computed(tmp_path):
    pytest.importorskip("pyexocross")
    write_common_line_list(tmp_path)
    got = compute(tmp_path, GRID[300:301], STATES)
    assert got.shape == (len(STATES), 1)
    np.testing.assert_allclose(got, compute(tmp_path, GRID, STATES)[:, 300:301], rtol=1e-6)


def test_a_missing_definition_is_explained(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyexocross", types.ModuleType("pyexocross"))
    write_common_line_list(tmp_path)
    (tmp_path / "12C-16O__Test.def.json").unlink()
    with pytest.raises(FileNotFoundError, match="Test.def.json. Download it"):
        compute(tmp_path, GRID, STATES)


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
