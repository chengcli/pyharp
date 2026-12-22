import argparse
import bz2
import re

import numpy as np
import pytest

from pyharp.spectra.atm_overview import line_source_options, parse_line_sources
from pyharp.spectra.config import SpectralBandConfig, SpectroscopyConfig
from pyharp.spectra.dump_cli import build_parser, main
from pyharp.spectra.exomol_lines import (
    EXOMOL_ISOTOPOLOGUES,
    find_exomol_line_lists,
    has_exomol_files,
    load_exomol_table,
    read_broadening,
    read_states,
)
from pyharp.spectra.hitran_molecule_utils import build_line_provider, download_hitran_lines, load_hitran_line_list

hapi = pytest.importorskip("hapi")

# id, energy, g, J. The last column of the third state holds an unpaired quote, as NH3 symmetry labels do.
STATES = [(1, 0.0, 1, 0, "e"), (2, 3.845, 3, 1, "e"), (4, 2143.271, 1, 0, 'A"1'), (5, 2147.081, 3, 1, "e"), (6, 2154.7, 5, 2, "e")]
# upper, lower, A
TRANS = [(5, 1, 12.0), (4, 2, 35.0), (6, 2, 14.0)]
DEF = """EXOMOL.def                 # ID
4400.00                    # Maximum wavenumber (in cm-1)
0.0700                     # Default value of Lorentzian half-width for all lines (in cm-1/bar)
0.500                      # Default value of temperature exponent for all lines
"""


def write_line_list(root, iso="12C-16O", trans=TRANS, name="Test", trans_suffix=".trans.bz2", definition=DEF, q_scale=1.0):
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{iso}__{name}"
    text = "".join(f"{i:12d} {e:12.6f} {g:6d} {j:7d} {label}\n" for i, e, g, j, label in STATES)
    (root / f"{stem}.states.bz2").write_bytes(bz2.compress(text.encode()))
    text = "".join(f"{u:12d} {l:12d} {a:10.4E} 1.0\n" for u, l, a in trans)
    data = bz2.compress(text.encode()) if trans_suffix.endswith("bz2") else text.encode()
    (root / f"{stem}{trans_suffix}").write_bytes(data)
    (root / f"{stem}.pf").write_text("".join(f"{t:8.1f} {q_scale * 0.36 * t:15.4f}\n" for t in range(1, 3001)))
    if definition:
        (root / f"{stem}.def").write_text(definition)
    (root / f"{iso}__H2.broad").write_text("a0 0.0800 0.600 0\na0 0.0700 0.500 1\na1 0.0900 0.700 1 2\n")
    return root


def config_for(tmp_path, exomol_dir, **overrides):
    options = dict(
        output_path=tmp_path / "out.nc", hitran_cache_dir=tmp_path / "cache", species_name="CO",
        line_source="exomol", line_engine="fast", exomol_dir=exomol_dir, broadening_composition="H2:1",
    )
    return SpectroscopyConfig(**{**options, **overrides})


BAND = SpectralBandConfig("b", 2100.0, 2200.0, 0.01)


def prepared(tmp_path, exomol_dir, **overrides):
    config = config_for(tmp_path, exomol_dir, **overrides)
    line_db = download_hitran_lines(config, BAND)
    return config, line_db


def test_isotopologue_order_matches_hitran_masses():
    for species, names in EXOMOL_ISOTOPOLOGUES.items():
        molecule = {"H2O": 1, "CO2": 2, "O3": 3, "CO": 5, "CH4": 6, "O2": 7, "NH3": 11, "N2": 22, "H2S": 31, "H2": 45}[species]
        for iso_id, name in enumerate(names, start=1):
            mass = sum(int(a) * int(n or 1) for a, n in re.findall(r"(\d+)[A-Z][a-z]?(\d*)", name))
            assert hapi.molecularMass(molecule, iso_id) == pytest.approx(mass, abs=0.12), (species, name)


def test_read_states_ignores_quotes_and_marks_missing_ids(tmp_path):
    write_line_list(tmp_path)
    energy, degeneracy, j = read_states(tmp_path / "12C-16O__Test.states.bz2")
    assert np.isnan(energy[3]) and energy[5] == 2147.081 and degeneracy[6] == 5 and j[6] == 2


def test_table_holds_hitran_style_lines(tmp_path):
    write_line_list(tmp_path / "db")
    _, line_db = prepared(tmp_path, tmp_path / "db")
    lines, metadata = load_exomol_table(line_db.cache_dir, line_db.table_name)
    assert line_db.table_name == "co_lines_2075_2225_exomol"
    np.testing.assert_allclose(lines["nu"], [2147.081, 2139.426, 2150.855])
    # First line written out by hand: abundance g' A / (8 pi c nu^2 Q) exp(-c2 E/T) (1 - exp(-c2 nu/T)).
    c2, nu = 1.4387769, 2147.081
    expected = 0.986544 * 3 * 12.0 / (8 * np.pi * 2.99792458e10 * nu**2 * 0.36 * 296) * (1 - np.exp(-c2 * nu / 296))
    assert lines["sw"][0] == pytest.approx(expected, rel=1e-5)
    # J" = 0; J" = 1 without a pair record; J" = 1, J' = 2 with one. Widths go from per bar to per atm.
    np.testing.assert_allclose(lines["gamma_h2"], np.array([0.08, 0.07, 0.09]) * 1.01325)
    np.testing.assert_allclose(lines["n_h2"], [0.6, 0.5, 0.7])
    np.testing.assert_allclose(lines["gamma_self"], 0.07 * 1.01325)
    assert metadata["broadeners"] == ["air", "h2", "self"]


@pytest.mark.parametrize("temperature_k", [200.0, 1500.0])
def test_integrated_cross_section_equals_intensity_from_first_principles(tmp_path, temperature_k):
    write_line_list(tmp_path / "db", trans=TRANS[:1])
    config, line_db = prepared(tmp_path, tmp_path / "db")
    grid = BAND.grid()
    sigma = build_line_provider(config, line_db).cross_section_cm2_molecule(grid, temperature_k, 1.0e3)
    c2, nu = 1.4387769, 2147.081
    expected = 0.986544 * 3 * 12.0 / (8 * np.pi * 2.99792458e10 * nu**2 * 0.36 * temperature_k) * (1 - np.exp(-c2 * nu / temperature_k))
    assert np.trapezoid(sigma, grid) == pytest.approx(expected, rel=1e-3)


def test_partition_function_out_of_range_is_an_error(tmp_path):
    write_line_list(tmp_path / "db")
    config, line_db = prepared(tmp_path, tmp_path / "db")
    with pytest.raises(ValueError, match="outside the ExoMol partition function"):
        build_line_provider(config, line_db).cross_section_cm2_molecule(BAND.grid(), 3500.0, 1.0e5)


def test_provider_uses_listed_broadener_and_reports_defaults(tmp_path):
    write_line_list(tmp_path / "db")
    config, line_db = prepared(tmp_path, tmp_path / "db", broadening_composition="H2:0.8,He:0.2")
    provider = build_line_provider(config, line_db)
    assert provider.diluent == {"h2": 0.8, "air": 0.2}
    assert "he->air" in provider.broadening_summary() and "default gamma=0.07" in provider.broadening_summary()
    config = config_for(tmp_path, tmp_path / "db")
    assert "default" not in build_line_provider(config, line_db).broadening_summary()
    assert load_hitran_line_list(config, BAND, line_db).wavenumber_cm1.tolist() == pytest.approx([2139.426, 2147.081, 2150.855])


def test_h2o_table_keeps_the_pedestal_prefix(tmp_path):
    write_line_list(tmp_path / "db", iso="1H2-16O")
    _, line_db = prepared(tmp_path, tmp_path / "db", species_name="H2O")
    assert line_db.table_name.startswith("h2o_")


def test_isotopologues_merge_with_own_partition_function_and_shared_widths(tmp_path):
    write_line_list(tmp_path / "db")
    write_line_list(tmp_path / "db", iso="13C-16O", q_scale=2.0)
    (tmp_path / "db" / "13C-16O__H2.broad").unlink()
    _, line_db = prepared(tmp_path, tmp_path / "db")
    lines, _ = load_exomol_table(line_db.cache_dir, line_db.table_name)
    first, second = (lines[lines["local_iso_id"] == iso] for iso in (1, 2))
    np.testing.assert_allclose(second["sw"] / first["sw"], hapi.abundance(5, 2) / hapi.abundance(5, 1) / 2.0)
    np.testing.assert_allclose(second["gamma_h2"], first["gamma_h2"])


def test_table_is_reused_until_a_source_changes(tmp_path):
    write_line_list(tmp_path / "db")
    _, line_db = prepared(tmp_path, tmp_path / "db")
    data = line_db.cache_dir / f"{line_db.table_name}.lines.bin"
    before = data.stat().st_mtime_ns
    prepared(tmp_path, tmp_path / "db")
    assert data.stat().st_mtime_ns == before
    write_line_list(tmp_path / "db", trans=TRANS[:1])
    _, line_db = prepared(tmp_path, tmp_path / "db")
    assert load_exomol_table(line_db.cache_dir, line_db.table_name)[0].shape == (1,)
    assert sorted(path.name for path in line_db.cache_dir.iterdir()) == sorted(
        f"{line_db.table_name}{suffix}" for suffix in (".lines.bin", ".pf.npz", ".json")
    )


def test_missing_transition_chunk_is_an_error(tmp_path):
    write_line_list(tmp_path / "db", trans_suffix="__02000-02100.trans")
    with pytest.raises(FileNotFoundError, match="2100-2225"):
        prepared(tmp_path, tmp_path / "db")
    write_line_list(tmp_path / "db", trans_suffix="__02100-02300.trans")
    _, line_db = prepared(tmp_path, tmp_path / "db")
    assert load_exomol_table(line_db.cache_dir, line_db.table_name)[0].shape == (6,)


def test_unknown_state_is_an_error(tmp_path):
    write_line_list(tmp_path / "db", trans=[(3, 1, 1.0)])
    with pytest.raises(ValueError, match="missing from the .states file"):
        prepared(tmp_path, tmp_path / "db")


def test_two_datasets_for_one_isotopologue_are_rejected(tmp_path):
    write_line_list(tmp_path / "db")
    write_line_list(tmp_path / "db", name="Other")
    with pytest.raises(ValueError, match="Several ExoMol line lists"):
        find_exomol_line_lists(tmp_path / "db", "CO")


def test_missing_default_broadening_is_an_error(tmp_path):
    write_line_list(tmp_path / "db", definition=None)
    with pytest.raises(ValueError, match="no air .broad file"):
        prepared(tmp_path, tmp_path / "db")


def test_ambiguous_pairs_fall_back_to_lower_j(tmp_path):
    path = tmp_path / "x.broad"
    path.write_text("a0 0.05 0.5 0\na0 0.04 0.4 1\na1 0.06 0.6 0 1\na1 0.07 0.6 0 1\n")
    gamma, n = read_broadening(path).evaluate(np.array([0.0, 30.0]), np.array([1.0, 31.0]))
    assert gamma.tolist() == [0.05, 0.04] and n.tolist() == [0.5, 0.4]


def test_m_records_follow_the_branch(tmp_path):
    path = tmp_path / "x.broad"
    j_lower, j_upper = np.array([2.0, 2.0, 2.0, 0.0, 9.0]), np.array([1.0, 2.0, 3.0, 1.0, 8.0])
    path.write_text("m0 0.01 0.1 -2\nm0 0.02 0.2 -1\nm0 0.03 0.3 1\nm0 0.04 0.4 2\nm0 0.05 0.5 3\n")
    assert read_broadening(path).evaluate(j_lower, j_upper)[0].tolist() == [0.01, 0.04, 0.05, 0.03, 0.01]
    path.write_text("m0 0.03 0.3 1\nm0 0.04 0.4 2\nm0 0.05 0.5 3\n")
    assert read_broadening(path).evaluate(j_lower, j_upper)[0].tolist() == [0.04, 0.04, 0.05, 0.03, 0.05]


def test_config_needs_the_fast_engine_and_a_directory(tmp_path):
    with pytest.raises(ValueError, match="fast"):
        config_for(tmp_path, tmp_path, line_engine="hapi")
    with pytest.raises(ValueError, match="exomol_dir"):
        config_for(tmp_path, None)


def test_line_source_selection(tmp_path):
    write_line_list(tmp_path / "db")
    (tmp_path / "05_HITEMP2019.par.bz2").write_bytes(b"")
    assert has_exomol_files(tmp_path / "db", "CO") and not has_exomol_files(tmp_path / "db", "CO2")
    args = argparse.Namespace(exomol_dir=tmp_path / "db", line_engine="fast")
    assert line_source_options(args, "CO", temperature_k=300.0)["line_source"] == "exomol"
    assert "line_source" not in line_source_options(args, "CO2", temperature_k=300.0)
    args.hitemp_dir = tmp_path
    with pytest.raises(ValueError, match="both HITEMP and ExoMol"):
        line_source_options(args, "CO", temperature_k=300.0)
    for source in ("hitemp", "exomol"):
        args.line_sources = parse_line_sources(f"co:{source}")
        assert line_source_options(args, "CO", temperature_k=300.0)["line_source"] == source
    args.line_sources = parse_line_sources("CO:hitran")
    assert "line_source" not in line_source_options(args, "CO", temperature_k=300.0)


@pytest.mark.parametrize("value", ["CO", "CO:foo", "XX:exomol", "CO:exomol,CO:hitran"])
def test_parse_line_sources_rejects_bad_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_line_sources(value)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "need --line-engine fast"),
        (["--line-engine", "fast", "--line-source", "CO2:exomol"], "not computed"),
        (["--line-engine", "fast", "--exomol-dir", "EMPTY"], "contains no ExoMol line list"),
    ],
)
def test_dump_cli_rejects_unusable_options(tmp_path, monkeypatch, capsys, extra, message):
    write_line_list(tmp_path / "db")
    (tmp_path / "EMPTY").mkdir()
    monkeypatch.chdir(tmp_path)
    argv = ["pyharp-dump", "xsection", "--species", "CO", "--exomol-dir", "db", "--wn-range=2100,2200", *extra]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):
        main()
    assert message in capsys.readouterr().err


def test_dump_parser_accepts_exomol_options():
    args = build_parser().parse_args(
        ["xsection", "--species", "CO", "--exomol-dir", "db", "--line-source", "CO:exomol,H2O:hitemp", "--line-engine", "fast"]
    )
    assert args.line_sources == {"CO": "exomol", "H2O": "hitemp"}
