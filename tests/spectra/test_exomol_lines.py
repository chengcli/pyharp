import argparse
import bz2
import re

import numpy as np
import pytest
import xarray as xr

from pyharp.spectra import exomol_stream
from pyharp.spectra.atm_overview import line_source_options, parse_line_sources
from pyharp.spectra.config import (
    SpectralBandConfig,
    SpectroscopyConfig,
    resolve_hitran_species,
    supported_hitran_species_names,
)
from pyharp.spectra.dump_cli import build_parser, main
from pyharp.spectra.exomol_lines import (
    _line_list_broadening,
    find_exomol_line_lists,
    has_exomol_files,
    load_exomol_table,
    partition_sum_note,
    read_broadening,
    read_states,
)
from pyharp.spectra import atm_overview, plot_cli
from pyharp.spectra.hitran_molecule_utils import build_line_provider, download_hitran_lines, load_hitran_line_list, report_exomol_table_size, stream_exomol_lines
from pyharp.spectra.molecules import (
    EXOMOL_ISOTOPOLOGUES,
    HITRAN_MOLECULES,
    MOLECULE_IDS,
    NUCLIDES,
    abundance,
    molecular_mass,
    natural_abundance,
    nuclides,
)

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
        line_source="exomol", line_engine="fast", exomol_dir=exomol_dir, exomol_engine="cpp", broadening_composition="H2:1",
    )
    return SpectroscopyConfig(**{**options, **overrides})


BAND = SpectralBandConfig("b", 2100.0, 2200.0, 0.01)


def prepared(tmp_path, exomol_dir, **overrides):
    config = config_for(tmp_path, exomol_dir, **overrides)
    line_db = download_hitran_lines(config, BAND)
    return config, line_db


def test_every_exomol_isotopologue_matches_its_hitran_id_or_nuclides():
    for species, names in EXOMOL_ISOTOPOLOGUES.items():
        molecule = MOLECULE_IDS[species]
        assert len(set(names.values())) == len(names)
        for name, iso_id in names.items():
            mass = sum(count * NUCLIDES[nuclide][0] for nuclide, count in nuclides(name))
            assert molecular_mass(molecule, iso_id) == pytest.approx(mass, abs=0.01), (species, name)
            if iso_id <= 100:
                assert hapi.ISO[(molecule, iso_id)][4].replace("p", "+") == species
                assert natural_abundance(name) == pytest.approx(hapi.abundance(molecule, iso_id), rel=0.08), (species, name)
        if max(names.values()) > 100:
            assert sum(natural_abundance(name) for name in names) <= 1.0 + 1e-3


def test_hitran_molecules_match_hapi():
    ids = {}
    for (molecule, iso_id), entry in hapi.ISO.items():
        ids.setdefault((molecule, entry[4]), set()).add(iso_id)
    assert len(ids) == len(HITRAN_MOLECULES)
    for (molecule, name), isotopologues in ids.items():
        species = resolve_hitran_species(name)  # also HAPI's NOp and H3p
        assert HITRAN_MOLECULES[species.name] == (molecule, len(isotopologues))
        assert species.molecule_id == molecule and species.in_hitran
        assert set(species.isotopologue_ids) <= isotopologues
    prefixes = {resolve_hitran_species(name).line_table_prefix for name in supported_hitran_species_names()}
    assert len(prefixes) == len(supported_hitran_species_names()) == len(MOLECULE_IDS)


def test_natural_abundance_counts_equivalent_arrangements():
    assert natural_abundance("12C-13C") == pytest.approx(2 * 0.9893 * 0.0107)
    assert natural_abundance("12C-12C-13C") == pytest.approx(2 * natural_abundance("12C-13C-12C"))
    assert natural_abundance("1H2-2H_p") == pytest.approx(3 * 0.99984426**2 * 0.00015574)
    assert natural_abundance("48Ti-16O") == pytest.approx(0.7372 * 0.99757)
    assert natural_abundance("trans-31P2-1H-2H") == pytest.approx(2 * 0.99984426 * 0.00015574)
    assert natural_abundance("1H2-15O") == 0.0


@pytest.mark.parametrize(
    ("species", "iso", "variable"), [("TiO", "48Ti-16O", "sigma_line_tio"), ("H3O+", "1H3-16O_p", "sigma_line_h3o_p")]
)
def test_dump_computes_species_that_only_exomol_has(tmp_path, monkeypatch, species, iso, variable):
    write_line_list(tmp_path / "db", iso=iso)
    grid = ["--wn-range=2100,2200", "--resolution", "0.1", "--hitran-dir", str(tmp_path / "h")]
    db = ["--exomol-dir", str(tmp_path / "db"), "--exomol-engine", "cpp"]
    monkeypatch.setattr("sys.argv", ["pyharp-dump", "xsection", "--species", species.lower(), *db, *grid, "--output", str(tmp_path / "a.nc")])
    main()
    alone = xr.load_dataset(tmp_path / "a.nc")
    assert alone[variable].max() > 0.0
    composition = ["--composition", f"He:0.99,{species}:0.01", "--broadening-composition", "self:1"]
    monkeypatch.setattr("sys.argv", ["pyharp-dump", "xsection", *composition, *db, *grid, "--output", str(tmp_path / "b.nc")])
    main()
    mixed = xr.load_dataset(tmp_path / "b.nc")
    np.testing.assert_allclose(mixed[variable], alone[variable], rtol=1e-12)
    molecule = resolve_hitran_species(species).molecule_id
    assert abundance(molecule, EXOMOL_ISOTOPOLOGUES[species][iso]) == natural_abundance(iso)


def test_isotopologues_without_natural_abundance_are_left_out(tmp_path):
    write_line_list(tmp_path / "db", iso="1H2-15O")
    config = config_for(tmp_path, tmp_path / "db", species_name="H2O")
    with pytest.raises(ValueError, match="naturally occurring"):
        stream_exomol_lines(config, [BAND], [(300.0, 1.0e5)])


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
    # J" = 0; J" = 1 without a pair record; J" = 1, J' = 2 with one.
    np.testing.assert_allclose(lines["gamma_h2"], np.array([0.08, 0.07, 0.09]))
    np.testing.assert_allclose(lines["n_h2"], [0.6, 0.5, 0.7])
    np.testing.assert_allclose(lines["gamma_self"], 0.07)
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


def test_definition_without_default_broadening(tmp_path):
    none = "None # Default value of Lorentzian half-width\nNone # Default value of temperature exponent\n"
    db = write_line_list(tmp_path / "db", definition=none)
    widths, notes = _line_list_broadening(find_exomol_line_lists(db, "CO")[0])
    assert widths["air"].evaluate(np.zeros(1), np.ones(1)) == (0.07, 0.5) == widths["self"].evaluate(np.zeros(1), np.ones(1))
    assert len(notes) == 2 and all("generic" in note for note in notes)
    (db / "12C-16O__air.broad").write_text("a0 0.0600 0.700 0\n")
    widths, notes = _line_list_broadening(find_exomol_line_lists(db, "CO")[0])
    assert widths["self"].evaluate(np.zeros(1), np.ones(1)) == (0.06, 0.7)
    assert notes == ["self: air widths, as ExoMol gives no self or default ones"]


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


def test_k_resolved_records_are_averaged_and_m0_extends_them(tmp_path):
    path = tmp_path / "x.broad"
    j_lower, j_upper = np.array([1.0, 1.0, 2.0, 30.0, 30.0]), np.array([2.0, 1.0, 1.0, 29.0, 31.0])
    # J Ka Kc of both states, in either order; the tail is listed for |m| >= 24 only
    a5 = "a5 0.10 0.7 1 1 1 1 0 1\na5 0.12 0.9 1 0 1 1 1 0\na5 0.08 0.6 2 1 1 1 1 0\na5 0.06 0.6 1 0 1 2 1 2\n"
    path.write_text(a5 + "m0 0.005 -0.3 -24\nm0 0.030 0.3 24\nm0 0.5 0.5 2\n")
    widths = read_broadening(path)
    np.testing.assert_allclose(widths.evaluate(j_lower, j_upper)[0], [0.07, 0.11, 0.07, 0.005, 0.030])
    np.testing.assert_allclose(widths.evaluate(j_lower, j_upper)[1], [0.6, 0.8, 0.6, -0.3, 0.3])
    path.write_text("m1 0.10 0.7 -2 0\nm1 0.08 0.5 -2 1\nm1 0.05 0.5 2 0\nm1 0.07 0.5 1 0\n")
    np.testing.assert_allclose(read_broadening(path).evaluate(j_lower, j_upper)[0], [0.05, 0.07, 0.09, 0.09, 0.05])


def test_broadening_notes_name_averaged_and_unusable_files(tmp_path):
    db = write_line_list(tmp_path / "db")
    (db / "12C-16O__air.broad").write_text("m1 0.10 0.7 1 0\nm1 0.08 0.5 1 1\n")
    (db / "12C-16O__N2.broad").write_text("c1 0.10 0.7 1 0\n")
    widths, notes = _line_list_broadening(find_exomol_line_lists(db, "CO")[0])
    assert set(widths) == {"air", "h2", "self"}
    assert "air: mean over K of the widths in 12C-16O__air.broad" in notes
    assert any(note.startswith("n2: 12C-16O__N2.broad was not usable") for note in notes)


def test_partition_function_that_contradicts_the_states_is_reported(tmp_path, capsys):
    energy, g = np.array([0.0, np.nan, 500.0]), np.array([1.0, np.nan, 3.0])
    q = 1.0 + 3.0 * np.exp(-1.4388 * 500.0 / 1000.0)
    assert partition_sum_note("X", energy, g, np.array([1000.0]), np.array([q])) is None
    assert "is 2 at 1000 K" in partition_sum_note("X", energy, g, np.array([1000.0]), np.array([2.0 * q]))
    # N2 lists excited electronic states only; at 70 K their sum is zero.
    assert partition_sum_note("X", energy + 49756.0, g, np.array([70.0, 1000.0]), np.array([q, q])) is None
    db = write_line_list(tmp_path / "db")
    prepared(tmp_path, db)
    assert "check the ExoMol data of 12C-16O" in capsys.readouterr().out
    stream_exomol_lines(config_for(tmp_path, db), [BAND], [(1000.0, 1.0e5)])
    assert "check the ExoMol data of 12C-16O" in capsys.readouterr().out


def test_a_table_larger_than_the_disk_is_refused(tmp_path, monkeypatch, capsys):
    config = config_for(tmp_path, write_line_list(tmp_path / "db"))
    report_exomol_table_size(config, BAND)
    assert "line table takes up to about" in capsys.readouterr().out
    monkeypatch.setattr("shutil.disk_usage", lambda path: argparse.Namespace(free=1.0))
    with pytest.raises(RuntimeError, match="pyharp-dump needs no table"):
        report_exomol_table_size(config, BAND)


@pytest.mark.parametrize("command", ["overview", "attenuation", "transmission"])
@pytest.mark.parametrize("engine", [None, "cpp"])
def test_plot_composition_uses_exomol_lines(tmp_path, monkeypatch, capsys, command, engine):
    write_line_list(tmp_path / "db" / "TiO", iso="48Ti-16O")
    (tmp_path / "db" / "TiO" / "48Ti-16O__Test.def.json").write_text("{}")  # else it would be downloaded
    used = []

    def pyexocross(line_lists, grid, states, **options):
        used.append(states)
        return np.array([np.full(grid.size, temperature_k * 1.0e-22) for temperature_k, _ in states])

    if engine is None:  # the default is PyExoCross, which CI does not install
        monkeypatch.setattr("pyharp.spectra.atm_overview.import_pyexocross", lambda: None)
        monkeypatch.setattr("pyharp.spectra.hitran_molecule_utils.pyexocross_cross_sections", pyexocross)
        for kernel in ("stream_cross_sections", "voigt_cross_section", "voigt_cross_section_cpp"):
            monkeypatch.setattr(f"pyharp.spectra.hitran_molecule_utils.{kernel}", lambda *args, **kwargs: pytest.fail("used pyharp's kernel"))
    monkeypatch.setattr("pyharp.spectra.exomol_download.urlopen", lambda *args, **kwargs: pytest.fail("no download is needed"))
    figure = tmp_path / f"figure.{'pdf' if command == 'overview' else 'png'}"
    extra = ["--manifest", str(tmp_path / "sources.json")] if command == "overview" else []
    plot_cli.main([
        command, "--composition", "TiO:0.1,He:0.9", "--exomol-dir", str(tmp_path / "db"), "--hitran-dir", str(tmp_path / "h"),
        "--temperature-k", "1000", "--pressure-bar", "1", "--wn-range=2100,2200", "--output", str(figure), *extra,
        *(["--exomol-engine", engine] if engine else []),
    ])
    assert figure.stat().st_size > 0
    assert len(used) == (engine is None)
    # Only the overview marks single lines, which needs a table of them.
    assert ("TiO lines: EXOMOL table" in capsys.readouterr().out) == (command == "overview")
    assert (tmp_path / "h" / "exomol").exists() == (command == "overview")


def test_overview_pages_get_the_exomol_lines_of_their_state_and_range(tmp_path, monkeypatch):
    write_line_list(tmp_path / "db" / "TiO", iso="48Ti-16O")
    (tmp_path / "db" / "TiO" / "48Ti-16O__Test.def.json").write_text("{}")  # else it would be downloaded
    monkeypatch.setattr("pyharp.spectra.atm_overview.import_pyexocross", lambda: None)
    monkeypatch.setattr(
        "pyharp.spectra.hitran_molecule_utils.pyexocross_cross_sections",
        lambda line_lists, grid, states, **options: np.array([grid * temperature_k for temperature_k, _ in states]),
    )
    pages = []

    def compute(tasks):
        for args, wn_range in tasks:
            products = atm_overview.compute_mixture_overview_products(args, wn_range=wn_range)
            pages.append((args.temperature_k, wn_range, products))
            yield products

    monkeypatch.setattr("pyharp.spectra.atm_overview._parallel_mixture_overview_products", compute)
    plot_cli.main([
        "overview", "--composition", "TiO:0.1,He:0.9", "--exomol-dir", str(tmp_path / "db"), "--hitran-dir", str(tmp_path / "h"),
        "--temperature-k", "500,1000", "--pressure-bar", "1,0.1", "--wn-range=2100,2150", "--wn-range=2150,2200",
        "--output", str(tmp_path / "figure.pdf"),
    ])
    assert [page[:2] for page in pages] == [(t, r) for t in (500.0, 1000.0) for r in ((2100.0, 2150.0), (2150.0, 2200.0))]
    for temperature_k, _, products in pages:
        (term,) = products.species_terms
        np.testing.assert_allclose(term.sigma_line_cm2_molecule, products.spectrum.wavenumber_cm1 * temperature_k)
        assert term.line_list_wavenumber_cm1.size > 0


def test_plot_species_without_hitran_lines_is_a_clear_error(capsys):
    for options, message in (
        (["--species", "TiO"], "HITRAN has no TiO lines"),
        (["--species", "CO", "--exomol-dir", "db"], "need --composition"),
    ):
        with pytest.raises(SystemExit):
            plot_cli.main(["overview", *options, "--wn-range=2100,2200"])
        assert message in capsys.readouterr().err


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
        (["--line-source", "CO2:exomol"], "not computed"),
    ],
)
def test_dump_cli_rejects_unusable_options(tmp_path, monkeypatch, capsys, extra, message):
    write_line_list(tmp_path / "db")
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


@pytest.mark.parametrize("target", [["--species", "CO"], ["--composition", "He:0.9,CO:0.1"]], ids=["species", "composition"])
@pytest.mark.parametrize("command", ["xsection", "transmission"])
def test_dump_streams_and_matches_the_table(tmp_path, monkeypatch, capsys, command, target):
    write_line_list(tmp_path / "db")
    write_line_list(tmp_path / "db", iso="13C-16O", trans=TRANS[:2], q_scale=2.0)
    passes = []
    original = exomol_stream.iter_text_blocks
    monkeypatch.setattr(exomol_stream, "iter_text_blocks", lambda path, size: passes.append(path) or original(path, size))
    ranges = [(2100, 2140), (2120, 2180)]
    results = {}
    for engine in ("cpp", "fast"):
        if engine == "fast":  # the reference: a line table and the numpy engine
            monkeypatch.setattr("pyharp.spectra.dump_cli.stream_exomol_species", lambda *args, **kwargs: {})
        monkeypatch.setattr("sys.argv", [
            "pyharp-dump", command, *target, "--exomol-engine", "cpp", "--exomol-dir", str(tmp_path / "db"), *(["--line-engine", "fast"] if engine == "fast" else []),
            "--hitran-dir", str(tmp_path / engine), "--output", str(tmp_path / f"{engine}.nc"), "--resolution", "0.1",
            "--temperature-k", "300,900", "--pressure-bar", "1,0.01", "--del-temperature-k=-20,0,20",
            "--broadening-composition", "H2:0.8,He:0.2", *(f"--wn-range={lo},{hi}" for lo, hi in ranges),
        ])
        main()
        results[engine] = [xr.load_dataset(tmp_path / f"{engine}_{lo}_{hi}.nc") for lo, hi in ranges]
        output = capsys.readouterr().out
        assert "fallback: he->air" in output or target[0] == "--composition"
    assert len(passes) == 2  # one pass per file for all ranges and states
    assert not (tmp_path / "cpp" / "exomol").exists()
    for fast, cpp in zip(results["fast"], results["cpp"]):
        assert fast.sizes["del_temperature"] == 3 and fast.sizes["pressure"] == 2
        assert list(fast.variables) == list(cpp.variables)
        assert cpp.attrs == {**fast.attrs, "exomol_line_species": "CO", "exomol_line_engine": "cpp"}
        for name in fast.data_vars:
            np.testing.assert_allclose(cpp[name], fast[name], rtol=1e-9, atol=0.0, err_msg=name)
        varying = [name for name in fast.data_vars if "co" in name and fast[name].dims[-1] == "wavenumber"]
        assert varying and all(float(fast[name].std()) > 0.0 for name in varying)


def test_streaming_ignores_missing_chunks_between_ranges_and_reports_no_lines(tmp_path):
    root = write_line_list(tmp_path / "db", trans_suffix="__02100-02200.trans.bz2")
    config = config_for(tmp_path, root, line_engine="cpp", min_line_strength=0.0)
    band = SpectralBandConfig("b", 2130.0, 2160.0, 1.0)
    [[provider]] = stream_exomol_lines(config, [band], [(300.0, 1.0e5)])
    assert provider.cross_section_cm2_molecule(band.grid(), 300.0, 1.0e5).max() > 0.0
    with pytest.raises(ValueError, match="another grid, temperature or pressure"):
        provider.cross_section_cm2_molecule(band.grid(), 301.0, 1.0e5)
    with pytest.raises(FileNotFoundError, match="missing chunks"):
        stream_exomol_lines(config, [band, SpectralBandConfig("c", 3000.0, 3010.0, 1.0)], [(300.0, 1.0e5)])
    (root / "12C-16O__Test__03000-04400.trans").write_text("")
    bands = [band, SpectralBandConfig("c", 3100.0, 3110.0, 1.0)]  # nothing is needed from 2200-3000
    [[near], [far]] = stream_exomol_lines(config, bands, [(300.0, 1.0e5)], workers=2)
    np.testing.assert_array_equal(near.sigma_cm2_molecule, provider.sigma_cm2_molecule)
    assert not far.sigma_cm2_molecule.any()
    with pytest.raises(RuntimeError, match="No ExoMol lines"):
        stream_exomol_lines(config, bands[1:], [(300.0, 1.0e5)])


def test_dump_reports_a_missing_continuum_file_before_streaming(tmp_path, monkeypatch):
    write_line_list(tmp_path / "db", iso="1H2-16O")
    monkeypatch.setattr("pyharp.spectra.mt_ckd_h2o.default_mt_ckd_h2o_data_path", lambda: tmp_path / "none.nc")
    monkeypatch.setattr(exomol_stream, "iter_text_blocks", lambda *args: pytest.fail("streamed"))
    monkeypatch.setattr("sys.argv", [
        "pyharp-dump", "xsection", "--species", "H2O", "--exomol-engine", "cpp", "--exomol-dir", str(tmp_path / "db"),
        "--hitran-dir", str(tmp_path / "h"), "--wn-range=2100,2200",
    ])
    with pytest.raises(FileNotFoundError, match="MT_CKD_H2O"):
        main()
