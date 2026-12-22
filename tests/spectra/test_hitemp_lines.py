import argparse
import bz2
import json
import os
import zipfile

import numpy as np
import pytest

from pyharp.spectra.atm_overview import line_source_options, validate_hitemp_files, validate_line_sources
from pyharp.spectra.config import SpectralBandConfig, SpectroscopyConfig
from pyharp.spectra.hitemp_lines import (
    C2_CM_K,
    T_REF_K,
    _parse_par_float,
    derive_hitemp_table,
    filter_temperatures_k,
    find_hitemp_files,
    has_hitemp_files,
    hitemp_download_hint,
    missing_h2o_files,
    max_line_strength,
    prepare_hitemp_table,
)
from pyharp.spectra.hitran_molecule_utils import build_line_provider, download_hitran_lines


DEFAULT_HEADER = {"table_type": "column-fixed", "number_of_rows": -1, "order": [], "format": {}, "default": {}}


def par_line(molec, iso, nu, sw, elower, gamma_air=0.07, gamma_self=0.3):
    gamma_air_field = f"{gamma_air:.4f}"[1:]  # HITRAN writes ".0700"
    line = (
        f"{molec:2d}{iso:1s}{nu:12.6f}{sw:10.3E}{1.0:10.3E}{gamma_air_field}{gamma_self:5.3f}"
        f"{elower:10.4f}{0.70:4.2f}{0.0:8.6f}" + " " * 60 + f"{'000000':6s}{'0' * 12:12s} {1.0:7.1f}{1.0:7.1f}"
    )
    assert len(line) == 160
    return line


def unit_partition_sum(molecule_id, iso, temperature):
    return 1.0


def write_par(path, lines):
    path.write_text("".join(line + "\n" for line in lines))


def prepare(tmp_path, hitemp_dir, **overrides):
    kwargs = dict(
        hitemp_dir=hitemp_dir,
        table_dir=tmp_path / "cache",
        table_name="tab",
        molecule_id=1,
        local_iso_ids=(1, 10),
        wavenumber_min_cm1=100.0,
        wavenumber_max_cm1=200.0,
        temperature_range_k=(296.0, 296.0),
        min_line_strength=1.0e-27,
        default_header=DEFAULT_HEADER,
        partition_sum=unit_partition_sum,
    )
    kwargs.update(overrides)
    return prepare_hitemp_table(**kwargs)


def table_lines(tmp_path):
    return (tmp_path / "cache" / "tab.data").read_text().splitlines()


def test_find_hitemp_files_uses_newest_edition_sorted_by_range(tmp_path):
    for name in [
        "02_00100-00200_HITEMP2010.zip",
        "02_00000-00100_HITEMP2010.zip",
        "02_HITEMP2024.par.bz2",
        "01_00000-00050_HITEMP2010.zip",
        "02_HITEMP2024.par.bz2.crdownload",
    ]:
        (tmp_path / name).write_bytes(b"")
    (co2,) = find_hitemp_files(tmp_path, 2)
    assert co2.path.name == "02_HITEMP2024.par.bz2"
    assert (co2.wavenumber_min_cm1, co2.wavenumber_max_cm1) == (0.0, float("inf"))

    (tmp_path / "02_HITEMP2024.par.bz2").unlink()
    names = [item.path.name for item in find_hitemp_files(tmp_path, 2)]
    assert names == ["02_00000-00100_HITEMP2010.zip", "02_00100-00200_HITEMP2010.zip"]

    with pytest.raises(FileNotFoundError):
        find_hitemp_files(tmp_path, 6)


@pytest.mark.parametrize(
    "duplicate_name",
    ["02_HITEMP2024.par.bz2", "02_HITEMP2024.zip", "retained/02_HITEMP2024.par"],
)
def test_find_hitemp_files_rejects_duplicate_sources_in_newest_edition(tmp_path, duplicate_name):
    (tmp_path / "02_HITEMP2024.par").write_bytes(b"")
    duplicate = tmp_path / duplicate_name
    duplicate.parent.mkdir(parents=True, exist_ok=True)
    duplicate.write_bytes(b"")

    with pytest.raises(ValueError, match="Duplicate HITEMP sources"):
        find_hitemp_files(tmp_path, 2)


def test_find_hitemp_files_keeps_distinct_chunks_in_newest_edition(tmp_path):
    for name in ("02_00000-01000_HITEMP2024.zip", "02_01000-02000_HITEMP2024.par.bz2"):
        (tmp_path / name).write_bytes(b"")

    files = find_hitemp_files(tmp_path, 2)

    assert [(item.wavenumber_min_cm1, item.wavenumber_max_cm1) for item in files] == [
        (0.0, 1000.0),
        (1000.0, 2000.0),
    ]


def test_prepare_filters_range_isotopologue_and_molecule(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    lines = [
        par_line(1, "1", 50.0, 1e-20, 0.0),  # below range
        par_line(1, "1", 150.0, 1e-20, 0.0),
        par_line(1, "2", 160.0, 1e-20, 0.0),  # isotopologue not requested
        par_line(1, "0", 170.0, 1e-20, 0.0),  # isotopologue 10
        par_line(2, "1", 180.0, 1e-20, 0.0),  # other molecule
        par_line(1, "1", 250.0, 1e-20, 0.0),  # above range
    ]
    write_par(hitemp_dir / "01_HITEMP2010.par", lines)

    assert prepare(tmp_path, hitemp_dir) == 2
    assert table_lines(tmp_path) == [lines[1], lines[3]]
    header = json.loads((tmp_path / "cache" / "tab.header").read_text())
    assert header["number_of_rows"] == 2
    assert header["table_name"] == "tab"


def test_prepare_parent_keeps_lines_without_strength_pruning(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    cold = par_line(1, "1", 150.0, 1e-20, 0.0)
    hot_band = par_line(1, "1", 160.0, 1e-30, 5000.0)
    write_par(hitemp_dir / "01_HITEMP2010.par", [cold, hot_band])

    assert prepare(tmp_path, hitemp_dir) == 2
    assert table_lines(tmp_path) == [cold, hot_band]
    assert prepare(tmp_path, hitemp_dir, temperature_range_k=(296.0, 1500.0)) == 2
    assert table_lines(tmp_path) == [cold, hot_band]


def test_derive_rescreens_parent_over_a_narrower_range(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    cold = par_line(1, "1", 150.0, 1e-20, 0.0)
    hot_band = par_line(1, "1", 160.0, 1e-30, 5000.0)
    write_par(hitemp_dir / "01_HITEMP2010.par", [cold, hot_band])
    assert prepare(tmp_path, hitemp_dir, temperature_range_k=(10.0, 2000.0)) == 2

    def derive(temperatures_k):
        return derive_hitemp_table(
            parent_dir=tmp_path / "cache",
            parent_name="tab",
            table_dir=tmp_path / "child",
            table_name="child",
            temperatures_k=temperatures_k,
            partition_sum=unit_partition_sum,
        )

    assert derive((250.0, 350.0)) == 1
    assert (tmp_path / "child" / "child.data").read_text().splitlines() == [cold]
    assert derive((1300.0, 1700.0)) == 2
    with pytest.raises(ValueError, match="outside the parent"):
        derive((1500.0, 2500.0))

    # A rebuilt parent invalidates the child built from it.
    child_header = tmp_path / "child" / "child.header"
    before = json.loads(child_header.read_text())["pyharp_hitemp"]
    prepare(tmp_path, hitemp_dir, temperature_range_k=(10.0, 3000.0))
    derive((1300.0, 1700.0))
    assert json.loads(child_header.read_text())["pyharp_hitemp"] != before


def test_filter_temperatures_include_the_run_temperatures():
    temperatures = filter_temperatures_k((800.0, 1000.0, 1200.0))
    assert {800.0, 1000.0, 1200.0} <= set(temperatures)
    assert len(temperatures) > 3
    assert list(filter_temperatures_k((300.0,))) == [300.0]


def test_prepare_reuses_a_parent_whose_range_covers_the_request(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    write_par(hitemp_dir / "01_HITEMP2010.par", [par_line(1, "1", 150.0, 1e-20, 0.0)])
    prepare(tmp_path, hitemp_dir, temperature_range_k=(10.0, 2500.0))
    data_path = tmp_path / "cache" / "tab.data"
    os.utime(data_path, ns=(10**18, 10**18))  # a rebuild within the clock step would keep the time
    mtime = data_path.stat().st_mtime_ns
    assert prepare(tmp_path, hitemp_dir, temperature_range_k=(10.0, 2000.0)) == 1
    assert data_path.stat().st_mtime_ns == mtime
    prepare(tmp_path, hitemp_dir, temperature_range_k=(10.0, 3000.0))
    assert data_path.stat().st_mtime_ns != mtime


def test_max_line_strength_matches_hitran_temperature_scaling():
    nu = np.asarray([1000.0])
    sw = np.asarray([1e-20])
    elower = np.asarray([2000.0])
    strength = max_line_strength(
        nu=nu,
        sw=sw,
        elower=elower,
        local_iso_id=np.asarray([1]),
        molecule_id=1,
        temperatures_k=[1000.0],
        partition_sum=lambda m, i, t: t / 296.0,
    )
    c2 = 1.4388028496642257
    expected = (
        1e-20
        * (296.0 / 1000.0)
        * np.exp(-c2 * 2000.0 / 1000.0)
        / np.exp(-c2 * 2000.0 / 296.0)
        * (1 - np.exp(-c2 * 1000.0 / 1000.0))
        / (1 - np.exp(-c2 * 1000.0 / 296.0))
    )
    np.testing.assert_allclose(strength, [expected], rtol=1e-12)


def test_prepare_reads_zip_and_bz2_and_reuses_cache(tmp_path):
    lines = [par_line(1, "1", 120.0, 1e-20, 0.0), par_line(1, "1", 180.0, 1e-20, 0.0)]
    zip_dir = tmp_path / "zip"
    zip_dir.mkdir()
    with zipfile.ZipFile(zip_dir / "01_00100-00150_HITEMP2010.zip", "w") as archive:
        archive.writestr("01_100-150_HITEMP2010.par", lines[0] + "\n")
    with zipfile.ZipFile(zip_dir / "01_00150-00200_HITEMP2010.zip", "w") as archive:
        archive.writestr("01_150-200_HITEMP2010.par", lines[1] + "\r\n")
    assert prepare(tmp_path, zip_dir) == 2
    assert table_lines(tmp_path) == lines

    bz2_dir = tmp_path / "bz2"
    bz2_dir.mkdir()
    (bz2_dir / "01_HITEMP2024.par.bz2").write_bytes(bz2.compress("".join(l + "\n" for l in lines).encode()))
    assert prepare(tmp_path, bz2_dir) == 2
    data_path = tmp_path / "cache" / "tab.data"
    os.utime(data_path, ns=(10**18, 10**18))
    mtime = data_path.stat().st_mtime_ns
    assert prepare(tmp_path, bz2_dir) == 2
    assert data_path.stat().st_mtime_ns == mtime
    assert prepare(tmp_path, bz2_dir, refresh=True) == 2
    assert data_path.stat().st_mtime_ns != mtime


def test_parse_par_float_handles_exponents_without_e():
    assert _parse_par_float(b" 1.000-100") == pytest.approx(1.0e-100)
    assert _parse_par_float(b"2.5D-03") == pytest.approx(2.5e-3)


def test_config_names_hitemp_tables_by_temperature_range(tmp_path):
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=100.0, wavenumber_max_cm1=200.0, resolution_cm1=1.0)
    config = SpectroscopyConfig(
        output_path=tmp_path / "out.nc",
        hitran_cache_dir=tmp_path,
        species_name="H2O",
        line_source="hitemp",
        hitemp_dir=tmp_path,
        hitemp_temperatures_k=(1500.0, 300.0, 900.0),
    )
    # H2O tables must keep the h2o_ prefix: the line provider keys the MT_CKD pedestal on it.
    assert config.resolved_line_table_name(band) == "h2o_lines_100_200_hitemp_300_1500K"
    assert config.resolved_hitemp_parent_table_name(band) == "h2o_lines_100_200_hitemp"
    assert config.resolved_hitemp_parent_temperature_range_k() == (10.0, 2000.0)
    hot = SpectroscopyConfig(
        output_path=tmp_path / "out.nc",
        hitran_cache_dir=tmp_path,
        line_source="hitemp",
        hitemp_dir=tmp_path,
        hitemp_temperatures_k=(2000.0, 2500.0),
    )
    assert hot.resolved_hitemp_parent_temperature_range_k() == (10.0, 2500.0)
    with pytest.raises(ValueError, match="hitemp_dir"):
        SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path, line_source="hitemp")
    with pytest.raises(ValueError, match="line_source"):
        SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path, line_source="exomol")


def test_download_hitran_lines_builds_hapi_table_from_hitemp(tmp_path):
    pytest.importorskip("hapi")
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    write_par(
        hitemp_dir / "02_HITEMP2024.par",
        [par_line(2, "1", 667.0, 1e-19, 0.0), par_line(2, "1", 700.0, 1e-19, 0.0), par_line(2, "1", 900.0, 1e-19, 0.0)],
    )
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=650.0, wavenumber_max_cm1=720.0, resolution_cm1=0.5)
    config = SpectroscopyConfig(
        output_path=tmp_path / "out.nc",
        hitran_cache_dir=tmp_path / "hitran",
        species_name="CO2",
        line_source="hitemp",
        hitemp_dir=hitemp_dir,
        hitemp_temperatures_k=(300.0, 1500.0),
    )
    line_db = download_hitran_lines(config, band)
    assert line_db.cache_dir == tmp_path / "hitran" / "hitemp" / line_db.table_name
    assert (line_db.wavenumber_min_cm1, line_db.wavenumber_max_cm1) == (625.0, 745.0)

    provider = build_line_provider(config, line_db)
    sigma = provider.cross_section_cm2_molecule(band.grid(), temperature_k=1500.0, pressure_pa=1.0e5)
    grid = band.grid()
    assert sigma[np.argmin(abs(grid - 667.0))] > 100 * sigma[np.argmin(abs(grid - 685.0))]
    assert sigma[np.argmin(abs(grid - 700.0))] > 0.0


def test_line_source_options_use_hitemp_only_for_species_with_files(tmp_path):
    (tmp_path / "01_00000-00050_HITEMP2010.zip").write_bytes(b"")
    (tmp_path / "02_HITEMP2024.par.bz2").write_bytes(b"")
    assert has_hitemp_files(tmp_path, 1) and not has_hitemp_files(tmp_path, 11)

    args = argparse.Namespace(hitemp_dir=tmp_path, refresh_hitran=True, line_temperatures_k=(25.0, 225.0, 425.0))
    assert line_source_options(args, "H2O", temperature_k=225.0) == {
        "line_engine": "hapi",
        "line_source": "hitemp",
        "hitemp_dir": tmp_path,
        "hitemp_temperatures_k": (25.0, 225.0, 425.0),
        "refresh_hitran": True,
    }
    assert line_source_options(args, "NH3", temperature_k=225.0) == {"refresh_hitran": True, "line_engine": "hapi"}

    args.hitemp_tables_ready = True
    assert line_source_options(args, "CO2", temperature_k=225.0)["refresh_hitran"] is False
    assert line_source_options(args, "NH3", temperature_k=225.0) == {"refresh_hitran": True, "line_engine": "hapi"}

    single = argparse.Namespace(hitemp_dir=tmp_path, refresh_hitran=False)
    assert line_source_options(single, "CO2", temperature_k=300.0)["hitemp_temperatures_k"] == (300.0,)
    assert line_source_options(argparse.Namespace(refresh_hitran=False), "CO2", temperature_k=300.0) == {
        "refresh_hitran": False,
        "line_engine": "hapi",
    }
    fast = argparse.Namespace(hitemp_dir=tmp_path, refresh_hitran=False, line_engine="fast")
    assert line_source_options(fast, "CO2", temperature_k=300.0)["line_engine"] == "fast"
    assert line_source_options(fast, "NH3", temperature_k=300.0)["line_engine"] == "fast"


def test_dump_cli_rejects_a_hitemp_dir_without_hitemp_files(tmp_path, monkeypatch, capsys):
    from pyharp.spectra.dump_cli import main

    argv = ["pyharp-dump", "xsection", "--species", "H2O", "--wn-range=1000,1100", "--hitemp-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):
        main()
    assert "contains no HITEMP files" in capsys.readouterr().err


def test_hitemp_parent_keeps_line_strong_at_unsampled_run_temperature(tmp_path):
    hapi = pytest.importorskip("hapi")
    molecule_id, isotope, nu = 6, 1, 1000.0
    elower, requested_temperature, threshold = 6334.017365924143, 1663.175709102804, 1.0e-27
    q_ref = hapi.partitionSum(molecule_id, isotope, T_REF_K)

    def scale(temperature):
        return (
            q_ref
            / hapi.partitionSum(molecule_id, isotope, temperature)
            * np.exp(-C2_CM_K * elower * (1.0 / temperature - 1.0 / T_REF_K))
            * (-np.expm1(-C2_CM_K * nu / temperature))
            / (-np.expm1(-C2_CM_K * nu / T_REF_K))
        )

    line = par_line(
        molecule_id,
        "1",
        nu,
        1.06 * threshold / scale(requested_temperature),
        elower,
    )
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    write_par(hitemp_dir / "06_HITEMP2020.par", [line])
    overrides = dict(
        molecule_id=molecule_id,
        local_iso_ids=(isotope,),
        wavenumber_min_cm1=975.0,
        wavenumber_max_cm1=1025.0,
        temperature_range_k=(10.0, 2000.0),
        min_line_strength=threshold,
        partition_sum=hapi.partitionSum,
    )

    assert prepare(tmp_path, hitemp_dir, **overrides) == 1
    assert derive_hitemp_table(
        parent_dir=tmp_path / "cache",
        parent_name="tab",
        table_dir=tmp_path / "child",
        table_name="child",
        temperatures_k=(requested_temperature,),
        partition_sum=hapi.partitionSum,
    ) == 1

    band = SpectralBandConfig("h3", 975.0, 1025.0, 0.1)
    common = dict(
        output_path=tmp_path / "unused.nc",
        hitran_cache_dir=tmp_path / "hitran",
        species_name="CH4",
        isotopologue_ids=(1,),
        line_source="hitemp",
        hitemp_dir=hitemp_dir,
        min_line_strength=threshold,
    )
    hapi_config = SpectroscopyConfig(**common)
    fast_config = SpectroscopyConfig(**common, line_engine="fast")
    hapi_database = download_hitran_lines(hapi_config, band)
    fast_database = download_hitran_lines(fast_config, band)
    grid = np.asarray([nu])
    hapi_sigma = build_line_provider(hapi_config, hapi_database).cross_section_cm2_molecule(
        grid, requested_temperature, 101325.0
    )
    fast_sigma = build_line_provider(fast_config, fast_database).cross_section_cm2_molecule(
        grid, requested_temperature, 101325.0
    )
    assert hapi_sigma[0] > 0.0
    np.testing.assert_allclose(fast_sigma, hapi_sigma, rtol=1.0e-10)

    screened_config = SpectroscopyConfig(
        **common, hitemp_temperatures_k=(requested_temperature,)
    )
    screened_database = download_hitran_lines(screened_config, band)
    screened_provider = build_line_provider(screened_config, screened_database)
    assert screened_provider.cross_section_cm2_molecule(
        grid, requested_temperature, 101325.0
    )[0] > 0.0
    offscreen_temperature = requested_temperature + 1.0
    with pytest.raises(ValueError, match="screened HITEMP table"):
        screened_provider.cross_section_cm2_molecule(
            grid, offscreen_temperature, 101325.0
        )
    with pytest.raises(ValueError, match="screened HITEMP table"):
        screened_provider.absorption_coefficient_cm1(
            grid, offscreen_temperature, 101325.0
        )


def test_fast_provider_rejects_screened_hitemp_child_offscreen(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    lines = [
        par_line(1, "1", 130.0, 1.0e-20, 0.0),
        par_line(1, "1", 160.0, 1.0e-30, 5000.0),
    ]
    write_par(hitemp_dir / "01_HITEMP2010.par", lines)
    band = SpectralBandConfig("h3_guard", 150.0, 170.0, 0.05)
    common = dict(
        output_path=tmp_path / "unused.nc",
        hitran_cache_dir=tmp_path / "hitran",
        species_name="H2O",
        isotopologue_ids=(1,),
        line_source="hitemp",
        hitemp_dir=hitemp_dir,
        min_line_strength=1.0e-27,
    )
    screened_config = SpectroscopyConfig(
        **common, hitemp_temperatures_k=(296.0,)
    )
    screened_database = download_hitran_lines(screened_config, band)
    fast_config = SpectroscopyConfig(**common, line_engine="fast")
    unpruned_database = download_hitran_lines(fast_config, band)
    grid = np.asarray([160.0])
    reference = build_line_provider(
        fast_config, unpruned_database
    ).cross_section_cm2_molecule(grid, 1500.0, 101325.0)
    assert reference[0] > 0.0

    screened_fast_provider = build_line_provider(fast_config, screened_database)
    with pytest.raises(ValueError, match="screened HITEMP table"):
        screened_fast_provider.cross_section_cm2_molecule(
            grid, 1500.0, 101325.0
        )


def test_hitemp_parent_rebuilds_legacy_strength_pruned_cache_without_partition_sums(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    line = par_line(1, "1", 150.0, 1.0e-30, 0.0)
    write_par(hitemp_dir / "01_HITEMP2010.par", [line])
    prepare(tmp_path, hitemp_dir)

    data_path = tmp_path / "cache" / "tab.data"
    header_path = tmp_path / "cache" / "tab.header"
    header = json.loads(header_path.read_text())
    header["number_of_rows"] = 0
    header["size_in_bytes"] = 0
    header["pyharp_hitemp"].pop("strength_pruned", None)
    data_path.write_text("")
    header_path.write_text(json.dumps(header))

    def fail_partition_sum(*args):
        raise AssertionError("parent construction must not evaluate partition sums")

    assert prepare(tmp_path, hitemp_dir, partition_sum=fail_partition_sum) == 1
    rebuilt = json.loads(header_path.read_text())["pyharp_hitemp"]
    assert rebuilt["strength_pruned"] is False
    assert rebuilt["min_line_strength"] == 1.0e-27


def check_files(hitemp_dir, species, line_sources=None, wn_range=(100.0, 200.0)):
    args = argparse.Namespace(hitemp_dir=hitemp_dir, exomol_dir=None, line_sources=line_sources, hitran_dir=hitemp_dir / "h")
    validate_line_sources(args, argparse.ArgumentParser(), species)
    validate_hitemp_files(args, argparse.ArgumentParser(), [wn_range])
    return args.line_sources


def test_missing_hitemp_files_are_named(tmp_path, capsys):
    with pytest.raises(SystemExit):
        check_files(tmp_path, ["CO", "HCN"])
    error = capsys.readouterr().err
    assert "contains no HITEMP files" in error and "05_HITEMP2019.par.bz2 from https://hitran.org/hitemp/" in error
    (tmp_path / "02_HITEMP2024.par.bz2").touch()
    assert check_files(tmp_path, ["CO2", "CO", "HCN"]) == {"CO2": "hitemp", "CO": "hitran", "HCN": "hitran"}
    output = capsys.readouterr().out
    assert output.count("using HITRAN lines") == 1 and output.startswith("CO: no HITEMP files")
    check_files(tmp_path, ["CO"], {"CO": "hitran"})
    assert capsys.readouterr().out == ""
    for name, message in (("CO", "05_HITEMP2019.par.bz2"), ("HCN", "HITEMP has no HCN")):
        with pytest.raises(SystemExit):
            check_files(tmp_path, [name], {name: "hitemp"})
        assert message in capsys.readouterr().err


def test_missing_h2o_chunk_is_an_error(tmp_path, capsys):
    for name in ("00000-00050", "00050-00150", "00250-00350"):
        (tmp_path / f"01_{name}_HITEMP2010.zip").touch()
    assert check_files(tmp_path, ["H2O"], wn_range=(20.0, 125.0)) == {"H2O": "hitemp"}
    with pytest.raises(SystemExit):
        check_files(tmp_path, ["H2O"], wn_range=(20.0, 126.0))  # the line wings reach the next file
    error = capsys.readouterr().err
    assert "01_00150-00250_HITEMP2010.zip" in error and "00250-00350" not in error
    assert missing_h2o_files(tmp_path, [(40000.0, 41000.0)]) == []
    assert "01_*_HITEMP2010.zip" in hitemp_download_hint("H2O")
    (tmp_path / "unsplit").mkdir()
    (tmp_path / "unsplit" / "01_HITEMP2010.par").touch()
    assert missing_h2o_files(tmp_path / "unsplit", [(0.0, 30000.0)]) == []
