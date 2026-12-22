import contextlib
import copy
import io
import json

import numpy as np
import pytest
from scipy.special import wofz

from pyharp.spectra.config import SpectralBandConfig, SpectroscopyConfig
from pyharp.spectra.hitran_molecule_utils import (
    _line_source_band,
    FastLineProvider,
    HapiLineProvider,
    LineDatabase,
    build_line_provider,
    download_hitran_lines,
    load_hitran_line_list,
)
from pyharp.spectra.line_kernel import load_line_table, voigt_cross_section, voigt_cross_section_cpp

hapi = pytest.importorskip("hapi")


class CppLineProvider(FastLineProvider):
    engine = "cpp"


def par_line(molec, iso, nu, sw, elower, gamma_air=0.07, gamma_self=0.3, n_air=0.7, delta_air=-0.002):
    gamma_air_field = f"{gamma_air:.4f}"[1:]  # HITRAN writes ".0700"
    line = (
        f"{molec:2d}{iso:1s}{nu:12.6f}{sw:10.3E}{1.0:10.3E}{gamma_air_field}{gamma_self:5.3f}"
        f"{elower:10.4f}{n_air:4.2f}{delta_air:8.5f}" + " " * 60 + f"{'000000':6s}{'0' * 12:12s} {1.0:7.1f}{1.0:7.1f}"
    )
    assert len(line) == 160
    return line


def write_table(table_dir, table_name, lines):
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / f"{table_name}.data").write_text("".join(line + "\n" for line in lines))
    header = copy.deepcopy(hapi.HITRAN_DEFAULT_HEADER)
    header.update(table_name=table_name, number_of_rows=len(lines))
    (table_dir / f"{table_name}.header").write_text(json.dumps(header))


LINES_CO2 = [
    par_line(2, "1", 660.0, 3e-19, 0.0),
    par_line(2, "1", 667.4, 1e-18, 100.0),
    par_line(2, "2", 668.1, 5e-20, 600.0, delta_air=0.003),
    par_line(2, "1", 690.0, 2e-21, 3000.0),
    par_line(2, "1", 700.0, 1e-30, 0.0),  # below the intensity threshold
]


def cross_sections(tmp_path, table_name, lines, grid, temperature_k, pressure_pa, diluent, provider=FastLineProvider):
    table_dir = tmp_path / table_name
    write_table(table_dir, table_name, lines)
    kwargs = dict(cache_dir=table_dir, diluent=diluent, available_broadener_keys=("air", "self"))
    with contextlib.redirect_stdout(io.StringIO()):
        ref = HapiLineProvider(table_name, **kwargs).cross_section_cm2_molecule(grid, temperature_k, pressure_pa)
    got = provider(table_name, **kwargs).cross_section_cm2_molecule(grid, temperature_k, pressure_pa)
    return ref, got


@pytest.mark.parametrize("provider", [FastLineProvider, CppLineProvider])
@pytest.mark.parametrize(
    "temperature_k, pressure_pa, diluent",
    [(296.0, 1.0e5, {"air": 1.0}), (1200.0, 2.0e7, {"air": 0.7, "self": 0.3}), (150.0, 1.0, {"self": 1.0})],
)
def test_engines_match_hapi_voigt(tmp_path, temperature_k, pressure_pa, diluent, provider):
    # 694.9 and 635.0 put grid points exactly at nu +/- 25 cm^-1 of the 660/669.9 lines.
    grid = np.concatenate([np.arange(630.0, 700.0, 0.05), [635.0, 694.9]])
    grid.sort()
    ref, got = cross_sections(tmp_path, "co2_lines_630_700", LINES_CO2, grid, temperature_k, pressure_pa, diluent, provider)
    assert ref.max() > 0.0
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12 * ref.max())


@pytest.mark.parametrize("provider", [FastLineProvider, CppLineProvider])
def test_engines_match_hapi_h2o_pedestal(tmp_path, provider):
    lines = [par_line(1, "1", 1000.0, 1e-20, 200.0), par_line(1, "2", 1003.0, 3e-21, 50.0, delta_air=0.01)]
    grid = np.arange(970.0, 1035.0, 0.1)
    ref, got = cross_sections(tmp_path, "h2o_lines_970_1035", lines, grid, 500.0, 1.0e6, {"air": 0.8, "self": 0.2}, provider)
    assert (ref == 0.0).any() and ref.max() > 0.0  # the pedestal clips the far wings to zero
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12 * ref.max())


@pytest.mark.parametrize("delta_air", [-0.002, 0.0, 0.002])
@pytest.mark.parametrize("pressure_atm", [1.0, 100.0])
def test_h2o_pedestal_matches_scipy_at_shifted_wing(tmp_path, delta_air, pressure_atm):
    nu, strength, temperature, wing = 1000.0, 1.0e-20, 296.0, 25.0
    lines = [par_line(1, "1", nu, strength, 0.0, delta_air=delta_air)]
    grid = np.linspace(nu - wing, nu + wing, 2001)
    table_name = "h2o_lines_pedestal"
    table_dir = tmp_path / table_name
    write_table(table_dir, table_name, lines)
    gamma_d = nu * np.sqrt(
        2.0 * hapi.cBolts * temperature * np.log(2.0)
        / (hapi.molecularMass(1, 1) * 1.66053873e-24)
        / hapi.cc**2
    )
    cte = np.sqrt(np.log(2.0)) / gamma_d
    shift = delta_air * pressure_atm
    y = 0.07 * pressure_atm * cte
    amplitude = strength * cte / np.sqrt(np.pi)
    raw = amplitude * wofz((grid - nu - shift) * cte + 1j * y).real
    pedestal = amplitude * wofz(wing * cte + 1j * y).real
    expected = np.where((grid > nu - wing) & (grid <= nu + wing), np.maximum(raw - pedestal, 0.0), 0.0)

    kwargs = dict(cache_dir=table_dir, diluent={"air": 1.0}, available_broadener_keys=("air", "self"))
    for provider_type in (HapiLineProvider, FastLineProvider, CppLineProvider):
        with contextlib.redirect_stdout(io.StringIO()):
            actual = provider_type(table_name, **kwargs).cross_section_cm2_molecule(
                grid, temperature, pressure_atm * 101325.0
            )
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-12 * expected.max())


def test_fast_engine_absorption_coefficient_matches_hapi(tmp_path):
    table_dir = tmp_path / "co2_lines_630_700"
    write_table(table_dir, "co2_lines_630_700", LINES_CO2)
    grid = np.arange(640.0, 690.0, 0.5)
    kwargs = dict(cache_dir=table_dir, diluent={"air": 1.0}, available_broadener_keys=("air", "self"))
    with contextlib.redirect_stdout(io.StringIO()):
        ref = HapiLineProvider("co2_lines_630_700", **kwargs).absorption_coefficient_cm1(grid, 400.0, 5.0e4)
    got = FastLineProvider("co2_lines_630_700", **kwargs).absorption_coefficient_cm1(grid, 400.0, 5.0e4)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12 * ref.max())


@pytest.mark.parametrize("subtract_wing_pedestal", [False, True])
def test_blocking_does_not_change_the_result(tmp_path, subtract_wing_pedestal):
    table_dir = tmp_path / "tab"
    write_table(table_dir, "tab", LINES_CO2)
    lines = load_line_table(table_dir, "tab")
    grid = np.arange(630.0, 700.0, 0.05)

    def compute(max_pairs):
        return voigt_cross_section(
            lines,
            grid,
            temperature_k=800.0,
            pressure_atm=1.0,
            diluent={"air": 1.0},
            intensity_threshold=1e-27,
            wing_cm1=25.0,
            partition_sum=hapi.PYTIPS,
            molecular_mass=hapi.molecularMass,
            faddeeva=hapi.hum1_wei,
            boltzmann_cgs=hapi.cBolts,
            speed_of_light_cgs=hapi.cc,
            subtract_wing_pedestal=subtract_wing_pedestal,
            max_pairs=max_pairs,
        )

    whole = compute(1 << 30)
    assert whole.max() > 0.0
    # 7 pairs is smaller than any single line's window, so every block holds one line.
    for max_pairs in (7, 1000, 1500):
        np.testing.assert_allclose(compute(max_pairs), whole, rtol=1e-12, atol=1e-14 * whole.max())


def kernel_options(**changes):
    options = dict(
        temperature_k=800.0,
        pressure_atm=1.0,
        diluent={"air": 1.0},
        intensity_threshold=1e-27,
        wing_cm1=25.0,
        partition_sum=hapi.PYTIPS,
        molecular_mass=hapi.molecularMass,
        boltzmann_cgs=hapi.cBolts,
        speed_of_light_cgs=hapi.cc,
    )
    return {**options, **changes}


@pytest.mark.parametrize("subtract_wing_pedestal", [False, True])
@pytest.mark.parametrize("pressure_atm", [1e-6, 0.1, 300.0])
@pytest.mark.parametrize("grid_kind", ["regular", "irregular", "sparse", "one point"])
def test_cpp_kernel_matches_fast_on_any_grid(tmp_path, grid_kind, pressure_atm, subtract_wing_pedestal):
    rng = np.random.default_rng(1)
    centers = np.sort(rng.uniform(600.0, 740.0, 300))
    write_table(
        tmp_path / "tab",
        "tab",
        [
            par_line(2, str(1 + i % 3), nu, 10.0 ** rng.uniform(-28, -19), rng.uniform(0, 4000), delta_air=rng.uniform(-9e-3, 9e-3))
            for i, nu in enumerate(centers)
        ],
    )
    lines = load_line_table(tmp_path / "tab", "tab")
    grid = {
        "regular": np.arange(630.0, 700.0, 0.01),
        "irregular": np.sort(np.concatenate([rng.uniform(630.0, 700.0, 500), lines["nu"], lines["nu"] + 25.0])),
        "sparse": np.arange(600.0, 750.0, 50.0),
        "one point": np.array([667.0]),
    }[grid_kind]
    options = kernel_options(pressure_atm=pressure_atm, subtract_wing_pedestal=subtract_wing_pedestal)
    ref = voigt_cross_section(lines, grid, faddeeva=hapi.hum1_wei, **options)
    got = voigt_cross_section_cpp(lines, grid, **options)
    assert ref.max() > 0.0
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-13 * ref.max())


def test_cpp_kernel_handles_empty_input_and_rejects_unsorted_grids(tmp_path):
    write_table(tmp_path / "tab", "tab", LINES_CO2)
    lines = load_line_table(tmp_path / "tab", "tab")
    assert voigt_cross_section_cpp(lines[:0], np.array([660.0]), **kernel_options()).tolist() == [0.0]
    assert voigt_cross_section_cpp(lines, np.array([]), **kernel_options()).size == 0
    assert voigt_cross_section_cpp(lines, np.array([10.0, 20.0]), **kernel_options()).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="sorted"):
        voigt_cross_section_cpp(lines, np.array([661.0, 660.0]), **kernel_options())
    with pytest.raises(ValueError, match="gamma_H2"):
        voigt_cross_section_cpp(lines, np.array([660.0]), **kernel_options(diluent={"H2": 1.0}))
    dtype = [(name, "<f4" if name == "gamma_air" else lines.dtype[name]) for name in lines.dtype.names]
    with pytest.raises(ValueError, match="gamma_air must be float64"):
        voigt_cross_section_cpp(lines.astype(dtype), np.array([660.0]), **kernel_options(diluent={"air": 1.0}))


def test_load_line_table_caches_and_refreshes(tmp_path):
    table_dir = tmp_path / "tab"
    write_table(table_dir, "tab", LINES_CO2[:2])
    lines = load_line_table(table_dir, "tab")
    assert lines.shape == (2,)
    np.testing.assert_allclose(lines["nu"], [660.0, 667.4])
    np.testing.assert_allclose(lines["delta_air"], [-0.002, -0.002])
    assert (table_dir / ".tab.lines.npy").exists()

    write_table(table_dir, "tab", LINES_CO2[:3])
    reloaded = load_line_table(table_dir, "tab")
    assert reloaded.shape == (3,) and list(reloaded["local_iso_id"]) == [1, 1, 2]


def test_load_line_table_falls_back_when_records_are_not_161_bytes(tmp_path):
    table_dir = tmp_path / "tab"
    write_table(table_dir, "tab", LINES_CO2[:3])
    data_path = table_dir / "tab.data"
    data_path.write_bytes(data_path.read_bytes().replace(b"\n", b"\r\n"))
    lines = load_line_table(table_dir, "tab")
    np.testing.assert_allclose(lines["nu"], [660.0, 667.4, 668.1])


def test_fast_engine_reads_the_hitemp_parent_and_matches_hapi_on_the_child(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    lines = [
        par_line(2, "1", 667.4, 1e-18, 100.0),
        par_line(2, "1", 680.0, 1e-30, 4000.0),  # strong only when hot
        par_line(2, "1", 690.0, 1e-28, 0.0),  # below the threshold at 1500 K, above it when cold
    ]
    (hitemp_dir / "02_HITEMP2024.par").write_text("".join(line + "\n" for line in lines))
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=650.0, wavenumber_max_cm1=700.0, resolution_cm1=0.1)
    common = dict(
        output_path=tmp_path / "o.nc",
        hitran_cache_dir=tmp_path / "hitran",
        species_name="CO2",
        line_source="hitemp",
        hitemp_dir=hitemp_dir,
        hitemp_temperatures_k=(1500.0,),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        hapi_config = SpectroscopyConfig(**common)
        hapi_db = download_hitran_lines(hapi_config, band)
        ref = build_line_provider(hapi_config, hapi_db).cross_section_cm2_molecule(band.grid(), 1500.0, 1.0e5)
    fast_config = SpectroscopyConfig(**common, line_engine="fast")
    fast_db = download_hitran_lines(fast_config, band)
    got = build_line_provider(fast_config, fast_db).cross_section_cm2_molecule(band.grid(), 1500.0, 1.0e5)

    assert hapi_db.table_name == "co2_lines_625_725_hitemp_1500_1500K"
    assert fast_db.table_name == "co2_lines_625_725_hitemp"
    assert (fast_db.cache_dir / ".co2_lines_625_725_hitemp.lines.npy").exists()
    assert load_line_table(fast_db.cache_dir, fast_db.table_name).shape[0] == 3
    assert json.loads((hapi_db.cache_dir / f"{hapi_db.table_name}.header").read_text())["number_of_rows"] == 2
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12 * ref.max())


def test_fast_engine_writes_no_child_table(tmp_path):
    hitemp_dir = tmp_path / "hitemp"
    hitemp_dir.mkdir()
    (hitemp_dir / "02_HITEMP2024.par").write_text(par_line(2, "1", 667.4, 1e-18, 100.0) + "\n")
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=650.0, wavenumber_max_cm1=700.0, resolution_cm1=0.1)
    config = SpectroscopyConfig(
        output_path=tmp_path / "o.nc",
        hitran_cache_dir=tmp_path / "hitran",
        species_name="CO2",
        line_source="hitemp",
        hitemp_dir=hitemp_dir,
        hitemp_temperatures_k=(800.0, 1200.0),
        line_engine="fast",
    )
    download_hitran_lines(config, band)
    assert sorted(path.name for path in (tmp_path / "hitran" / "hitemp").iterdir()) == ["co2_lines_625_725_hitemp"]


def test_load_line_table_rejects_nonstandard_layout(tmp_path):
    table_dir = tmp_path / "tab"
    write_table(table_dir, "tab", LINES_CO2[:1])
    header = json.loads((table_dir / "tab.header").read_text())
    header["extra"] = ["gamma_h2"]
    (table_dir / "tab.header").write_text(json.dumps(header))
    with pytest.raises(ValueError, match="standard 160-character"):
        load_line_table(table_dir, "tab")


def test_build_line_provider_and_line_list_follow_line_engine(tmp_path):
    table_dir = tmp_path / "co2_lines_630_700"
    write_table(table_dir, "co2_lines_630_700", LINES_CO2)
    line_db = LineDatabase(
        table_name="co2_lines_630_700",
        cache_dir=table_dir,
        wavenumber_min_cm1=630.0,
        wavenumber_max_cm1=700.0,
        available_broadener_keys=("air", "self"),
    )
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=655.0, wavenumber_max_cm1=675.0, resolution_cm1=1.0)
    fast = SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path, line_engine="fast")
    assert isinstance(build_line_provider(fast, line_db), FastLineProvider)
    line_list = load_hitran_line_list(fast, band, line_db)
    np.testing.assert_allclose(line_list.wavenumber_cm1, [660.0, 667.4, 668.1, 690.0])

    assert build_line_provider(fast, line_db).engine == "fast"
    cpp = SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path, line_engine="cpp")
    assert build_line_provider(cpp, line_db).engine == "cpp"

    hapi_config = SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        assert isinstance(build_line_provider(hapi_config, line_db), HapiLineProvider)
    with pytest.raises(ValueError, match="line_engine"):
        SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=tmp_path, line_engine="gpu")


def test_fast_engine_reuses_cached_hitran_tables_without_hapi_db_begin(tmp_path, monkeypatch):
    cache = tmp_path / "hitran"
    write_table(cache, "co2_lines_625_725", LINES_CO2)
    header_path = cache / "co2_lines_625_725.header"
    header = json.loads(header_path.read_text())
    header["pyharp_hitran_request"] = {
        "molecule_id": 2,
        "local_iso_ids": [1, 2, 3, 4, 5, 6, 7],
        "wavenumber_range_cm1": [625.0, 725.0],
    }
    header_path.write_text(json.dumps(header))
    write_table(cache, "h2o_lines_0_50", [par_line(1, "1", 10.0, 1e-20, 0.0)])  # another table HAPI would parse
    calls = []
    monkeypatch.setattr(hapi, "db_begin", lambda *args: calls.append(args))
    band = SpectralBandConfig(name="b", wavenumber_min_cm1=650.0, wavenumber_max_cm1=700.0, resolution_cm1=1.0)
    fast = SpectroscopyConfig(output_path=tmp_path / "o.nc", hitran_cache_dir=cache, species_name="CO2", line_engine="fast")
    line_db = download_hitran_lines(fast, band)
    assert calls == []
    assert line_db.table_name == "co2_lines_625_725" and line_db.available_broadener_keys == ("air", "self")

    # A cached table holding another molecule is not reused; that falls back to HAPI's path.
    write_table(cache, "co2_lines_625_725", [par_line(1, "1", 667.0, 1e-20, 0.0)])
    monkeypatch.setattr(hapi, "fetch_by_ids", lambda *args, **kwargs: calls.append("fetch"))
    download_hitran_lines(fast, band)
    assert calls and "fetch" in calls


@pytest.mark.parametrize("line_engine", ["hapi", "fast", "cpp"])
def test_hitran_cache_reuse_requires_exact_request_metadata(monkeypatch, tmp_path, line_engine):
    cache_dir = tmp_path / line_engine
    fetches = []

    def fetch_to_real_cache(table_name, global_iso_ids, lower, upper):
        fetches.append((tuple(global_iso_ids), lower, upper))
        write_table(cache_dir, table_name, [par_line(2, "1", 667.0, 1.0e-18, 0.0)])

    monkeypatch.setattr(hapi, "fetch_by_ids", fetch_to_real_cache)
    band = SpectralBandConfig("band", 650.1, 700.1, 0.1)
    common = dict(
        output_path=tmp_path / "unused.nc",
        hitran_cache_dir=cache_dir,
        species_name="CO2",
        line_engine=line_engine,
        broadening_composition={"air": 1.0},
    )
    config = SpectroscopyConfig(**common, isotopologue_ids=(2, 1))
    table_name = config.resolved_line_table_name(_line_source_band(band))
    write_table(cache_dir, table_name, [par_line(2, "1", 667.0, 1.0e-18, 0.0)])

    database = download_hitran_lines(config, band)

    metadata = json.loads((cache_dir / f"{table_name}.header").read_text())["pyharp_hitran_request"]
    assert metadata == {
        "molecule_id": 2,
        "local_iso_ids": [1, 2],
        "wavenumber_range_cm1": [625.1, 725.1],
    }
    assert fetches == [((8, 7), 625.1, 725.1)]
    assert load_line_table(cache_dir, table_name)["local_iso_id"].tolist() == [1]
    provider = build_line_provider(config, database)
    assert provider.cross_section_cm2_molecule(np.array([667.0]), 296.0, 101325.0)[0] > 0.0

    download_hitran_lines(config, band)
    assert len(fetches) == 1

    config = SpectroscopyConfig(**common, isotopologue_ids=(1,))
    download_hitran_lines(config, band)
    assert len(fetches) == 2

    changed_bounds = SpectralBandConfig("band", 650.2, 700.2, 0.1)
    assert config.resolved_line_table_name(_line_source_band(changed_bounds)) == table_name
    download_hitran_lines(config, changed_bounds)
    assert len(fetches) == 3
