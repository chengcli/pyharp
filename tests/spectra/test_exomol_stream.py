import bz2

import numpy as np
import pytest

from pyharp.spectra import exomol_stream
from pyharp.spectra.exomol_lines import (
    find_exomol_line_lists,
    load_exomol_partition_sum,
    load_exomol_table,
    prepare_exomol_table,
)
from pyharp.spectra.exomol_stream import iter_text_blocks, stream_cross_sections
from pyharp.spectra.line_kernel import voigt_cross_section

hapi = pytest.importorskip("hapi")

STATES = [(300.0, 0.01), (1500.0, 1.0), (300.0, 50.0), (700.0, 1.0)]
CONSTANTS = dict(molecular_mass=hapi.molecularMass, boltzmann_cgs=hapi.cBolts, speed_of_light_cgs=hapi.cc)


def write_line_list(directory, isotopologue="12C-16O", seed=0):
    """Write a made-up line list split into two transition chunks."""
    rng = np.random.default_rng(seed)
    j = np.arange(60) % 30
    energy = np.where(np.arange(60) < 30, 0.0, 150.0) + 1.9 * j * (j + 1)
    stem = f"{isotopologue}__Test"
    states = "".join(f"{i + 1:12d} {energy[i]:12.6f} {2 * j[i] + 1:6d} {j[i]:7d}\n" for i in range(60))
    (directory / f"{stem}.states.bz2").write_bytes(bz2.compress(states.encode()))
    temperatures = np.arange(100.0, 3001.0, 100.0)
    (directory / f"{stem}.pf").write_text("".join(f"{t:8.1f} {t / 2.7:15.4f}\n" for t in temperatures))
    (directory / f"{stem}.def").write_text(
        "400.0 # Maximum wavenumber (in cm-1)\n"
        "0.0700 # Default value of Lorentzian half-width for all lines (in cm-1/bar)\n"
        "0.500 # Default value of temperature exponent for all lines\n"
    )
    (directory / f"{isotopologue}__H2.broad").write_text(
        "".join(f"a0 {0.08 - 0.001 * k:.4f} {0.6 - 0.01 * k:.3f} {k}\n" for k in range(20)) + "a1 0.0900 0.700 3 4\na1 0.0950 0.800 5 7\n"
    )
    (directory / f"{isotopologue}__He.broad").write_text("".join(f"m0 0.0{40 + k} 0.5 {k}\n" for k in range(-9, 10)))
    chunks = {(0, 200): [], (200, 400): []}
    for up in range(60):
        for low in range(60):
            nu = energy[up] - energy[low]
            if abs(j[up] - j[low]) <= 2 and 0.0 < nu < 400.0:
                chunks[(0, 200) if nu < 200.0 else (200, 400)].append(f"{up + 1:12d} {low + 1:12d} {10 ** rng.uniform(-5, 1):10.4E}\n")
    for (lo, hi), lines in chunks.items():
        assert lines
        text = "".join(lines).encode()
        # two bz2 streams, as parallel compressors write them
        cut = len(text) // 2 + 5
        (directory / f"{stem}__{lo:05d}-{hi:05d}.trans.bz2").write_bytes(bz2.compress(text[:cut]) + bz2.compress(text[cut:]))


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("subtract_wing_pedestal", [False, True])
@pytest.mark.parametrize("grid", [np.arange(100.0, 260.0, 0.05), np.arange(5.0, 400.0, 45.0)], ids=["fine", "sparse"])
def test_stream_matches_the_table_and_fast_engine(tmp_path, monkeypatch, grid, subtract_wing_pedestal, workers):
    monkeypatch.setattr(exomol_stream, "_READ_BYTES", 97)
    write_line_list(tmp_path)
    write_line_list(tmp_path, "13C-16O", seed=1)
    line_lists = find_exomol_line_lists(tmp_path, "CO")
    prepare_exomol_table(
        line_lists=line_lists, table_dir=tmp_path / "t", table_name="co", molecule_id=5,
        wavenumber_min_cm1=0.0, wavenumber_max_cm1=400.0, abundance=hapi.abundance,
    )
    lines, _ = load_exomol_table(tmp_path / "t", "co")
    diluent = {"h2": 0.7, "he": 0.2, "self": 0.1}
    result = stream_cross_sections(
        line_lists, grid, STATES, molecule_id=5, diluent=diluent, abundance=hapi.abundance,
        subtract_wing_pedestal=subtract_wing_pedestal, workers=workers, **CONSTANTS,
    )
    assert result.transitions_read == lines.shape[0]
    assert 0 < result.transitions_used <= result.transitions_read
    for row, (temperature, pressure) in zip(result.cross_section, STATES):
        expected = voigt_cross_section(
            np.asarray(lines), grid, temperature_k=temperature, pressure_atm=pressure, diluent=diluent,
            intensity_threshold=0.0, wing_cm1=25.0, partition_sum=load_exomol_partition_sum(tmp_path / "t", "co"),
            faddeeva=hapi.hum1_wei, subtract_wing_pedestal=subtract_wing_pedestal, **CONSTANTS,
        )
        assert expected.max() > 0.0
        np.testing.assert_allclose(row, expected, rtol=1e-9, atol=1e-13 * expected.max())


def test_stream_applies_the_intensity_threshold(tmp_path):
    write_line_list(tmp_path)
    line_lists = find_exomol_line_lists(tmp_path, "CO")

    def compute(threshold):
        return stream_cross_sections(
            line_lists, np.arange(100.0, 200.0, 0.5), [(500.0, 1.0)], molecule_id=5, diluent={"self": 1.0},
            abundance=hapi.abundance, intensity_threshold=threshold, **CONSTANTS,
        ).cross_section.sum()

    assert compute(1.0) == 0.0
    assert 0.0 < compute(1e-20) < compute(0.0)


def test_stream_skips_files_out_of_reach_and_checks_input(tmp_path):
    write_line_list(tmp_path)
    line_lists = find_exomol_line_lists(tmp_path, "CO")
    options = dict(molecule_id=5, abundance=hapi.abundance, **CONSTANTS)
    chunk = next(tmp_path.glob("*00200-00400.trans.bz2"))
    whole = chunk.read_bytes()
    chunk.write_bytes(whole[:-20])
    # The damaged chunk is not needed below 170 cm^-1.
    stream_cross_sections(line_lists, np.array([100.0, 170.0]), [(300.0, 1.0)], diluent={"self": 1.0}, **options)
    with pytest.raises(RuntimeError, match="00200-00400.*ended early"):
        stream_cross_sections(line_lists, np.array([300.0]), [(300.0, 1.0)], diluent={"self": 1.0}, workers=2, **options)
    for bad in (b"18446744073709551615 1 1e-3\n", b"1 2\n", b"1 x 1e-3\n", b"1 999 1e-3\n", b"1 2 1e-\n"):
        chunk.write_bytes(bz2.compress(bad))
        with pytest.raises(RuntimeError, match="malformed|missing"):
            stream_cross_sections(line_lists, np.array([300.0]), [(300.0, 1.0)], diluent={"self": 1.0}, **options)
    with pytest.raises(ValueError, match="No ExoMol broadening for n2"):
        stream_cross_sections(line_lists, np.array([100.0]), [(300.0, 1.0)], diluent={"n2": 1.0}, **options)
    with pytest.raises(ValueError, match="outside the ExoMol partition function"):
        stream_cross_sections(line_lists, np.array([100.0]), [(50.0, 1.0)], diluent={"self": 1.0}, **options)
    with pytest.raises(ValueError, match="sorted"):
        stream_cross_sections(line_lists, np.array([2.0, 1.0]), [(300.0, 1.0)], diluent={"self": 1.0}, **options)


def test_a_large_change_of_j_only_affects_the_width(tmp_path):
    write_line_list(tmp_path)
    line_lists = find_exomol_line_lists(tmp_path, "CO")
    for chunk in tmp_path.glob("*.trans.bz2"):
        chunk.write_bytes(bz2.compress(b"           8            1 1.0E+00\n"))  # J = 0 to 7 at 106.4 cm^-1
    grid = np.arange(90.0, 125.0, 0.01)
    result = stream_cross_sections(
        line_lists, grid, [(300.0, 1.0)], molecule_id=5, diluent={"h2": 1.0}, abundance=hapi.abundance, **CONSTANTS
    )
    assert result.transitions_used == 1
    assert any("1 of 1 transitions change J by more than 2" in warning for warning in result.warnings)
    half = grid[result.cross_section[0] > 0.5 * result.cross_section[0].max()]
    assert (half[-1] - half[0]) / 2.0 == pytest.approx(0.08 * 1.01325 * (296.0 / 300.0) ** 0.6, rel=0.1)


@pytest.mark.parametrize("name", ["a.trans", "a.trans.bz2"])
@pytest.mark.parametrize("last", ["", "\n"])
def test_text_blocks_keep_records_whole(tmp_path, name, last):
    text = ("\n".join(f"{i} {i * 7} 1.5E-3" for i in range(500)) + last).encode()
    path = tmp_path / name
    path.write_bytes(bz2.compress(text) if name.endswith("bz2") else text)
    blocks = list(iter_text_blocks(path, 50))
    assert b"".join(blocks) == text
    assert len(blocks) > 1 or name.endswith("bz2")
    assert all(block.endswith(b"\n") for block in blocks[:-1])
