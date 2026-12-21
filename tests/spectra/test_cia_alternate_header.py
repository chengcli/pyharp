"""HITRAN CIA files whose chemical symbol spans several tokens (issue #161)."""

from pathlib import Path

import numpy as np
import pytest

from pyharp.spectra.config import resolve_hitran_cia_filename, resolve_hitran_cia_pair
from pyharp.spectra.hitran_cia_utils import find_cia_download_url, normalize_cia_symbol, parse_cia_file

# Header lines verbatim from the HITRAN 2018 alternate H2-H2 files; rows abridged.
_HEADERS = {
    "eq": (
        "      eq-H2 -- eq-H2  0.250000 2400.0000   9600 40.000 3.683e-44 -.999                            34",
        "      eq-H2 -- eq-H2  0.250000 2400.0000   9600 51.662 3.683e-44 -.999                            34",
    ),
    "norm": (
        "        n-H2 -- n-H2  0.250000 2400.0000   9600 40.000 2.606e-44 -.999         Para frac, fp=0.25 34",
        "        n-H2 -- n-H2  0.250000 2400.0000   9600 51.662 2.606e-44 -.999         Para frac, fp=0.25 34",
    ),
    "fp0.7": (
        "            H2 -- H2  0.250000 2400.0000   9600 40.000 2.756e-44 -.999          Para frac, fp=0.7 34",
        "            H2 -- H2  0.250000 2400.0000   9600 51.662 2.756e-44 -.999          Para frac, fp=0.7 34",
    ),
}


def _write_file(path: Path, headers: tuple[str, str]) -> Path:
    lines = [
        headers[0],
        "    0.2500  1.000E-48",
        "    0.5000  2.000E-48",
        "    0.7500  3.000E-48",
        headers[1],
        "    0.2500  4.000E-48",
        "    0.5000  5.000E-48",
        "    0.7500  6.000E-48",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("state", sorted(_HEADERS))
@pytest.mark.parametrize("pair", ["H2-H2", "h2-h2", "n-H2 -- n-H2", "eq-H2 -- eq-H2"])
def test_parse_hitran_2018_alternate_h2h2_header(tmp_path: Path, state: str, pair: str) -> None:
    path = _write_file(tmp_path / f"H2-H2_{state}_2018.cia", _HEADERS[state])
    dataset = parse_cia_file(path, pair)
    assert dataset.temperatures_k.tolist() == [40.0, 51.662]
    assert np.allclose(dataset.blocks[0].wavenumber_cm1, [0.25, 0.5, 0.75])
    assert np.allclose(dataset.blocks[0].binary_cross_section_cm5_molecule2, [1.0e-48, 2.0e-48, 3.0e-48])
    assert np.allclose(dataset.blocks[1].binary_cross_section_cm5_molecule2, [4.0e-48, 5.0e-48, 6.0e-48])


def test_alternate_header_does_not_match_other_pairs(tmp_path: Path) -> None:
    path = _write_file(tmp_path / "H2-H2_eq_2018.cia", _HEADERS["eq"])
    with pytest.raises(ValueError, match="No CIA data found"):
        parse_cia_file(path, "H2-He")


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("eq-H2 -- eq-H2", "H2-H2"),
        ("n-H2 -- n-H2", "H2-H2"),
        ("H2 -- H2", "H2-H2"),
        ("H2-He", "H2-He"),
        ("N2-Air", "N2-Air"),
    ],
)
def test_normalize_cia_symbol(symbol: str, expected: str) -> None:
    assert normalize_cia_symbol(symbol) == expected


def test_malformed_header_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.cia"
    path.write_text("   H2-H2 0.25 2400.0\n    0.25 1.0e-48\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed CIA header"):
        parse_cia_file(path, "H2-H2")


def test_resolve_hitran_2018_normal_h2_filename() -> None:
    assert resolve_hitran_cia_filename(pair="H2-H2", model="2018", state="nm").filename == "H2-H2_norm_2018.cia"
    assert resolve_hitran_cia_filename(pair="H2-H2", model="2018", state="eq").filename == "H2-H2_eq_2018.cia"


def test_resolve_hitran_2011_h2_ch4_states() -> None:
    assert resolve_hitran_cia_filename(pair="CH4-H2", model="2011", state="eq").filename == "H2-CH4_eq_2011.cia"
    assert resolve_hitran_cia_filename(pair="H2-CH4", model="2011", state="nm").filename == "H2-CH4_norm_2011.cia"


@pytest.mark.parametrize(
    ("pair", "filename"),
    [
        ("CH4-He", "CH4-He_2018.cia"),
        ("Ar-CO2", "CO2-Ar_2021.cia"),
        ("CO2-H2O", "CO2-H2O_2024.cia"),
        ("CO2-He", "CO2-He_2018.cia"),
        ("H2-CH4", "H2-CH4_eq_2011.cia"),
        ("H2-H", "H2-H_2011.cia"),
        ("He-H", "He-H_2011.cia"),
        ("N2-air", "N2-air_2018.cia"),
        ("N2-Ar", "N2-Ar_2024.cia"),
        ("N2-H2", "N2-H2_2024.cia"),
        ("H2O-N2", "N2-H2O_2018.cia"),
        ("N2-He", "N2-He_2018.cia"),
        ("O2-Air", "O2-air_2024.cia"),
        ("O2-CO2", "O2-CO2_2024.cia"),
        ("O2-N2", "O2-N2_2024.cia"),
    ],
)
def test_resolve_hitran_main_set_pairs(pair: str, filename: str) -> None:
    assert resolve_hitran_cia_pair(pair).filename == filename


def test_find_cia_download_url_prefers_main_set(monkeypatch) -> None:
    html = (
        '<a href="/data/CIA/alternate/CO2-CH4_2024.cia">alt</a>'
        '<a href="/data/CIA/main/CO2-CH4_2024.cia">main</a>'
        '<a href="/data/CIA/alternate/H2-H2_eq_2018.cia">eq</a>'
    )
    monkeypatch.setattr("pyharp.spectra.hitran_cia_utils._download_text", lambda _: html)
    assert find_cia_download_url("CO2-CH4_2024.cia") == "https://hitran.org/data/CIA/main/CO2-CH4_2024.cia"
    assert find_cia_download_url("H2-H2_eq_2018.cia") == "https://hitran.org/data/CIA/alternate/H2-H2_eq_2018.cia"
