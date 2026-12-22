"""HITRAN CIA files whose chemical symbol spans several tokens (issue #161)."""

from pathlib import Path

import numpy as np
import pytest

from pyharp.spectra.config import resolve_hitran_cia_filename, resolve_hitran_cia_pair
from pyharp.spectra.hitran_cia_plot import _load_dataset, build_binary_parser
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


def test_short_comment_header_of_the_wanted_pair_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.cia"
    block = "# H2-H2 0.25 2400.0 1 50.0 1e-44\n 0.25 2.0e-48\n"
    path.write_text("# H2-H2 0.25 2400.0\n 0.25 1.0e-48\n" + block, encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed CIA header"):
        parse_cia_file(path, "H2-H2")


def test_comments_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "comments.cia"
    comments = "# H2-H2 collision data\n# made in 2018\n# H2-He 0.25 2400.0\n"
    path.write_text(comments + "# H2-H2 0.25 2400.0 1 50.0 1e-44\n 0.25 2.0e-48\n", encoding="utf-8")
    assert parse_cia_file(path, "H2-H2").temperatures_k.tolist() == [50.0]


@pytest.mark.parametrize("pair", ["H2-CH4", "CH4-H2"])
def test_plot_reads_a_pair_in_either_order(tmp_path: Path, pair: str) -> None:
    text = " H2-CH4 0.25 2400.0 1 50.0 1e-44\n 0.25 2.0e-48\n"
    (tmp_path / "H2-CH4_eq_2011.cia").write_text(text, encoding="utf-8")
    args = build_binary_parser().parse_args(["--hitran-dir", str(tmp_path), "--pair", pair])
    dataset = _load_dataset(args)
    assert dataset.pair == "H2-CH4"
    assert dataset.temperatures_k.tolist() == [50.0]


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


def test_find_cia_download_url_matches_the_whole_name(monkeypatch) -> None:
    # "O2-CO2_2024.cia" is part of "CO2-CO2_2024.cia", which HITRAN lists first.
    html = (
        '<a href="/data/CIA/main/CO2-CO2_2024.cia">CO2-CO2</a>'
        '<a href="/data/CIA/main/O2-CO2_2024.cia">O2-CO2</a>'
    )
    monkeypatch.setattr("pyharp.spectra.hitran_cia_utils._download_text", lambda _: html)
    assert find_cia_download_url("O2-CO2_2024.cia") == "https://hitran.org/data/CIA/main/O2-CO2_2024.cia"


def test_find_cia_download_url_reports_an_unknown_file(monkeypatch) -> None:
    monkeypatch.setattr("pyharp.spectra.hitran_cia_utils._download_text", lambda _: "")
    with pytest.raises(FileNotFoundError, match="does not list H2-Xe_2011.cia"):
        find_cia_download_url("H2-Xe_2011.cia")


def test_interpolation_outside_the_file_temperatures_warns(tmp_path: Path) -> None:
    path = tmp_path / "CO2-He_2018.cia"
    path.write_text(" CO2-He 1.0 2.0 2 300.0 1e-44\n 1.0 2.0e-48\n 2.0 2.0e-48\n", encoding="utf-8")
    dataset = parse_cia_file(path, "CO2-He")
    with pytest.warns(UserWarning, match="using its 300 K data at 1000 K"):
        assert dataset.interpolate_to_grid(1000.0, np.array([1.5])).tolist() == [2.0e-48]
