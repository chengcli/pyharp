import argparse
import io
import json
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.parse import unquote

import numpy as np
import pytest
import xarray as xr

from pyharp.spectra import exomol_download
from pyharp.spectra.atm_overview import validate_line_sources
from pyharp.spectra.dump_cli import main
from pyharp.spectra.exomol_download import download_missing_exomol_files
from pyharp.spectra.exomol_lines import find_exomol_line_lists

BROAD = b"a0 0.0800 0.600 0\n"


class Response(io.BytesIO):
    def __init__(self, data, status, size, etag=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(size), **({"ETag": etag} if etag else {})}


class Server:
    """Serves ``files`` (path below /db) and the API listing in place of ExoMol."""

    def __init__(self):
        self.files, self.listing, self.log, self.cut, self.etags = {}, {}, [], {}, {}

    def add(self, molecule, iso, dataset, transitions, *, listed=None, recommended=True, top=3000.0, count=None):
        folder, stem = f"{molecule}/{iso}/{dataset}", f"{iso}__{dataset}"
        states = "".join(f"{i:12d} {e:12.6f} {g:6d} {j:7d}\n" for i, e, g, j in [(1, 0.0, 1, 0), (2, 1000.0, 3, 1), (3, 2150.0, 3, 1)])
        definition = "0.0700 # Default value of Lorentzian half-width\n0.500 # Default value of temperature exponent\n"
        counts = {"max_wavenumber": top, "number_of_transition_files": count or len(transitions)}
        self.files |= {
            f"{folder}/{stem}.states.bz2": exomol_bz2(states),
            f"{folder}/{stem}.pf": "".join(f"{t:8.1f} {0.36 * t:15.4f}\n" for t in range(1, 3001)).encode(),
            f"{folder}/{stem}.def": f"{definition}{top} # Maximum wavenumber\n".encode(),
            f"{folder}/{stem}.def.json": json.dumps({"dataset": {"transitions": counts}}).encode(),
            f"{molecule}/{iso}/{iso}__H2.broad": BROAD,
            **{f"{folder}/{stem}{part}.trans.bz2": exomol_bz2(text) for part, text in transitions.items()},
        }
        names = [f"{stem}{part}.trans.bz2" for part in (transitions if listed is None else listed)]
        urls = [{"url": f"exomol.com/db/{folder}/{name}"} for name in [f"{stem}.pf", *names]]
        self.listing.setdefault(iso, {"linelist": {"data type": "line list"}})["linelist"][dataset] = {
            "recommended": recommended, "files": urls,
        }

    def open(self, request, timeout=None):
        url = unquote(request.full_url)
        if "/api/" in url:
            return Response(json.dumps(self.listing).encode(), 200, 0)
        path = url.partition("/db/")[2]
        self.log.append((request.get_method(), path, request.get_header("Range")))
        if path not in self.files:
            raise HTTPError(url, 404, "Not Found", {}, None)
        data = self.files[path]
        if request.get_method() == "HEAD":
            return Response(b"", 200, len(data), self.etags.get(path))
        start = int((request.get_header("Range") or "bytes=0-")[6:-1])
        body = data[start:]
        if self.cut.pop(path, False):
            body = body[: len(body) // 2]
        return Response(body, 206 if start else 200, len(data))

    def fetched(self):
        return {path.rpartition("/")[2] for method, path, _ in self.log if method == "GET" and not path.endswith(".json")}


def exomol_bz2(text):
    import bz2

    return bz2.compress(text.encode())


@pytest.fixture
def server(monkeypatch):
    result = Server()
    monkeypatch.setattr(exomol_download, "urlopen", result.open)
    monkeypatch.setattr(exomol_download, "_RETRY_SECONDS", 0.0)
    return result


LINE = "           3            1 1.0E+01\n"
CHUNKS = {"__00000-01000": "", "__01000-02000": "           2            1 1.0E+01\n", "__02000-03000": LINE}


def run_dump(monkeypatch, tmp_path, *extra):
    argv = ["pyharp-dump", "xsection", "--wn-range=2100,2200", "--resolution", "0.1", "--exomol-engine", "cpp", "--hitran-dir", str(tmp_path / "h")]
    monkeypatch.setattr("sys.argv", [*argv, "--output", str(tmp_path / "o.nc"), *extra])
    main()
    return xr.load_dataset(tmp_path / "o.nc")


def test_dump_downloads_only_what_it_needs_then_works_offline(tmp_path, monkeypatch, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    server.add("TiO", "48Ti-16O", "Old", {"": LINE}, recommended=False)
    first = run_dump(monkeypatch, tmp_path, "--species", "TiO")
    assert first.sigma_line_tio.max() > 0.0
    stem = "48Ti-16O__Toto"
    assert server.fetched() == {
        "48Ti-16O__H2.broad", f"{stem}.def", f"{stem}.pf", f"{stem}.states.bz2", f"{stem}__02000-03000.trans.bz2",
    }
    assert {path.parent for path in tmp_path.rglob("*.trans.bz2")} == {tmp_path / "h" / "exomol_lists" / "TiO"}
    server.log.clear()
    np.testing.assert_array_equal(run_dump(monkeypatch, tmp_path, "--species", "TiO").sigma_line_tio, first.sigma_line_tio)
    assert server.log == []
    # another range adds its chunk, wings included, to the same line list
    download_missing_exomol_files(tmp_path / "h" / "exomol_lists", ["TiO"], [(1100.0, 1980.0)])
    assert server.fetched() == {f"{stem}__01000-02000.trans.bz2"}


def test_a_missing_definition_is_fetched_for_pyexocross_only(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    path = tmp_path / "TiO" / "48Ti-16O__Toto.def.json"
    content = path.read_bytes()
    path.unlink()
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert server.log == [] and not path.exists()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)], definitions=True)
    assert path.read_bytes() == content and server.fetched() == set()
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)], definitions=True)
    assert server.log == []


def test_missing_pyexocross_stops_before_the_download(tmp_path, monkeypatch, server, capsys):
    monkeypatch.setitem(sys.modules, "pyexocross", None)
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    with pytest.raises(SystemExit):
        run_dump(monkeypatch, tmp_path, "--species", "TiO", "--exomol-engine", "pyexocross")
    assert "pip install pyexocross" in capsys.readouterr().err
    assert server.log == []


def test_the_output_names_the_engine_and_a_missing_continuum(tmp_path, monkeypatch, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    server.add("H2O", "1H2-16O", "POKAZATEL", CHUNKS)
    attrs = run_dump(monkeypatch, tmp_path, "--species", "TiO").attrs
    assert (attrs["exomol_line_species"], attrs["exomol_line_engine"]) == ("TiO", "cpp") and "h2o_continuum" not in attrs
    monkeypatch.setattr("pyharp.spectra.atm_overview.import_pyexocross", lambda: None)
    monkeypatch.setattr(
        "pyharp.spectra.hitran_molecule_utils.pyexocross_cross_sections",
        lambda line_lists, grid, states, **options: np.ones((len(states), grid.size)),
    )
    options = ("--exomol-engine", "pyexocross", "--exomol-dir", str(tmp_path / "db"), "--line-source", "H2O:exomol")
    attrs = run_dump(monkeypatch, tmp_path, "--species", "H2O", *options).attrs
    assert attrs["exomol_line_engine"].startswith("pyexocross") and attrs["h2o_continuum"].startswith("none")


def test_chunks_missing_from_the_listing_are_found(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS, listed=["__00000-01000", "__02000-03000"])
    server.add("TiO", "46Ti-16O", "Toto", CHUNKS, listed=[])
    download_missing_exomol_files(tmp_path, ["TiO"], [(0.0, 9000.0)])
    items = find_exomol_line_lists(tmp_path, "TiO")
    assert [item.isotopologue for item in items] == ["46Ti-16O", "48Ti-16O"]
    assert [[entry[1:] for entry in item.transitions] for item in items] == [[(0.0, 1000.0), (1000.0, 2000.0), (2000.0, 3000.0)]] * 2


def test_a_chunk_exomol_lacks_is_an_error_before_downloading(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS, top=5000.0)
    with pytest.raises(RuntimeError, match="does not have 48Ti-16O__Toto__03000-04000"):
        download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 3500.0)])
    assert server.fetched() == set() and list(tmp_path.iterdir()) == []


def test_lists_split_by_transition_type_are_read_whole(tmp_path, server):
    server.add("O2", "16O2", "SWYT", {"__M1": LINE, "__E2": LINE})
    download_missing_exomol_files(tmp_path, ["O2"], [(2100.0, 2200.0)])
    (item,) = find_exomol_line_lists(tmp_path, "O2")
    assert [(path.name, *limits) for path, *limits in item.transitions] == [
        (f"16O2__SWYT__{part}.trans.bz2", 0.0, float("inf")) for part in ("E2", "M1")
    ]


def test_interrupted_download_resumes(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE * 50})
    path = "TiO/48Ti-16O/Toto/48Ti-16O__Toto.pf"
    server.cut[path] = True
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert (tmp_path / "TiO" / "48Ti-16O__Toto.pf").read_bytes() == server.files[path]
    assert [log[2] for log in server.log if log[:2] == ("GET", path)] == [None, f"bytes={len(server.files[path]) // 2}-"]
    assert not list(tmp_path.rglob("*.part"))


def test_fetch_removes_only_old_versions_of_the_same_file(tmp_path, server):
    server.files["a.def"] = b"text"
    file = exomol_download.RemoteFile("https://exomol.com/db/a.def", tmp_path / "a.def", 4)
    other = tmp_path / "a.def.json.0123abcd.part"
    old = tmp_path / "a.def.0123abcd.part"
    for path in (other, old):
        path.write_text("x")
    exomol_download._fetch(file, exomol_download._Progress(4), exomol_download.threading.Event())
    assert other.exists() and not old.exists() and file.path.read_bytes() == b"text"


def test_failed_download_does_not_look_complete(tmp_path, server, monkeypatch):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE})
    fetch = exomol_download._fetch
    monkeypatch.setattr(exomol_download, "_fetch", lambda file, *rest: (_ for _ in ()).throw(RuntimeError("cut")) if ".trans" in file.path.name else fetch(file, *rest))
    with pytest.raises(RuntimeError, match="cut"):
        download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    with pytest.raises(FileNotFoundError):
        find_exomol_line_lists(tmp_path, "TiO")
    monkeypatch.setattr(exomol_download, "_fetch", fetch)
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert server.fetched() == {"48Ti-16O__Toto.trans.bz2", "48Ti-16O__Toto.states.bz2"}


def states_names(folder):
    return [item.isotopologue for item in find_exomol_line_lists(folder, "TiO")]


def test_an_interruption_between_isotopologues_is_completed(tmp_path, server, monkeypatch):
    for iso in ("48Ti-16O", "46Ti-16O"):
        server.add("TiO", iso, "Toto", {"": LINE})
    fetch = exomol_download._fetch

    def fail(file, *rest):
        if file.path.name == "46Ti-16O__Toto.states.bz2":
            raise RuntimeError("cut")
        fetch(file, *rest)

    monkeypatch.setattr(exomol_download, "_fetch", fail)
    monkeypatch.setattr(exomol_download, "_WORKERS", 1)
    with pytest.raises(RuntimeError, match="cut"):
        download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert states_names(tmp_path) == ["48Ti-16O"]
    monkeypatch.setattr(exomol_download, "_fetch", fetch)
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert server.fetched() == {"46Ti-16O__Toto.states.bz2"}
    assert states_names(tmp_path) == ["46Ti-16O", "48Ti-16O"]
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert server.log == []


def test_an_absent_isotopologue_is_reported(tmp_path, server, capsys):
    for iso in ("48Ti-16O", "46Ti-16O"):
        server.add("TiO", iso, "Toto", {"": LINE})
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    (tmp_path / "TiO" / "46Ti-16O__Toto.states.bz2").unlink()
    capsys.readouterr()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert "46Ti-16O (8.2%)" in capsys.readouterr().out


def test_a_range_above_the_line_list_downloads_nothing(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    with pytest.raises(RuntimeError, match="48Ti-16O__Toto ends at 3000 cm"):
        download_missing_exomol_files(tmp_path, ["TiO"], [(5000.0, 5100.0)])
    assert server.fetched() == set() and list(tmp_path.iterdir()) == []
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert states_names(tmp_path) == ["48Ti-16O"]


def test_an_isotopologue_that_ends_below_the_range_is_fetched_later(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", CHUNKS)
    server.add("TiO", "46Ti-16O", "Toto", {"__00000-01000": "", "__01000-02000": LINE}, top=2000.0)
    download_missing_exomol_files(tmp_path, ["TiO"], [(2500.0, 2600.0)])
    assert states_names(tmp_path) == ["48Ti-16O"]
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(2500.0, 2600.0)])
    assert server.log == []
    download_missing_exomol_files(tmp_path, ["TiO"], [(1500.0, 1600.0)])
    assert states_names(tmp_path) == ["46Ti-16O", "48Ti-16O"]
    server.log.clear()
    download_missing_exomol_files(tmp_path, ["TiO"], [(1500.0, 1600.0)])
    assert server.log == []


def test_a_partial_file_of_a_replaced_version_is_not_used(tmp_path, server):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE * 50})
    path = "TiO/48Ti-16O/Toto/48Ti-16O__Toto.pf"
    folder = tmp_path / "TiO"
    folder.mkdir()
    size = len(server.files[path])
    old = exomol_download.RemoteFile("", folder / "48Ti-16O__Toto.pf", size, '"old"').part
    new = exomol_download.RemoteFile("", folder / "48Ti-16O__Toto.pf", size, '"new"').part
    server.etags[path] = '"new"'
    old.write_bytes(b"x" * 100)
    new.write_bytes(server.files[path][:100])
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert (folder / "48Ti-16O__Toto.pf").read_bytes() == server.files[path]
    assert ("GET", path, "bytes=100-") in server.log
    assert not list(tmp_path.rglob("*.part"))


def test_only_the_remaining_bytes_need_confirmation(tmp_path, server, monkeypatch, capsys):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE})
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    pf = tmp_path / "TiO" / "48Ti-16O__Toto.pf"
    data = pf.read_bytes()
    pf.unlink()
    exomol_download.RemoteFile("", pf, len(data)).part.write_bytes(data[:-5])
    (tmp_path / "TiO" / "download_incomplete").touch()
    monkeypatch.setattr(exomol_download, "CONFIRM_BYTES", 10.0)
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert pf.read_bytes() == data


def test_ctrl_c_stops_the_files_in_flight(tmp_path, server, monkeypatch):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE})
    started, stopped = threading.Event(), []

    class Endless(Response):
        def read1(self, size=-1):
            started.set()
            time.sleep(0.01)
            return b"x"

    def slow(request, timeout=None):
        response = server.open(request, timeout)
        if request.get_method() == "GET" and request.full_url.endswith(".pf"):
            return Endless(b"", 200, 10**9)
        return response

    monkeypatch.setattr(exomol_download, "urlopen", slow)
    fetch = exomol_download._fetch

    def interrupting(file, *rest):
        if file.path.name.endswith(".pf"):
            try:
                fetch(file, *rest)
            except RuntimeError as exc:
                stopped.append(str(exc))
            return
        assert started.wait(10.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(exomol_download, "_fetch", interrupting)
    with pytest.raises(KeyboardInterrupt):
        download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert stopped == ["The ExoMol download was stopped."]


@pytest.mark.parametrize("answer", ["n", "", None])
def test_large_download_needs_a_yes(tmp_path, server, monkeypatch, answer):
    server.add("TiO", "48Ti-16O", "Toto", {"": LINE})
    monkeypatch.setattr(exomol_download, "CONFIRM_BYTES", 10.0)

    def reply(question):
        assert "GB" in question
        if answer is None:
            raise EOFError
        return answer

    monkeypatch.setattr("builtins.input", reply)
    with pytest.raises(RuntimeError, match="not confirmed"):
        download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert server.fetched() == set() and list(tmp_path.iterdir()) == []
    monkeypatch.setattr("builtins.input", lambda question: "y")
    download_missing_exomol_files(tmp_path, ["TiO"], [(2100.0, 2200.0)])
    assert find_exomol_line_lists(tmp_path, "TiO")


@pytest.mark.parametrize(
    ("species", "options", "expected"),
    [
        (["CO"], {"exomol_dir": "db"}, {"CO": "exomol"}),
        (["CO"], {}, {"CO": "hitran"}),
        (["TiO"], {}, {"TiO": "exomol"}),
        (["H2O", "TiO"], {}, {"H2O": "hitran", "TiO": "exomol"}),
        (["H2O", "CO"], {"exomol_dir": "db", "line_sources": {"CO": "exomol"}}, {"H2O": "hitran", "CO": "exomol"}),
        (["CO"], {"line_sources": {"CO": "exomol"}}, {"CO": "exomol"}),
        (["H2O", "CO"], {"exomol_dir": "db"}, "contains no ExoMol line list"),
        (["TiO"], {"line_sources": {"TiO": "hitran"}}, "HITRAN has no TiO lines"),
        (["COF2"], {"line_sources": {"COF2": "exomol"}}, "ExoMol has no COF2 lines"),
    ],
)
def test_species_that_use_exomol(tmp_path, capsys, species, options, expected):
    options = dict(options)
    if "exomol_dir" in options:
        options["exomol_dir"] = tmp_path / options["exomol_dir"]
    args = argparse.Namespace(**{"exomol_dir": None, "line_sources": None, "hitran_dir": tmp_path / "h", **options})
    if isinstance(expected, str):
        with pytest.raises(SystemExit):
            validate_line_sources(args, argparse.ArgumentParser(), species)
        assert expected in capsys.readouterr().err
        return
    validate_line_sources(args, argparse.ArgumentParser(), species)
    assert args.line_sources == expected
    default = tmp_path / "h" / "exomol_lists" if "exomol" in expected.values() else None
    assert args.exomol_dir == options.get("exomol_dir", default)
