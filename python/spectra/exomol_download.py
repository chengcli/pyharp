"""Download the ExoMol files a calculation needs and does not have yet.

The ExoMol API names the recommended line list of each isotopologue. Its file lists have
gaps, so missing wavenumber chunks are named from the ``.def.json`` file and every file is
checked on the server, which also gives the size of the download before it starts.
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .exomol_lines import ExomolLineList, _select_transitions, _strip_bz2, find_exomol_line_lists
from .hitran_molecule_utils import LINE_WING_CM1
from .molecules import EXOMOL_ISOTOPOLOGUES, MOLECULE_IDS, abundance


EXOMOL_URL = "https://www.exomol.com"
# Rarer isotopologues are left out: each is another download as large as the main one.
MIN_ABUNDANCE = 0.05
CONFIRM_BYTES = 1.0e9
_BROADENERS = ("H2", "He", "air", "self", "N2", "O2", "CO2", "H2O", "CO", "CH4", "NH3", "Ar")
_WORKERS = 4
_ATTEMPTS = 5
_RETRY_SECONDS = 3.0
# Marks a folder whose first download has not finished (empty file), or that lacks isotopologues
# whose line lists end below the ranges requested so far (the highest of those ends, in cm^-1).
_INCOMPLETE = "download_incomplete"
_NAME = re.compile(r"[\w.+-]+")
_CHUNK = re.compile(r"__(\d+)-(\d+)\.trans$")


@dataclass(frozen=True)
class RemoteFile:
    url: str
    path: Path
    size: int
    etag: str = ""

    @property
    def part(self) -> Path:
        """The partial file, named by the version on the server so that versions never mix."""
        version = hashlib.sha1(self.etag.encode()).hexdigest()[:8]
        return self.path.with_name(f"{self.path.name}.{version}.part")


def _open(url: str, *, method: str = "GET", start: int = 0, etag: str = ""):
    headers = {"User-Agent": "pyharp"}
    if start:
        # With If-Range, the server sends the whole file if it has changed.
        headers |= {"Range": f"bytes={start}-", **({"If-Range": etag} if etag else {})}
    for attempt in range(_ATTEMPTS):
        try:
            return urlopen(Request(url, headers=headers, method=method), timeout=60)
        except HTTPError as exc:
            if exc.code < 500 or attempt == _ATTEMPTS - 1:
                raise
        except (URLError, OSError) as exc:
            if attempt == _ATTEMPTS - 1:
                raise RuntimeError(f"Cannot reach ExoMol at {url}: {exc}") from exc
        time.sleep(_RETRY_SECONDS * (attempt + 1))


def _json(url: str) -> dict | None:
    try:
        with _open(url) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"ExoMol refused {url}: {exc}") from exc


def _size(url: str) -> tuple[int, str] | None:
    """Return the size and version tag of a file, or None if ExoMol does not have it."""
    try:
        with _open(url, method="HEAD") as response:
            return int(response.headers["Content-Length"]), response.headers.get("ETag") or ""
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"ExoMol refused {url}: {exc}") from exc


def _directory_url(species_name: str, *parts: str) -> str:
    return "/".join([EXOMOL_URL, "db", *(quote(part) for part in (species_name.replace("+", "_p"), *parts))])


def _listed_datasets(species_name: str) -> dict[str, dict[str, tuple[bool, list[str]]]]:
    """Return {isotopologue: {dataset: (recommended, transition file names)}} from the API."""
    reply = _json(f"{EXOMOL_URL}/api/?{urlencode({'molecule': species_name, 'datatype': 'linelist'})}") or {}
    result: dict[str, dict[str, tuple[bool, list[str]]]] = {}
    for entry in reply.values():
        for dataset, item in entry.get("linelist", {}).items():
            if not isinstance(item, dict) or not _NAME.fullmatch(dataset):
                continue
            for file in item.get("files", []):
                iso, separator, _ = file["url"].rpartition("/")[2].partition(f"__{dataset}")
                if not separator or iso not in EXOMOL_ISOTOPOLOGUES[species_name]:
                    continue
                names = result.setdefault(iso, {}).setdefault(dataset, (bool(item.get("recommended")), []))[1]
                name = file["url"].rpartition("/")[2]
                if _strip_bz2(name).endswith(".trans") and _NAME.fullmatch(name) and name not in names:
                    names.append(name)
    return result


def _transition_names(stem: str, listed: Sequence[str], definition: dict, ranges: Iterable[tuple[float, float]]) -> list[str]:
    """Return the transition files that overlap the ranges, including chunks the API does not list."""
    transitions = definition["dataset"]["transitions"]
    top = float(transitions["max_wavenumber"])
    chunks = {}
    whole = []
    for name in listed:
        match = _CHUNK.search(_strip_bz2(name))
        if match is None:
            whole.append(name)
        else:
            chunks[int(match[1]), int(match[2])] = name
    count = int(transitions["number_of_transition_files"])
    if not chunks and (whole or count <= 1):
        return whole or [f"{stem}.trans.bz2"]
    width = min(stop - start for start, stop in chunks) if chunks else round(top / count)
    result = {}
    for lower, upper in ranges:
        position = int(lower // width) * width
        while position < min(upper, top):
            cover = next((key for key in chunks if key[0] <= position < key[1]), (position, position + width))
            result[cover] = chunks.get(cover, f"{stem}__{cover[0]:05d}-{cover[1]:05d}.trans.bz2")
            position = cover[1]
    return whole + [result[key] for key in sorted(result)]


def _sized(url: str, folder: Path, names: Iterable[str], *, required: bool) -> list[RemoteFile]:
    names = list(names)
    with ThreadPoolExecutor(_WORKERS) as executor:
        sizes = list(executor.map(lambda name: _size(f"{url}/{quote(name)}"), names))
    missing = [name for name, size in zip(names, sizes) if size is None]
    if required and missing:
        raise RuntimeError(f"ExoMol does not have {', '.join(missing[:5])} in {url}.")
    return [RemoteFile(f"{url}/{quote(name)}", folder / name, *size) for name, size in zip(names, sizes) if size is not None]


def _choose_dataset(species_name: str, iso: str, datasets: dict[str, tuple[bool, list[str]]]) -> tuple[str, dict] | None:
    """Return the first recommended line list with a definition file, else the first one listed."""
    for dataset in sorted(datasets, key=lambda name: not datasets[name][0]):
        definition = _json(f"{_directory_url(species_name, iso, dataset)}/{quote(iso)}__{quote(dataset)}.def.json")
        if definition is not None:
            return dataset, definition
    return None


def _is_incomplete(folder: Path, ranges: list[tuple[float, float]]) -> bool:
    """Return whether the folder may lack an isotopologue with lines in the ranges."""
    marker = folder / _INCOMPLETE
    if not marker.exists():
        return False
    end = marker.read_text().strip()
    return not end or min(lower for lower, _ in ranges) < float(end)


def _plan_new_species(
    species_name: str, folder: Path, ranges: list[tuple[float, float]]
) -> tuple[list[RemoteFile], float]:
    """Return the files to fetch, and the highest end of the line lists that end below the ranges."""
    listed = _listed_datasets(species_name)
    ids = EXOMOL_ISOTOPOLOGUES[species_name]
    share = {iso: abundance(MOLECULE_IDS[species_name], ids[iso]) for iso in ids}
    files: list[RemoteFile] = []
    covered = 0.0
    ends = {}
    for iso in sorted((iso for iso in ids if share[iso] >= MIN_ABUNDANCE), key=lambda iso: -share[iso]):
        chosen = _choose_dataset(species_name, iso, listed.get(iso, {}))
        if chosen is None:
            print(f"{species_name} {iso}: ExoMol lists no line list; left out")
            continue
        dataset, definition = chosen
        stem = f"{iso}__{dataset}"
        url = _directory_url(species_name, iso, dataset)
        transitions = _transition_names(stem, listed[iso][dataset][1], definition, ranges)
        if not transitions:
            ends[stem] = float(definition["dataset"]["transitions"]["max_wavenumber"])
            continue
        names = [f"{stem}.def", f"{stem}.def.json", f"{stem}.pf", *transitions]
        # The states file marks a line list as present, so it comes last.
        files += _sized(_directory_url(species_name, iso), folder, [f"{iso}__{key}.broad" for key in _BROADENERS], required=False)
        files += _sized(url, folder, [*names, f"{stem}.states.bz2"], required=True)
        covered += share[iso]
        print(f"{species_name} {iso}: ExoMol line list {dataset}, abundance {share[iso]:.3g}")
    left_out = ", ".join(f"{stem} ends at {end:g} cm^-1" for stem, end in ends.items())
    if not files:
        reason = f"has no {species_name} lines in this range: {left_out}" if ends else f"lists no line list for {species_name}"
        raise RuntimeError(f"ExoMol {reason}.")
    if ends:
        print(f"{species_name}: left out in this range: {left_out}")
    print(f"{species_name}: these isotopologues are {100.0 * covered:.1f}% of the natural mixture")
    return files, max(ends.values(), default=0.0)


def _plan_missing_chunks(
    species_name: str, item: ExomolLineList, ranges: list[tuple[float, float]]
) -> list[RemoteFile]:
    try:
        for lower, upper in ranges:
            _select_transitions(item, lower, upper)
        return []
    except FileNotFoundError as exc:
        url = _directory_url(species_name, item.isotopologue, item.dataset)
        stem = f"{item.isotopologue}__{item.dataset}"
        definition = _json(f"{url}/{quote(stem)}.def.json")
        if definition is None:
            raise RuntimeError(f"{exc} ExoMol has no line list of this name.") from exc
    listed = _listed_datasets(species_name).get(item.isotopologue, {}).get(item.dataset, (False, []))[1]
    present = {_strip_bz2(path.name) for path, _, _ in item.transitions}
    names = [name for name in _transition_names(stem, listed, definition, ranges) if _strip_bz2(name) not in present]
    return _sized(url, item.states.parent, names, required=True)


def _partial_size(file: RemoteFile) -> int:
    return min(file.part.stat().st_size, file.size) if file.part.exists() else 0


class _Progress:
    """Prints the amount downloaded at every tenth of the total."""

    def __init__(self, total: int):
        self.total, self.done, self.lock = total, 0, threading.Lock()

    def add(self, size: int) -> None:
        with self.lock:
            before, self.done = self.done, self.done + size
            if self.done * 10 // self.total > before * 10 // self.total:
                print(f"ExoMol: downloaded {self.done / 1e6:.1f} of {self.total / 1e6:.1f} MB", flush=True)


def _fetch(file: RemoteFile, progress: _Progress, stop: threading.Event) -> None:
    """Download one file, resuming a partial one, and give it its name only when complete."""
    part = file.part
    for old in file.path.parent.glob(f"{glob.escape(file.path.name)}.????????.part"):  # not those of X.def.json for X.def
        if old != part:  # of a version that ExoMol has replaced
            old.unlink()
    for attempt in range(_ATTEMPTS):
        start = part.stat().st_size if part.exists() else 0
        if start > file.size:
            part.unlink()
            start = 0
        if start < file.size:
            try:
                with _open(file.url, start=start, etag=file.etag) as response:
                    with part.open("ab" if response.status == 206 else "wb") as output:
                        while block := response.read1(1 << 20):  # returns what has arrived
                            if stop.is_set():
                                raise RuntimeError("The ExoMol download was stopped.")
                            output.write(block)
                            progress.add(len(block))
            except HTTPError as exc:
                raise RuntimeError(f"ExoMol refused {file.url}: {exc}") from exc
            except OSError as exc:
                if exc.errno is not None and not isinstance(exc, (ConnectionError, TimeoutError)):
                    raise  # a local problem such as a full disk
        if part.exists() and part.stat().st_size == file.size:
            part.replace(file.path)
            return
        if stop.wait(_RETRY_SECONDS * (attempt + 1)):
            raise RuntimeError("The ExoMol download was stopped.")
    raise RuntimeError(f"Download of {file.url} is incomplete. Run the command again to resume it.")


def _confirm(total: int, folder: Path) -> None:
    question = f"Download {total / 1e9:.1f} GB from ExoMol to {folder}? [y/N] "
    try:
        answer = input(question)
    except EOFError:
        answer = ""
        print()
    if answer.strip().lower() not in ("y", "yes"):
        raise RuntimeError(f"The {total / 1e9:.1f} GB ExoMol download was not confirmed; answer y to start it.")


def download_missing_exomol_files(
    exomol_dir: Path, species_names: Iterable[str], wn_ranges: Iterable[tuple[float, float]], *, definitions: bool = False
) -> None:
    """Fetch the line lists of species without files, and missing chunks of those with files.

    Only transition files within the line wings of ``wn_ranges`` are fetched. Downloads
    above 1 GB ask for confirmation. Complete local line lists need no network access.
    With ``definitions``, a list without its ``.def.json`` file, which PyExoCross needs, is not complete.
    """
    exomol_dir = Path(exomol_dir)
    ranges = [(max(0.0, lower - LINE_WING_CM1), upper + LINE_WING_CM1) for lower, upper in wn_ranges]
    files: list[RemoteFile] = []
    new_folders: dict[Path, float] = {}
    for name in species_names:
        folder = exomol_dir / name.replace("+", "_p")
        try:
            items = () if _is_incomplete(folder, ranges) else find_exomol_line_lists(exomol_dir, name)
        except FileNotFoundError:
            items = ()
        if not items:
            planned, end = _plan_new_species(name, folder, ranges)
            files += planned
            new_folders[folder] = end
            continue
        _report_absent_isotopologues(name, items, exomol_dir)
        for item in items:
            if abundance(MOLECULE_IDS[name], item.local_iso_id) > 0.0:
                files += _plan_missing_chunks(name, item, ranges)
                stem = f"{item.isotopologue}__{item.dataset}"
                if definitions and not (item.states.parent / f"{stem}.def.json").exists():
                    url = _directory_url(name, item.isotopologue, item.dataset)
                    files += _sized(url, item.states.parent, [f"{stem}.def.json"], required=False)
    files = [file for file in files if not (file.path.exists() and file.path.stat().st_size == file.size)]
    if files:
        _download(files, exomol_dir, new_folders)
    for folder, end in new_folders.items():
        if end:  # a lower range needs the isotopologues left out
            (folder / _INCOMPLETE).write_text(f"{end}\n")
        else:
            (folder / _INCOMPLETE).unlink(missing_ok=True)


def _report_absent_isotopologues(species_name: str, items: Sequence[ExomolLineList], exomol_dir: Path) -> None:
    present = {item.isotopologue for item in items}
    ids = EXOMOL_ISOTOPOLOGUES[species_name]
    share = {iso: abundance(MOLECULE_IDS[species_name], ids[iso]) for iso in ids if iso not in present}
    absent = [f"{iso} ({100.0 * share[iso]:.1f}%)" for iso in share if share[iso] >= MIN_ABUNDANCE]
    if absent:
        print(f"{species_name}: no line list in {exomol_dir} for {', '.join(absent)}; the lines of this isotopologue are left out")


def _download(files: list[RemoteFile], exomol_dir: Path, new_folders: Iterable[Path]) -> None:
    remaining = sum(file.size - _partial_size(file) for file in files)
    print(f"ExoMol: {len(files)} files, {remaining / 1e6:.1f} MB to download to {exomol_dir}", flush=True)
    existing = next(path for path in (exomol_dir, *exomol_dir.resolve().parents) if path.exists())
    free = shutil.disk_usage(existing).free
    if remaining > free:
        raise RuntimeError(f"{exomol_dir} has {free / 1e9:.1f} GB free; the ExoMol files need {remaining / 1e9:.1f} GB.")
    if remaining > CONFIRM_BYTES:
        _confirm(remaining, exomol_dir)
    for folder in {file.path.parent for file in files}:
        folder.mkdir(parents=True, exist_ok=True)
    for folder in new_folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / _INCOMPLETE).write_text("")
    last = [file for file in files if _strip_bz2(file.path.name).endswith(".states")]
    progress = _Progress(remaining or 1)
    stop = threading.Event()
    for group in ([file for file in files if file not in last], last):
        with ThreadPoolExecutor(_WORKERS) as executor:
            try:
                list(executor.map(lambda file: _fetch(file, progress, stop), group))
            except BaseException:  # Ctrl-C too: do not wait for the files in flight
                stop.set()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
