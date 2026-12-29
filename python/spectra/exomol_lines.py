"""Build line tables for the fast engine from locally downloaded ExoMol line lists.

A line list is one ``<iso>__<dataset>.states[.bz2]`` file, its ``.trans[.bz2]`` file or
wavenumber chunks, and its ``.pf`` file, where ``<iso>`` is ExoMol's isotopologue name such
as ``12C-16O``. ``<iso>__<broadener>.broad`` files give pressure broadening. The ``.def``
file supplies the default broadening and the wavenumber limit of the list.

ExoMol differs from HITRAN in ways handled here: intensities are for a pure isotopologue
and are scaled by the HITRAN abundance. Widths are read per atm, as PyExoCross reads them and as
the 2024 ExoMol release (Tennyson et al. 2024, Section 4) defines them. The sources disagree: the
``.def`` files, the 2016 database paper and Barton et al. (2017), the source of the H2O H2 and He
widths, say per bar. The files settle it where they can be checked: widths taken from HITRAN (CO air)
equal HITRAN's per-atm values, and the H2O H2 file is the table of Barton et al. converted to per atm.
The H2O He file is that table unconverted, so its widths are read 1.3% too narrow.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .hitemp_lines import C2_CM_K, T_REF_K
from .line_kernel import LINE_DTYPE
from .molecules import EXOMOL_ISOTOPOLOGUES


SPEED_OF_LIGHT_CM_S = 2.99792458e10
_TRANS_CHUNK_ROWS = 2_000_000
_TABLE_VERSION = 3
# The value ExoMol gives most molecules without measured widths, for .def files that say None.
_GENERIC_BROADENING = {"gamma": 0.07, "n": 0.5}

_PARTITION_TOLERANCE = 0.05
# Energies count from the ground state, or from slightly below it (64 cm^-1 for H3+).
_GROUND_STATE_MAX_CM1 = 1000.0
# A table serves all temperatures, so its partition function is checked at these.
_CHECK_TEMPERATURES_K = (296.0, 1000.0, 2000.0)

# Temporary folders of links to ExoMol files. An interrupted run can leave one behind.
PYEXOCROSS_FOLDER_PREFIX = "pyharp_pyexocross_"

_STATES_PATTERN = re.compile(r"^(?P<iso>.+?)__(?P<dataset>.+)\.states(?:\.bz2)?$")
_TRANS_RANGE_PATTERN = re.compile(r"__(?P<lo>\d+)-(?P<hi>\d+)$")


@dataclass(frozen=True)
class ExomolLineList:
    """Files of one ExoMol line list."""

    local_iso_id: int
    isotopologue: str
    dataset: str
    states: Path
    partition: Path
    # (path, lowest, highest wavenumber); files not split by wavenumber cover (0, inf).
    transitions: tuple[tuple[Path, float, float], ...]
    definition: Path | None = None
    broadening: Mapping[str, Path] = field(default_factory=dict)

    def files(self) -> tuple[Path, ...]:
        extra = () if self.definition is None else (self.definition,)
        return (self.states, self.partition, *(item[0] for item in self.transitions), *extra, *self.broadening.values())


def _strip_bz2(name: str) -> str:
    return name[: -len(".bz2")] if name.endswith(".bz2") else name


def find_exomol_line_lists(exomol_dir: Path, species_name: str) -> tuple[ExomolLineList, ...]:
    """Return the species' line lists under ``exomol_dir``, one per isotopologue, by isotopologue id."""
    names = EXOMOL_ISOTOPOLOGUES.get(species_name, {})
    files = [
        path
        for path in sorted(Path(exomol_dir).rglob("*"))
        if path.is_file()
        and not any(part.startswith(PYEXOCROSS_FOLDER_PREFIX) for part in path.relative_to(exomol_dir).parts)
    ]
    found: dict[int, ExomolLineList] = {}
    for path in files:
        match = _STATES_PATTERN.match(path.name)
        if match is None or match["iso"] not in names:
            continue
        iso_id = names[match["iso"]]
        if iso_id in found:
            raise ValueError(
                f"Several ExoMol line lists for {match['iso']} under {exomol_dir}: "
                f"{found[iso_id].states} and {path}. Keep one."
            )
        stem = f"{match['iso']}__{match['dataset']}"
        found[iso_id] = _collect_line_list(files, path, stem, iso_id, match["iso"], match["dataset"])
    if not found:
        raise FileNotFoundError(f"No ExoMol line list for {species_name} under {exomol_dir}.")
    broadening = {item.isotopologue: _broadening_files(files, item.isotopologue, species_name) for item in found.values()}
    result = []
    for iso_id in sorted(found):
        item = found[iso_id]
        # ExoMol often publishes widths for the main isotopologue only; share them.
        merged = dict(broadening[item.isotopologue])
        for other in sorted(found):
            for key, path in broadening[found[other].isotopologue].items():
                merged.setdefault(key, path)
        result.append(ExomolLineList(**{**item.__dict__, "broadening": dict(sorted(merged.items()))}))
    return tuple(result)


def has_exomol_files(exomol_dir: Path, species_name: str) -> bool:
    """Return whether ``exomol_dir`` holds an ExoMol line list for the species."""
    try:
        find_exomol_line_lists(exomol_dir, species_name)
    except FileNotFoundError:
        return False
    return True


def _collect_line_list(
    files: Sequence[Path], states: Path, stem: str, iso_id: int, isotopologue: str, dataset: str
) -> ExomolLineList:
    def single(suffix: str) -> Path | None:
        return next((path for path in files if path.name == stem + suffix), None)

    transitions = []
    for path in files:
        name = _strip_bz2(path.name)
        if not name.endswith(".trans"):
            continue
        name = name[: -len(".trans")]
        if name == stem:
            transitions.append((path, 0.0, float("inf")))
        elif name.startswith(stem) and (chunk := _TRANS_RANGE_PATTERN.fullmatch(name[len(stem) :])):
            transitions.append((path, float(chunk["lo"]), float(chunk["hi"])))
        elif name.startswith(f"{stem}__"):  # a band system or transition type, such as __B-X or __E2
            transitions.append((path, 0.0, float("inf")))
    transitions.sort(key=lambda item: item[1:])
    names = [_strip_bz2(item[0].name) for item in transitions]
    if len(set(names)) != len(names) or (f"{stem}.trans" in names and any(item[2] < float("inf") for item in transitions)):
        raise ValueError(f"Duplicate ExoMol transition files for {stem}: {[str(item[0]) for item in transitions]}.")
    partition = single(".pf")
    if partition is None or not transitions:
        missing = ".pf" if partition is None else ".trans"
        raise ValueError(f"ExoMol line list {stem} has no {missing} file beside {states}.")
    return ExomolLineList(iso_id, isotopologue, dataset, states, partition, tuple(transitions), single(".def"))


def _broadening_files(files: Sequence[Path], isotopologue: str, species_name: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in files:
        if path.name.startswith(f"{isotopologue}__") and path.name.endswith(".broad"):
            key = path.name[len(isotopologue) + 2 : -len(".broad")].lower()
            result.setdefault("self" if key == species_name.lower() else key, path)
    return result


def read_definition(path: Path) -> dict[str, float]:
    """Return the numeric ``.def`` entries used here, keyed by a short name."""
    prefixes = {
        "Maximum wavenumber": "wavenumber_max_cm1",
        "Default value of Lorentzian half-width": "gamma",
        "Default value of temperature exponent": "n",
    }
    result: dict[str, float] = {}
    for line in Path(path).read_text().splitlines():
        value, _, comment = line.partition("#")
        for prefix, key in prefixes.items():
            if comment.strip().startswith(prefix) and value.strip() != "None":
                result[key] = float(value)
    return result


def read_states(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return energy (cm^-1), total degeneracy and J, indexed by state id. Unused ids are NaN."""
    table = pd.read_csv(
        path, sep=r"\s+", header=None, usecols=[0, 1, 2, 3], quoting=csv.QUOTE_NONE,
        dtype={0: np.int64, 1: np.float64, 2: np.float64, 3: np.float64},
    )
    ids = table[0].to_numpy()
    columns = []
    for name in (1, 2, 3):
        values = np.full(ids.max() + 1, np.nan)
        values[ids] = table[name].to_numpy()
        columns.append(values)
    return columns[0], columns[1], columns[2]


def read_partition_function(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the temperatures and values of a ``.pf`` file."""
    table = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    return table[:, 0], table[:, 1]


@dataclass(frozen=True)
class Broadening:
    """Lorentz half width (cm^-1/atm at 296 K) and temperature exponent as a function of rotation.

    Values depend on the lower J, with refinements for given (lower, upper) J pairs, or on
    m = -J_lower (P), J_lower (Q), J_lower + 1 (R). Beyond the table the nearest value is used.
    """

    index: np.ndarray  # lower J or, with by_m, m
    gamma: np.ndarray
    n: np.ndarray
    pairs: np.ndarray  # rows of (2 J_lower, 2 J_upper, gamma, n), sorted by _pair_key
    by_m: bool = False
    averaged: bool = False  # over K

    def evaluate(self, j_lower: np.ndarray, j_upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        position = j_lower
        if self.by_m:
            position = np.where(j_upper > j_lower, j_lower + 1.0, np.where(j_upper < j_lower, -j_lower, j_lower))
            if self.index[0] >= 0.0:  # the table lists |m| only
                position = np.abs(position)
        gamma = np.interp(position, self.index, self.gamma)
        n = np.interp(position, self.index, self.n)
        if self.pairs.shape[0]:
            keys = _pair_key(self.pairs[:, 0], self.pairs[:, 1])
            wanted = _pair_key(2.0 * j_lower, 2.0 * j_upper)
            index = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
            hit = keys[index] == wanted
            gamma = np.where(hit, self.pairs[index, 2], gamma)
            n = np.where(hit, self.pairs[index, 3], n)
        return gamma, n


def _pair_key(two_j_lower: np.ndarray, two_j_upper: np.ndarray) -> np.ndarray:
    return np.rint(two_j_lower).astype(np.int64) * 100_000 + np.rint(two_j_upper).astype(np.int64)


def read_broadening(path: Path) -> Broadening:
    """Read the widths of a ``.broad`` file as a function of J or m.

    Used are the J (``a0``) and J-pair (``a1``) records. Files without them give widths by m:
    the mean over K, or over Ka and Kc, of the ``m1`` and ``a5`` records, and the ``m0``
    records for the m that those do not cover. Other records are ignored, and so are the
    ``a1`` records of a file with ``a0`` records that repeats a J pair with different values.
    """
    by_j: dict[float, tuple[float, float]] = {}
    by_pair: dict[tuple[float, float], list[tuple[float, float]]] = {}
    by_m: dict[float, list[tuple[float, float]]] = {}
    resolved: dict[float, list[tuple[float, float]]] = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] not in ("a0", "a1", "a5", "m0", "m1"):
            continue
        value = (float(fields[1]), float(fields[2]))
        numbers = [float(field) for field in fields[3:]]
        if fields[0] == "a0":
            by_j[numbers[0]] = value
        elif fields[0] == "a1":
            by_pair.setdefault((numbers[0], numbers[1]), []).append(value)
        elif fields[0] == "a5":
            # J Ka Kc of both states. Files differ in which comes first, but |m| is the larger J.
            m = max(numbers[0], numbers[3])
            for key in {m, -m}:
                resolved.setdefault(key, []).append(value)
        else:
            (by_m if fields[0] == "m0" else resolved).setdefault(numbers[0], []).append(value)
    if not by_j and not by_pair:
        if not by_m and not resolved:
            raise ValueError(f"{path} has no a0, a1, a5, m0 or m1 broadening records.")
        by_m, resolved = _both_signs(by_m, bool(resolved)), _both_signs(resolved, True)
        table = {key: np.mean(values, axis=0) for key, values in {**by_m, **resolved}.items()}
        index = np.asarray(sorted(table))
        values = np.asarray([table[m] for m in index])
        return Broadening(index, values[:, 0], values[:, 1], np.empty((0, 4)), by_m=True, averaged=bool(resolved))
    ambiguous = any(len(set(values)) > 1 for values in by_pair.values())
    if not by_j:
        if ambiguous:
            raise ValueError(f"{path} repeats J pairs with different widths and has no a0 records.")
        for j in {pair[0] for pair in by_pair}:
            by_j[j] = tuple(np.mean([values[0] for pair, values in by_pair.items() if pair[0] == j], axis=0))
    rows = [] if ambiguous else [(2.0 * lo, 2.0 * up, *values[0]) for (lo, up), values in by_pair.items()]
    pairs = np.asarray(sorted(rows), dtype=np.float64).reshape(-1, 4)
    index = np.asarray(sorted(by_j))
    values = np.asarray([by_j[j] for j in index])
    return Broadening(index, values[:, 0], values[:, 1], pairs)


def _both_signs(records: dict[float, list[tuple[float, float]]], wanted: bool) -> dict[float, list[tuple[float, float]]]:
    """Return records listed by |m| for both signs of m, so that they combine with signed ones."""
    if not wanted or any(m < 0.0 for m in records):
        return records
    return {**records, **{-m: values for m, values in records.items()}}


def _line_list_broadening(item: ExomolLineList) -> tuple[dict[str, Broadening], list[str]]:
    """Return widths for every broadener, with ``air`` and ``self`` always present, and notes on them."""
    result = {}
    notes = []
    for key, path in item.broadening.items():
        try:
            result[key] = read_broadening(path)
        except (ValueError, IndexError) as exc:
            # The run may not need this broadener.
            notes.append(f"{key}: {path.name} was not usable ({exc})")
            continue
        if result[key].averaged:
            notes.append(f"{key}: mean over K of the widths in {path.name}")
    listed = set(result)
    for key, other in (("air", "self"), ("self", "air")):
        if key in listed:
            continue
        defaults = {} if item.definition is None else read_definition(item.definition)
        source = ".def default"
        if item.definition is not None and not {"gamma", "n"} <= set(defaults):
            if other in listed:
                result[key] = result[other]
                notes.append(f"{key}: {other} widths, as ExoMol gives no {key} or default ones")
                continue
            defaults, source = _GENERIC_BROADENING, "generic value, as ExoMol gives none,"
        if not defaults:
            raise ValueError(
                f"{item.isotopologue} has no {key} .broad file, and no .def file supplies its default broadening."
            )
        result[key] = Broadening(
            np.zeros(1), np.array([defaults["gamma"]]), np.array([defaults["n"]]), np.empty((0, 4))
        )
        notes.append(f"{key}: {source} gamma={defaults['gamma']:g} cm^-1/atm, n={defaults['n']:g}")
    return result, notes


def partition_sum_note(
    isotopologue: str, energy: np.ndarray, degeneracy: np.ndarray, temperatures: np.ndarray, values: np.ndarray
) -> str | None:
    """Return a warning if the ``.pf`` values differ by more than 5% from the sum over the states.

    Files without the lowest states, such as N2 (excited electronic states only), are not checked.
    """
    known = ~np.isnan(energy)
    if not known.any() or energy[known].min() > _GROUND_STATE_MAX_CM1:
        return None
    ratios = [
        value / np.sum(degeneracy[known] * np.exp(-C2_CM_K * energy[known] / temperature))
        for temperature, value in zip(temperatures, values)
    ]
    off = [f"{r:.3g} at {t:g} K" for t, r in zip(temperatures, ratios) if abs(r - 1.0) > _PARTITION_TOLERANCE]
    if not off:
        return None
    return (
        f"Warning: check the ExoMol data of {isotopologue}. Its .pf partition function divided by the sum over "
        f"its .states file is {', '.join(off)}; line strengths scale with 1/.pf."
    )


def _select_transitions(item: ExomolLineList, lower: float, upper: float) -> list[Path]:
    """Return the transition files that overlap the range, and fail if a chunk is missing."""
    limit = upper
    if item.definition is not None:
        limit = min(limit, read_definition(item.definition).get("wavenumber_max_cm1", limit))
    selected = [entry for entry in item.transitions if entry[2] > lower and entry[1] <= upper]
    covered = lower
    for path, start, stop in selected:
        if start > covered:
            break
        covered = max(covered, stop)
    if covered < limit:
        raise FileNotFoundError(
            f"ExoMol transition files of {item.isotopologue}__{item.dataset} do not cover "
            f"{covered:g}-{limit:g} cm^-1. Download the missing chunks."
        )
    return [entry[0] for entry in selected]


def line_intensity_296k(
    *, nu: np.ndarray, einstein_a: np.ndarray, elower: np.ndarray, g_upper: np.ndarray, q_ref: float, abundance: float
) -> np.ndarray:
    """Return the HITRAN-style intensity at 296 K in cm/molecule, including the abundance."""
    return (
        abundance * g_upper * einstein_a / (8.0 * np.pi * SPEED_OF_LIGHT_CM_S * nu**2 * q_ref)
        * np.exp(-C2_CM_K * elower / T_REF_K) * -np.expm1(-C2_CM_K * nu / T_REF_K)
    )


def _table_paths(table_dir: Path, table_name: str) -> tuple[Path, Path, Path]:
    table_dir = Path(table_dir)
    return table_dir / f"{table_name}.lines.bin", table_dir / f"{table_name}.pf.npz", table_dir / f"{table_name}.json"


def prepare_exomol_table(
    *,
    line_lists: Sequence[ExomolLineList],
    table_dir: Path,
    table_name: str,
    molecule_id: int,
    wavenumber_min_cm1: float,
    wavenumber_max_cm1: float,
    abundance: Callable[[int, int], float],
    refresh: bool = False,
) -> dict:
    """Write (or reuse) the line table of a species and return its metadata.

    Every transition centered in the range is kept, so the table serves all temperatures;
    the line engine drops weak lines at the temperature of each state.
    """
    data_path, pf_path, meta_path = _table_paths(table_dir, table_name)
    lower, upper = float(wavenumber_min_cm1), float(wavenumber_max_cm1)
    request = {
        "version": _TABLE_VERSION,
        "molecule_id": int(molecule_id),
        "wavenumber_range_cm1": [lower, upper],
        "sources": [
            [item.local_iso_id, str(path), path.stat().st_size, path.stat().st_mtime_ns]
            for item in line_lists
            for path in item.files()
        ],
    }
    if not refresh and data_path.exists() and pf_path.exists() and meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing.get("request") == request:
            return existing

    broadening = {item.local_iso_id: _line_list_broadening(item) for item in line_lists}
    broadeners = sorted(set().union(*(widths for widths, _ in broadening.values())))
    names = set(LINE_DTYPE.names)
    extra = [(f"{kind}_{key}", "f8") for key in broadeners for kind in ("gamma", "n") if f"{kind}_{key}" not in names]
    dtype = np.dtype(LINE_DTYPE.descr + extra)

    Path(table_dir).mkdir(parents=True, exist_ok=True)
    tmp_data, tmp_pf, tmp_meta = (path.with_name(f".{os.getpid()}.tmp.{path.name}") for path in (data_path, pf_path, meta_path))
    partition = {}
    warnings = []
    n_lines = 0
    try:
        with tmp_data.open("wb") as out:
            for item in line_lists:
                paths = _select_transitions(item, lower, upper)
                temperatures, values = read_partition_function(item.partition)
                partition[f"T_{item.local_iso_id}"], partition[f"Q_{item.local_iso_id}"] = temperatures, values
                q_ref = _interpolate_partition_sum(temperatures, values, T_REF_K, item.isotopologue)
                states = read_states(item.states)
                known = [t for t in _CHECK_TEMPERATURES_K if temperatures[0] <= t <= temperatures[-1]]
                warning = partition_sum_note(
                    item.isotopologue, states[0], states[1], np.array(known), np.interp(known, temperatures, values)
                )
                warnings += [] if warning is None else [warning]
                widths = broadening[item.local_iso_id][0]
                fraction = float(abundance(int(molecule_id), item.local_iso_id))
                for path in paths:
                    for chunk in pd.read_csv(
                        path, sep=r"\s+", header=None, usecols=[0, 1, 2], chunksize=_TRANS_CHUNK_ROWS,
                        dtype={0: np.int64, 1: np.int64, 2: np.float64},
                    ):
                        lines = _convert_transitions(
                            chunk[0].to_numpy(), chunk[1].to_numpy(), chunk[2].to_numpy(), states, widths,
                            dtype=dtype, lower=lower, upper=upper, q_ref=q_ref, abundance=fraction, source=path,
                        )
                        lines["molec_id"], lines["local_iso_id"] = molecule_id, item.local_iso_id
                        out.write(lines.tobytes())
                        n_lines += lines.shape[0]
        metadata = {
            "request": request,
            "number_of_rows": n_lines,
            "dtype": [list(entry) for entry in dtype.descr],
            "broadeners": broadeners,
            "line_lists": [f"{item.isotopologue}__{item.dataset}" for item in line_lists],
            "notes": list(dict.fromkeys(note for _, notes in broadening.values() for note in notes)),
            "warnings": warnings,
        }
        with tmp_pf.open("wb") as handle:
            np.savez(handle, **partition)
        tmp_meta.write_text(json.dumps(metadata, indent=2))
        # Drop the old metadata first and add the new one last, so a table is only reused once complete.
        meta_path.unlink(missing_ok=True)
        os.replace(tmp_data, data_path)
        os.replace(tmp_pf, pf_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for path in (tmp_data, tmp_pf, tmp_meta):
            path.unlink(missing_ok=True)
    return metadata


def _convert_transitions(
    upper_id: np.ndarray,
    lower_id: np.ndarray,
    einstein_a: np.ndarray,
    states: tuple[np.ndarray, np.ndarray, np.ndarray],
    widths: Mapping[str, Broadening],
    *,
    dtype: np.dtype,
    lower: float,
    upper: float,
    q_ref: float,
    abundance: float,
    source: Path,
) -> np.ndarray:
    energy, degeneracy, j = states
    if upper_id.size and max(upper_id.max(), lower_id.max()) >= energy.size:
        raise ValueError(f"{source} refers to states missing from the .states file.")
    nu = energy[upper_id] - energy[lower_id]
    if np.isnan(nu).any():
        raise ValueError(f"{source} refers to states missing from the .states file.")
    keep = (nu > 0.0) & (nu >= lower) & (nu <= upper)
    upper_id, lower_id, nu = upper_id[keep], lower_id[keep], nu[keep]
    lines = np.zeros(nu.size, dtype=dtype)
    lines["nu"] = nu
    lines["elower"] = energy[lower_id]
    lines["sw"] = line_intensity_296k(
        nu=nu, einstein_a=einstein_a[keep], elower=energy[lower_id], g_upper=degeneracy[upper_id],
        q_ref=q_ref, abundance=abundance,
    )
    for key, table in widths.items():
        gamma, n = table.evaluate(j[lower_id], j[upper_id])
        lines[f"gamma_{key}"] = gamma
        lines[f"n_{key}"] = n
    return lines


def load_exomol_table(table_dir: Path, table_name: str) -> tuple[np.ndarray, dict]:
    """Return the memory-mapped lines and the metadata of a prepared table."""
    data_path, _, meta_path = _table_paths(table_dir, table_name)
    metadata = json.loads(meta_path.read_text())
    dtype = np.dtype([tuple(entry) for entry in metadata["dtype"]])
    if metadata["number_of_rows"] == 0:
        return np.empty(0, dtype=dtype), metadata
    return np.memmap(data_path, dtype=dtype, mode="r", shape=(metadata["number_of_rows"],)), metadata


def load_exomol_partition_sum(table_dir: Path, table_name: str) -> Callable[[int, int, float], float]:
    """Return ``Q(molecule, isotopologue, T)`` from the ``.pf`` files behind a prepared table."""
    with np.load(_table_paths(table_dir, table_name)[1]) as archive:
        tables = {key: archive[key] for key in archive.files}

    def partition_sum(molecule_id: int, local_iso_id: int, temperature_k: float) -> float:
        return _interpolate_partition_sum(
            tables[f"T_{local_iso_id}"], tables[f"Q_{local_iso_id}"], temperature_k,
            f"molecule {molecule_id} isotopologue {local_iso_id}",
        )

    return partition_sum


def _interpolate_partition_sum(temperatures: np.ndarray, values: np.ndarray, temperature_k: float, label: str) -> float:
    if not temperatures[0] <= temperature_k <= temperatures[-1]:
        raise ValueError(
            f"{temperature_k:g} K lies outside the ExoMol partition function of {label} "
            f"({temperatures[0]:g}-{temperatures[-1]:g} K)."
        )
    return float(np.interp(temperature_k, temperatures, values))
