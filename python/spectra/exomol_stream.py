"""Cross sections from ExoMol line lists too large to store as a line table.

Transition files are decompressed, evaluated and dropped block by block, for all requested
temperatures and pressures in one pass. The line model is that of :mod:`exomol_lines` and
:mod:`line_kernel`; no intermediate file is written.
"""

from __future__ import annotations

import bz2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np

from .exomol_lines import (
    BAR_PER_ATM,
    SPEED_OF_LIGHT_CM_S,
    Broadening,
    ExomolLineList,
    _interpolate_partition_sum,
    _line_list_broadening,
    _select_transitions,
    partition_sum_note,
    read_partition_function,
    read_states,
)
from .hitemp_lines import C2_CM_K, T_REF_K
from .line_kernel import _WEIDEMAN_A, _WEIDEMAN_L, MolecularMass, _doppler_hwhm_per_cm1


_READ_BYTES = 1 << 20


@dataclass(frozen=True)
class StreamResult:
    """Cross sections in cm^2/molecule, shape (state, wavenumber), and transition counts."""

    cross_section: np.ndarray
    transitions_read: int
    transitions_used: int
    warnings: tuple[str, ...] = ()


def stream_cross_sections(
    line_lists: Sequence[ExomolLineList],
    wavenumber_grid_cm1: np.ndarray,
    states: Sequence[tuple[float, float]],
    *,
    molecule_id: int,
    diluent: Mapping[str, float],
    abundance: Callable[[int, int], float],
    molecular_mass: MolecularMass,
    boltzmann_cgs: float,
    speed_of_light_cgs: float,
    wing_cm1: float = 25.0,
    intensity_threshold: float = 0.0,
    subtract_wing_pedestal: bool = False,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> StreamResult:
    """Sum the line lists on a sorted grid for every (temperature in K, pressure in atm).

    ``diluent`` gives the broadener fractions; each needs a ``.broad`` file, except that
    ``air`` and ``self`` fall back to the ``.def`` default. ``workers`` threads each take one
    transition file at a time and hold one copy of the output. ``progress`` is called with
    the number of finished and of all files. The files are added in the order they finish,
    so runs with several workers can differ in the last bits.
    """
    try:
        from ._line_kernel import accumulate_transitions
    except ImportError as exc:
        raise RuntimeError("ExoMol lines need the compiled pyharp.spectra._line_kernel; reinstall pyharp.") from exc

    grid = np.ascontiguousarray(wavenumber_grid_cm1, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or np.any(np.diff(grid) < 0.0):
        raise ValueError("wavenumber grid must be sorted and not empty")
    if not states:
        raise ValueError("no temperature-pressure states given")
    temperatures = np.unique([float(temperature) for temperature, _ in states])
    nodes = [(int(np.searchsorted(temperatures, float(t))), float(p)) for t, p in states]
    total = np.zeros((len(states), grid.size))
    counts = [0, 0, 0]
    warnings = []
    lock = Lock()
    finished = 0
    selected = [_transition_files(item, grid, wing_cm1) for item in line_lists]
    n_files = sum(len(paths) for paths in selected)

    for item, paths in zip(line_lists, selected):
        inputs, warning = _state_inputs(
            item, temperatures, diluent, float(abundance(molecule_id, item.local_iso_id)),
            _doppler(molecule_id, item.local_iso_id, temperatures, molecular_mass, boltzmann_cgs, speed_of_light_cgs),
        )
        if warning is not None:
            warnings.append(warning)

        def run(path: Path) -> None:
            nonlocal finished
            partial = np.zeros_like(total)
            block_counts = np.zeros(3, dtype=np.int64)
            try:
                for text in iter_text_blocks(path, _READ_BYTES):
                    block_counts += accumulate_transitions(
                        text, **inputs, nodes=nodes, grid=grid, sigma=partial, threshold=float(intensity_threshold),
                        wing=float(wing_cm1), subtract_wing_pedestal=bool(subtract_wing_pedestal),
                        weideman_l=_WEIDEMAN_L, weideman_a=_WEIDEMAN_A,
                    )
            except (RuntimeError, OSError, EOFError) as exc:
                raise RuntimeError(f"{path}: {exc}") from exc
            with lock:
                total[...] += partial
                counts[:] = [int(a + b) for a, b in zip(counts, block_counts)]
                finished += 1
                if progress is not None:
                    progress(finished, n_files)

        if workers <= 1:
            for path in paths:
                run(path)
        else:
            # Decompression and the kernel both release the GIL.
            with ThreadPoolExecutor(workers) as pool:
                try:
                    list(pool.map(run, paths))
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
    if counts[2]:
        warnings.append(
            f"Warning: {counts[2]} of {counts[1]} transitions change J by more than 2, which suggests mislabelled "
            "states; they use the widths of a change by 2."
        )
    return StreamResult(total, counts[0], counts[1], tuple(warnings))


def iter_text_blocks(path: Path, read_bytes: int) -> Iterator[bytes]:
    """Yield the text of a plain or ``.bz2`` file in blocks that end at a line break."""
    compressed = path.name.endswith(".bz2")
    decompressor = bz2.BZ2Decompressor()
    complete = not compressed
    rest = b""
    with path.open("rb") as handle:
        while data := handle.read(read_bytes):
            parts = [rest]
            while compressed and data:
                parts.append(decompressor.decompress(data))
                data, complete = decompressor.unused_data, decompressor.eof
                if complete:  # another stream may follow
                    decompressor = bz2.BZ2Decompressor()
            parts.append(data)
            text = b"".join(parts)
            cut = text.rfind(b"\n") + 1
            rest = text[cut:]
            if cut:
                yield text[:cut]
    if not complete:
        raise EOFError("compressed file ended early")
    if rest:
        yield rest


def _transition_files(item: ExomolLineList, grid: np.ndarray, wing_cm1: float) -> list[Path]:
    """Return the files with lines in reach of the grid, which may have gaps that need none."""
    breaks = np.flatnonzero(np.diff(grid) > 2.0 * wing_cm1) + 1
    paths: dict[Path, None] = {}
    for part in np.split(grid, breaks):
        paths.update(dict.fromkeys(_select_transitions(item, max(0.0, part[0] - wing_cm1), part[-1] + wing_cm1)))
    return list(paths)


def _doppler(
    molecule_id: int, local_iso_id: int, temperatures: np.ndarray, molecular_mass: MolecularMass, boltzmann: float, c: float
) -> np.ndarray:
    return np.array([_doppler_hwhm_per_cm1(molecule_id, local_iso_id, t, molecular_mass, boltzmann, c) for t in temperatures])


def _state_inputs(
    item: ExomolLineList, temperatures: np.ndarray, diluent: Mapping[str, float], abundance: float, doppler: np.ndarray
) -> tuple[dict[str, np.ndarray], str | None]:
    """Return the per-state and per-temperature arrays the kernel looks up, and a warning about them."""
    energy, degeneracy, j = read_states(item.states)
    two_j = np.where(np.isnan(j), -1.0, np.rint(2.0 * j)).astype(np.int32)
    table = read_partition_function(item.partition)
    q = np.array([_interpolate_partition_sum(*table, t, item.isotopologue) for t in temperatures])
    inputs = {
        "energy": energy,
        "degeneracy": degeneracy,
        "two_j": two_j,
        # S = factor * g_upper * A / nu^2 * (exp(-c2 E_lower / T) - exp(-c2 E_upper / T))
        "boltzmann": np.exp(-C2_CM_K * energy[:, None] / temperatures),
        "strength_factor": abundance / (8.0 * np.pi * SPEED_OF_LIGHT_CM_S * q),
        "doppler": doppler,
        "width": _width_table(_line_list_broadening(item)[0], diluent, int(two_j.max()), temperatures),
    }
    return inputs, partition_sum_note(item.isotopologue, energy, degeneracy, temperatures, q)


def _width_table(
    widths: Mapping[str, Broadening], diluent: Mapping[str, float], two_j_max: int, temperatures: np.ndarray
) -> np.ndarray:
    """Return half widths per atm of the gas mixture, indexed by [2 J_lower, J_upper - J_lower + 2, temperature]."""
    missing = [key for key in diluent if key not in widths]
    if missing:
        raise ValueError(f"No ExoMol broadening for {', '.join(missing)}; available: {', '.join(sorted(widths))}.")
    j_lower = np.repeat(np.arange(two_j_max + 1)[:, None] / 2.0, 5, axis=1)
    j_upper = j_lower + np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # quadrupole lines change J by 2
    result = np.zeros((*j_lower.shape, temperatures.size))
    for key, fraction in diluent.items():
        gamma, n = widths[key].evaluate(j_lower, j_upper)
        result += fraction * BAR_PER_ATM * gamma[..., None] * (T_REF_K / temperatures) ** n[..., None]
    return result
