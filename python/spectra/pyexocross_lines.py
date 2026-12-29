"""Cross sections of ExoMol line lists computed by PyExoCross.

PyExoCross (https://github.com/ExoMol/PyExoCross) is a package of the ExoMol group under the
GPL-3.0 license. It is imported only when needed and is not a requirement of pyharp.

PyExoCross reads the ExoMol files itself: levels, transitions, partition function, definition and
broadening. pyharp picks the files, and scales the cross sections, which are for the pure
isotopologue, by the natural abundance.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np

from .exomol_lines import (
    PYEXOCROSS_FOLDER_PREFIX,
    ExomolLineList,
    _interpolate_partition_sum,
    _line_list_broadening,
    _select_transitions,
    read_partition_function,
    read_states,
)


# The Faddeeva function from scipy, evaluated at the grid points.
_PROFILE = "SciPyWofzVoigt"
# The second radiation constant of PyExoCross. HAPI's differs, by 0.1% in the level populations of N2 at 1000 K.
_C2_CM_K = 1.438776877
_TINY = 1e-280


def import_pyexocross():
    try:
        import pyexocross
    except ImportError as exc:
        raise RuntimeError(
            f"ExoMol lines are computed by PyExoCross, which cannot be imported ({exc}). Install it with "
            "pip install pyexocross beautifulsoup4 (Python 3.12 or older), or use --exomol-engine cpp."
        ) from exc
    return pyexocross


def pyexocross_cross_sections(
    line_lists: Sequence[ExomolLineList],
    wavenumber_grid_cm1: np.ndarray,
    states: Sequence[tuple[float, float]],
    *,
    species_name: str,
    molecule_id: int,
    diluent: Mapping[str, float],
    abundance: Callable[[int, int], float],
    wing_cm1: float = 25.0,
    intensity_threshold: float = 0.0,
    workers: int = 1,
    work_dir: Path | None = None,
) -> np.ndarray:
    """Return cm^2/molecule with shape (state, wavenumber) for every (temperature in K, pressure in atm).

    The grid must be regular. The line wings are cut at ``wing_cm1`` and no pedestal is
    subtracted, so the result does not fit the MT_CKD water continuum. States and isotopologues
    without lines near the grid give zeros. PyExoCross caches large transition files in a
    temporary folder, which is made in ``work_dir`` if given.
    """
    grid = np.asarray(wavenumber_grid_cm1, dtype=np.float64)
    single_point = grid.size == 1
    if single_point:  # PyExoCross needs two
        grid = np.array([grid[0], grid[0] + 0.01])
    if not np.allclose(grid, np.linspace(grid[0], grid[-1], grid.size), rtol=0.0, atol=1e-6 * (grid[1] - grid[0])):
        raise ValueError("PyExoCross needs a regular wavenumber grid")
    px = import_pyexocross()
    total = np.zeros((len(states), grid.size))
    if work_dir is not None:
        work_dir = Path(work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=PYEXOCROSS_FOLDER_PREFIX, dir=work_dir) as root, _path_without_brackets(root) as read_path:
        for item in line_lists:
            corrections = _partition_corrections(item, [float(temperature) for temperature, _ in states])
            if not _link_files(Path(root), item, species_name, diluent, grid, wing_cm1):
                continue
            fraction = float(abundance(molecule_id, item.local_iso_id))
            # One call takes several temperatures, but only one pressure and one threshold.
            calls: dict[tuple[float, float | None], list[int]] = {}
            for index, (temperature, pressure) in enumerate(states):
                if corrections[float(temperature)] < _TINY:  # every level is empty, and PyExoCross would divide by zero
                    continue
                threshold = intensity_threshold / (fraction * corrections[float(temperature)]) if intensity_threshold > 0.0 else None
                calls.setdefault((float(pressure), threshold), []).append(index)
            for (pressure, threshold), members in calls.items():
                try:
                    result = px.cross_sections(
                        database="ExoMol", molecule=species_name, isotopologue=item.isotopologue, dataset=item.dataset,
                        read_path=f"{read_path}/", save_path=f"{read_path}/output/", output="memory", log="none", verbose=False,
                        temperatures=sorted({float(states[index][0]) for index in members}),
                        pressures=[pressure], pressure_unit="atm",
                        min_range=float(grid[0]), max_range=float(grid[-1]), n_point=grid.size,
                        abs_emi="Ab", profile=_PROFILE, cutoff=float(wing_cm1), threshold=threshold,
                        broadeners=list(diluent), ratios=[float(value) for value in diluent.values()],
                        # The GPU mode renormalizes each line within the cutoff, so its results differ slightly.
                        device="CPU", ncputrans=int(workers), ncpufiles=1,
                    )
                except ValueError as exc:
                    if not str(exc).startswith("Empty result"):
                        raise
                    continue  # zero at every temperature
                spectra = {float(condition.T): np.asarray(values) for condition, values in result.data.items()}
                for index in members:
                    temperature = float(states[index][0])
                    if temperature in spectra:  # PyExoCross leaves out those that are zero everywhere
                        total[index] += fraction * corrections[temperature] * spectra[temperature]
    return total[:, :1] if single_point else total


@contextmanager
def _path_without_brackets(folder: str) -> Iterator[str]:
    """Give ``folder`` itself, or a link to it if its path has a square bracket.

    PyExoCross searches with glob and does not escape the path. Its cache still goes into ``folder``.
    """
    if "[" not in folder:
        yield folder
        return
    with TemporaryDirectory(prefix=PYEXOCROSS_FOLDER_PREFIX) as parent:
        link = Path(parent) / "links"
        link.symlink_to(folder)
        yield str(link)


def _partition_corrections(item: ExomolLineList, temperatures: Sequence[float]) -> dict[float, float]:
    """Return the factor by temperature that makes the cross sections follow the ``.pf`` file.

    PyExoCross uses the ``.pf`` file only at the whole-number temperatures it lists. Elsewhere it
    sums over the ``.states`` file, which is far too small for lists without the lowest states (N2).
    """
    table = read_partition_function(item.partition)
    wanted = {t: _interpolate_partition_sum(*table, t, item.isotopologue) for t in dict.fromkeys(temperatures)}
    listed = set(table[0].tolist())
    result = dict.fromkeys(wanted, 1.0)
    summed = [t for t in wanted if not (t.is_integer() and t in listed)]
    if summed:
        energy, degeneracy, _ = read_states(item.states)
        known = ~np.isnan(energy)
        energy, degeneracy = energy[known], degeneracy[known]
        for t in summed:
            result[t] = float(np.sum(degeneracy * np.exp(-_C2_CM_K * energy / t))) / wanted[t]
    return result


def _link_files(root: Path, item: ExomolLineList, species_name: str, diluent: Mapping[str, float], grid: np.ndarray, wing_cm1: float) -> bool:
    """Link the ExoMol files of one isotopologue into the folders that PyExoCross expects.

    Return False if the line list has no transition file for the range.
    """
    folder = root / species_name / item.isotopologue / item.dataset
    folder.mkdir(parents=True)
    # From a .def file PyExoCross takes too few column names, and then misses widths listed by Ka and Kc.
    definition = item.states.parent / f"{item.isotopologue}__{item.dataset}.def.json"
    if not definition.exists():
        raise FileNotFoundError(f"PyExoCross needs {definition}. Download it from ExoMol or use --exomol-engine cpp.")
    for path in (item.states, item.partition, definition):
        (folder / path.name).symlink_to(path.resolve())
    transitions = _select_transitions(item, max(0.0, grid[0] - wing_cm1), grid[-1] + wing_cm1)
    for number, path in enumerate(transitions):
        # PyExoCross skips names such as __B-X, __ERJ or __0000-1000, but reads every letter with digits.
        suffix = ".trans.bz2" if path.name.endswith(".bz2") else ".trans"
        (folder / f"{item.isotopologue}__{item.dataset}__T{number}{suffix}").symlink_to(path.resolve())
    widths = _line_list_broadening(item)[0]
    for key in diluent:
        target = folder.parent / f"{item.isotopologue}__{key}.broad"
        other = {"air": "self", "self": "air"}.get(key)
        if key in item.broadening:
            target.symlink_to(item.broadening[key].resolve())
        elif widths[key].index.size == 1:  # ExoMol has no such file, only a default for all lines
            # PyExoCross gives every J above the last a0 row the widths of that row.
            target.write_text(f"a0 {widths[key].gamma[0]:.4f} {widths[key].n[0]:.3f} 0\n")
        else:
            target.symlink_to(item.broadening[other].resolve())
    return bool(transitions)
