"""Cross sections of ExoMol line lists computed by PyExoCross.

PyExoCross (https://github.com/ExoMol/PyExoCross) is a package of the ExoMol group under the
GPL-3.0 license. It is imported only when needed and is not a requirement of pyharp.

PyExoCross reads the ExoMol files itself: levels, transitions, partition function, definition and
broadening. pyharp picks the files, and scales the cross sections, which are for the pure
isotopologue, by the natural abundance.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Mapping, Sequence

import numpy as np

from .exomol_lines import ExomolLineList, _line_list_broadening, _select_transitions


# The Faddeeva function from scipy, evaluated at the grid points.
_PROFILE = "SciPyWofzVoigt"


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
) -> np.ndarray:
    """Return cm^2/molecule with shape (state, wavenumber) for every (temperature in K, pressure in atm).

    The grid must be regular. The line wings are cut at ``wing_cm1`` and no pedestal is
    subtracted, so the result does not fit the MT_CKD water continuum.
    """
    grid = np.asarray(wavenumber_grid_cm1, dtype=np.float64)
    if grid.size < 2 or not np.allclose(grid, np.linspace(grid[0], grid[-1], grid.size), rtol=0.0, atol=1e-6 * (grid[1] - grid[0])):
        raise ValueError("PyExoCross needs a regular wavenumber grid with at least two points")
    px = import_pyexocross()
    by_pressure: dict[float, list[int]] = {}
    for index, (_, pressure) in enumerate(states):
        by_pressure.setdefault(float(pressure), []).append(index)

    total = np.zeros((len(states), grid.size))
    with TemporaryDirectory(prefix="pyharp_pyexocross_") as root:
        for item in line_lists:
            _link_files(Path(root), item, species_name, diluent, grid, wing_cm1)
            fraction = float(abundance(molecule_id, item.local_iso_id))
            for pressure, members in by_pressure.items():
                temperatures = sorted({float(states[index][0]) for index in members})
                result = px.cross_sections(
                    database="ExoMol", molecule=species_name, isotopologue=item.isotopologue, dataset=item.dataset,
                    read_path=f"{root}/", save_path=f"{root}/output/", output="memory", log="none", verbose=False,
                    temperatures=temperatures, pressures=[pressure], pressure_unit="atm",
                    min_range=float(grid[0]), max_range=float(grid[-1]), n_point=grid.size,
                    abs_emi="Ab", profile=_PROFILE, cutoff=float(wing_cm1),
                    threshold=intensity_threshold / fraction if intensity_threshold > 0.0 else None,
                    broadeners=list(diluent), ratios=[float(value) for value in diluent.values()],
                    ncputrans=int(workers), ncpufiles=1,
                )
                spectra = {float(condition.T): np.asarray(values) for condition, values in result.data.items()}
                for index in members:
                    total[index] += fraction * spectra[float(states[index][0])]
    return total


def _link_files(root: Path, item: ExomolLineList, species_name: str, diluent: Mapping[str, float], grid: np.ndarray, wing_cm1: float) -> None:
    """Link the ExoMol files of one isotopologue into the folders that PyExoCross expects."""
    folder = root / species_name / item.isotopologue / item.dataset
    folder.mkdir(parents=True)
    # PyExoCross reads the .def.json file if there is one, and the .def file otherwise.
    definitions = [item.states.parent / f"{item.isotopologue}__{item.dataset}.def.json", item.definition]
    definitions = [path for path in definitions if path is not None and path.exists()]
    if not definitions:
        raise FileNotFoundError(f"PyExoCross needs the .def or .def.json file of {item.isotopologue}__{item.dataset}.")
    transitions = _select_transitions(item, max(0.0, grid[0] - wing_cm1), grid[-1] + wing_cm1)
    for path in (item.states, item.partition, *definitions, *transitions):
        (folder / path.name).symlink_to(path.resolve())
    widths = _line_list_broadening(item)[0]
    for key in diluent:
        target = folder.parent / f"{item.isotopologue}__{key}.broad"
        other = {"air": "self", "self": "air"}.get(key)
        if key in item.broadening:
            target.symlink_to(item.broadening[key].resolve())
        elif widths[key].index.size == 1:  # ExoMol has no such file, only a default for all lines
            target.write_text(f"a0 {widths[key].gamma[0]:.4f} {widths[key].n[0]:.3f} 0\n")
        else:
            target.symlink_to(item.broadening[other].resolve())
