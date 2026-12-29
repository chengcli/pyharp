"""Shared CLI helpers for atmospheric mixture overview plotting."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spectra_matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .config import (
    EXOMOL_ENGINES,
    LINE_ENGINES,
    LINE_SOURCES,
    SpectroscopyConfig,
    SpectralBandConfig,
    parse_broadening_composition,
    resolve_hitran_species,
    supported_hitran_cia_pairs,
    supported_hitran_species_names,
)
from .exomol_download import download_missing_exomol_files
from .exomol_lines import has_exomol_files
from .hitemp_lines import (
    HITEMP_FILE_PATTERN,
    HITEMP_MOLECULES,
    HITEMP_URL,
    has_hitemp_files,
    hitemp_download_hint,
    missing_h2o_files,
)
from .hitran_cia_utils import load_cia_dataset
from .hitran_molecule_plot import (
    _add_legend_if_needed,
    _apply_positive_log_scale,
    _mask_nonpositive,
    _plot_transmittance_panel,
    _style_shared_axis,
)
from .hitran_molecule_utils import (
    LINE_WING_CM1,
    StreamedLineProvider,
    build_line_provider,
    download_hitran_lines,
    load_hitran_line_list,
    report_exomol_table_size,
    stream_exomol_lines,
)
from .hitran_molecule_utils import selected_pressure_bars as _selected_pressure_bars
from .hitran_molecule_utils import selected_temperatures as _selected_temperatures
from .pyexocross_lines import import_pyexocross
from .molecules import EXOMOL_ISOTOPOLOGUES
from .mt_ckd_h2o import compute_mt_ckd_h2o_continuum_components
from .utils import build_band_from_range, default_hitran_dir, parse_wn_range, process_pool_context
from .spectrum import AbsorptionSpectrum, number_density_cm3_from_pressure_temperature
from .transmittance import compute_transmittance_spectrum


@dataclass(frozen=True)
class MixtureSpeciesTerm:
    species_name: str
    mole_fraction: float
    table_name: str
    sigma_line_cm2_molecule: np.ndarray
    line_list_wavenumber_cm1: np.ndarray
    line_list_strength: np.ndarray


@dataclass(frozen=True)
class MixtureSecondarySource:
    kind: str
    label: str
    weight: float
    source_name: str
    sigma_cm2_molecule: np.ndarray
    continuum_components: tuple[np.ndarray, np.ndarray] | None = field(default=None)


@dataclass(frozen=True)
class MixtureOverviewProducts:
    band: SpectralBandConfig
    composition: dict[str, float]
    species_terms: tuple[MixtureSpeciesTerm, ...]
    secondary_sources: tuple[MixtureSecondarySource, ...]
    spectrum: AbsorptionSpectrum
    transmittance: object
    manifest_sources: tuple[dict[str, object], ...]


def _canonical_mixture_species_names() -> dict[str, str]:
    mapping: dict[str, str] = {name.upper(): name for name in supported_hitran_species_names()}
    for metadata in supported_hitran_cia_pairs():
        first, second = metadata.pair.split("-")
        mapping[first.upper()] = first
        mapping[second.upper()] = second
    return mapping


def parse_composition(value: str) -> dict[str, float]:
    canonical_names = _canonical_mixture_species_names()
    entries: list[tuple[str, float]] = []
    for chunk in str(value).split(","):
        piece = chunk.strip()
        if not piece:
            continue
        name, sep, fraction_text = piece.partition(":")
        if not sep:
            raise ValueError("composition entries must have the form SPECIES:FRACTION")
        key = name.strip().upper()
        try:
            species_name = canonical_names[key]
        except KeyError as exc:
            supported = ", ".join(sorted(canonical_names.values()))
            raise ValueError(f"Unsupported composition species {name!r}. Supported names: {supported}.") from exc
        try:
            fraction = float(fraction_text)
        except ValueError as exc:
            raise ValueError(f"Invalid mole fraction {fraction_text!r} for species {name!r}.") from exc
        if fraction < 0.0:
            raise ValueError("composition fractions must be non-negative")
        entries.append((species_name, fraction))
    if not entries:
        raise ValueError("composition must contain at least one SPECIES:FRACTION entry")
    totals: dict[str, float] = {}
    for species_name, fraction in entries:
        totals[species_name] = totals.get(species_name, 0.0) + fraction
    total_fraction = sum(totals.values())
    if total_fraction <= 0.0:
        raise ValueError("composition fractions must sum to a positive value")
    return {species_name: value / total_fraction for species_name, value in totals.items()}

def _build_species_config(
    *,
    species_name: str,
    band: SpectralBandConfig,
    hitran_dir: Path,
    refresh_hitran: bool,
    broadening_composition: dict[str, float] | None = None,
    line_source: str = "hitran",
    hitemp_dir: Path | None = None,
    hitemp_temperatures_k: tuple[float, ...] | None = None,
    line_engine: str = "hapi",
    exomol_dir: Path | None = None,
    min_line_strength: float = 1.0e-27,
    exomol_engine: str = EXOMOL_ENGINES[0],
) -> SpectroscopyConfig:
    return SpectroscopyConfig(
        output_path=Path("output") / "unused.nc",
        hitran_cache_dir=hitran_dir,
        species_name=species_name,
        broadening_composition=broadening_composition,
        refresh_hitran=refresh_hitran,
        line_source=line_source,
        hitemp_dir=hitemp_dir,
        hitemp_temperatures_k=hitemp_temperatures_k,
        line_engine=line_engine,
        exomol_dir=exomol_dir,
        exomol_engine=exomol_engine,
        min_line_strength=min_line_strength,
    )


def parse_line_sources(value: str) -> dict[str, str]:
    """Parse ``SPECIES:SOURCE,...`` into canonical species names and line sources."""
    result: dict[str, str] = {}
    for chunk in str(value).split(","):
        name, sep, source = (part.strip() for part in chunk.partition(":"))
        if not sep or source.lower() not in LINE_SOURCES:
            raise argparse.ArgumentTypeError(
                f"line sources must have the form SPECIES:SOURCE with SOURCE one of {', '.join(LINE_SOURCES)}; got {chunk!r}"
            )
        try:
            species_name = resolve_hitran_species(name).name
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        if species_name in result:
            raise argparse.ArgumentTypeError(f"{species_name} has more than one line source")
        result[species_name] = source.lower()
    return result


def add_exomol_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options for ExoMol files and for the line source of each species."""
    parser.add_argument("--exomol-dir", type=Path, default=None, metavar="DIR", help="Directory of ExoMol files with their original names. Species with a line list here use ExoMol lines, for the isotopologues present only. Files needed and missing are downloaded here, after confirmation above 1 GB. Default for downloads: --hitran-dir/exomol_lists.")
    parser.add_argument("--line-source", dest="line_sources", type=parse_line_sources, default=None, metavar="SPECIES:SOURCE,...", help="Line source per species (hitran, hitemp or exomol), for example H2O:exomol,CH4:hitemp. Needed for species with both HITEMP and ExoMol files; the rest are chosen from the files present.")
    parser.add_argument("--exomol-engine", choices=EXOMOL_ENGINES, default=EXOMOL_ENGINES[0], help="Calculator for ExoMol lines: pyexocross (the PyExoCross package of the ExoMol group, installed separately) or cpp (pyharp's compiled kernel). With pyexocross, H2O lines keep their value at the 25 cm^-1 cutoff and no MT_CKD continuum is written.")


def _resolve_line_source(args: argparse.Namespace, species_name: str) -> str:
    species = resolve_hitran_species(species_name)
    hitemp_dir = getattr(args, "hitemp_dir", None)
    exomol_dir = getattr(args, "exomol_dir", None)
    present = {
        "hitemp": hitemp_dir is not None and has_hitemp_files(hitemp_dir, species.molecule_id),
        "exomol": exomol_dir is not None and has_exomol_files(exomol_dir, species.name),
    }
    choice = (getattr(args, "line_sources", None) or {}).get(species.name)
    if choice is not None:
        if choice == "hitemp" and not present["hitemp"]:
            raise ValueError(f"--line-source {species.name}:hitemp has no files in --hitemp-dir. {hitemp_download_hint(species.name)}")
        if choice == "exomol" and species.name not in EXOMOL_ISOTOPOLOGUES:
            raise ValueError(f"ExoMol has no {species.name} lines")
        if choice == "hitran" and not species.in_hitran:
            raise ValueError(f"HITRAN has no {species.name} lines")
        return choice
    if all(present.values()):
        raise ValueError(f"{species.name} has both HITEMP and ExoMol files; choose one with --line-source")
    return next((source for source, found in present.items() if found), "hitran" if species.in_hitran else "exomol")


def validate_line_sources(args: argparse.Namespace, parser: argparse.ArgumentParser, species_names: Iterable[str]) -> None:
    """Settle the line source of every species in ``args.line_sources`` before any work starts."""
    exomol_dir = args.exomol_dir
    names = tuple(species_names)
    try:
        unused = sorted(set(args.line_sources or {}) - {resolve_hitran_species(name).name for name in names})
        if unused:
            raise ValueError(f"--line-source names species that are not computed: {', '.join(unused)}")
        sources = {resolve_hitran_species(name).name: _resolve_line_source(args, name) for name in names}
    except ValueError as exc:
        parser.error(str(exc))
    if exomol_dir is not None and "exomol" not in sources.values():
        # With one species, --exomol-dir can only be meant for it.
        only = next(iter(sources)) if len(sources) == 1 else None
        if only in EXOMOL_ISOTOPOLOGUES and only not in (args.line_sources or {}) and sources[only] == "hitran":
            sources[only] = "exomol"
        # Falling back to HITRAN here would hide a wrong path.
        elif not any(has_exomol_files(exomol_dir, name) for name in EXOMOL_ISOTOPOLOGUES):
            parser.error(
                f"--exomol-dir {exomol_dir} contains no ExoMol line list; "
                "name the species to download with --line-source, for example H2O:exomol"
            )
    args.hitran_by_default = [name for name in sources if sources[name] == "hitran" and name not in (args.line_sources or {})]
    args.line_sources = sources or None
    if exomol_dir is None and "exomol" in sources.values():
        args.exomol_dir = Path(args.hitran_dir) / "exomol_lists"


def validate_hitemp_files(args: argparse.Namespace, parser: argparse.ArgumentParser, wn_ranges: Iterable[tuple[float, float]]) -> None:
    """Report HITEMP files that are missing for the sources ``validate_line_sources`` settled."""
    if args.hitemp_dir is None:
        return
    sources = args.line_sources or {}
    # Species fall back to HITRAN when they have no HITEMP files, so a wrong path would do so silently.
    if not any(HITEMP_FILE_PATTERN.match(path.name) for path in Path(args.hitemp_dir).rglob("*")):
        hints = [hitemp_download_hint(name) for name in sources if name in HITEMP_MOLECULES]
        parser.error(" ".join([f"--hitemp-dir {args.hitemp_dir} contains no HITEMP files.", *hints]))
    for name in args.hitran_by_default:
        if name in HITEMP_MOLECULES:
            print(f"{name}: no HITEMP files in {args.hitemp_dir}; using HITRAN lines. {hitemp_download_hint(name)}")
    if sources.get("H2O") == "hitemp":
        ranges = [(lower - LINE_WING_CM1, upper + LINE_WING_CM1) for lower, upper in wn_ranges]
        missing = missing_h2o_files(args.hitemp_dir, ranges)
        if missing:
            parser.error(
                f"--hitemp-dir {args.hitemp_dir} lacks H2O files for this range: {', '.join(missing)}. "
                f"Download them from {HITEMP_URL} (needs a free HITRAN login)."
            )


def download_exomol_species(args: argparse.Namespace, parser: argparse.ArgumentParser, wn_ranges: Iterable[tuple[float, float]]) -> None:
    """Download the missing files of species that ``validate_line_sources`` gave ExoMol lines."""
    names = [name for name, source in (args.line_sources or {}).items() if source == "exomol"]
    if not names:
        return
    try:
        download_missing_exomol_files(
            args.exomol_dir, names, wn_ranges, definitions=getattr(args, "exomol_engine", None) == "pyexocross"
        )
    except RuntimeError as exc:
        parser.error(str(exc))


def line_source_options(args: argparse.Namespace, species_name: str, *, temperature_k: float) -> dict[str, object]:
    """Return the line source and engine fields for one species.

    A species uses its ``args.line_sources`` entry, else HITEMP or ExoMol when it has files in
    ``args.hitemp_dir`` or ``args.exomol_dir``, else HITRAN.
    HITEMP lines are screened at ``args.line_temperatures_k``, the temperatures of every
    state in a multi-state run so they share one table; a lone state uses its own temperature.
    """
    refresh = bool(getattr(args, "refresh_hitran", False))
    line_engine = getattr(args, "line_engine", "hapi")
    source = _resolve_line_source(args, species_name)
    if source == "hitran":
        return {"refresh_hitran": refresh, "line_engine": line_engine}
    # Tables prebuilt by the main process must not be rebuilt by every worker.
    ready = bool(getattr(args, "hitemp_tables_ready", False))
    options = {"line_engine": line_engine, "line_source": source, "refresh_hitran": refresh and not ready}
    if source == "exomol":
        # HAPI cannot read ExoMol lines. Many weak lines can add up, so none are dropped.
        engine = "cpp" if line_engine == "hapi" else line_engine
        return {
            **options, "line_engine": engine, "exomol_dir": Path(args.exomol_dir), "min_line_strength": 0.0,
            "exomol_engine": getattr(args, "exomol_engine", EXOMOL_ENGINES[0]),
        }
    return {
        **options,
        "hitemp_dir": Path(args.hitemp_dir),
        "hitemp_temperatures_k": getattr(args, "line_temperatures_k", None) or (temperature_k,),
    }


def uses_local_line_files(args: argparse.Namespace) -> bool:
    return getattr(args, "hitemp_dir", None) is not None or getattr(args, "exomol_dir", None) is not None


def stream_exomol_species(
    args: argparse.Namespace,
    species_names: Iterable[str],
    *,
    broadening_composition: dict[str, float] | None,
    wn_ranges: list[tuple[float, float]],
    states: list[tuple[float, float]],
) -> dict[str, list[list[StreamedLineProvider]]]:
    """Compute the species with ExoMol lines for all (K, Pa) states at once.

    Returns the providers by species, then range, then state.
    """
    bands = [build_band_from_range(wn_range, float(args.resolution)) for wn_range in wn_ranges]
    providers = {}
    for species_name in species_names:
        options = line_source_options(args, species_name, temperature_k=states[0][0])
        if options.get("line_source") != "exomol":
            continue
        config = _build_species_config(
            species_name=species_name, band=bands[0], hitran_dir=args.hitran_dir,
            broadening_composition=broadening_composition, **options,
        )
        providers[species_name] = stream_exomol_lines(config, bands, states)
    return providers


def prepare_mixture_local_tables(args: argparse.Namespace, wn_ranges: list[tuple[float, float]]) -> None:
    """Build the HITEMP and ExoMol tables once, before parallel workers reuse them."""
    if not uses_local_line_files(args):
        return
    composition = parse_composition(args.composition)
    for wn_range in wn_ranges:
        band = build_band_from_range(wn_range, float(args.resolution))
        for species_name, _ in line_supported_species(composition):
            options = line_source_options(args, species_name, temperature_k=args.line_temperatures_k[0])
            if "line_source" not in options:
                continue
            if species_name in getattr(args, "line_providers", {}) and not getattr(args, "draw_lines", False):
                continue
            config = _build_species_config(species_name=species_name, band=band, hitran_dir=args.hitran_dir, **options)
            if config.line_source == "exomol":
                report_exomol_table_size(config, band)
            line_db = download_hitran_lines(config, band)
            print(f"{species_name} lines: {config.line_source.upper()} table {line_db.cache_dir}")


def with_local_lines(
    args: argparse.Namespace, wn_ranges: list[tuple[float, float]], state_pairs: list[tuple[float, float]], *, draw_lines: bool = False
) -> argparse.Namespace:
    """Read the local line files for all (K, bar) states and return the arguments that use them.

    ExoMol cross sections are computed here and HITEMP lines go into tables. ExoMol lines go into
    a table only with ``draw_lines``, for plots that mark single lines.
    Pass the result through :func:`with_state_lines` for each range and state.
    """
    if not uses_local_line_files(args):
        return args
    args = argparse.Namespace(**vars(args))
    args.draw_lines = draw_lines
    args.line_temperatures_k = tuple(temperature_k for temperature_k, _ in state_pairs)
    composition = parse_composition(args.composition)
    args.line_providers = stream_exomol_species(
        args, [name for name, _ in line_supported_species(composition)],
        broadening_composition=parse_broadening_composition(getattr(args, "broadening_composition", None) or composition),
        wn_ranges=wn_ranges, states=[(temperature_k, pressure_bar * 1.0e5) for temperature_k, pressure_bar in state_pairs],
    )
    prepare_mixture_local_tables(args, wn_ranges)
    args.hitemp_tables_ready = True
    return args


def with_state_lines(args: argparse.Namespace, *, range_index: int, state_index: int) -> argparse.Namespace:
    """Return a copy of the arguments with the ExoMol lines of one range and state only."""
    args = argparse.Namespace(**vars(args))
    args.line_providers = {name: items[range_index][state_index] for name, items in getattr(args, "line_providers", {}).items()}
    return args


def prepare_line_sources(
    args: argparse.Namespace, parser: argparse.ArgumentParser, species_names: Iterable[str], wn_ranges: Iterable[tuple[float, float]]
) -> None:
    """Settle the line source of every species and make sure its local files are there."""
    wn_ranges = list(wn_ranges)
    validate_line_sources(args, parser, species_names)
    validate_hitemp_files(args, parser, wn_ranges)
    if getattr(args, "exomol_engine", None) == "pyexocross" and any(
        line_source_options(args, name, temperature_k=296.0).get("line_source") == "exomol" for name in species_names
    ):
        try:
            import_pyexocross()  # fail before a long download
        except RuntimeError as exc:
            parser.error(str(exc))
    download_exomol_species(args, parser, wn_ranges)


def composition_line_species(composition: str) -> list[str]:
    return [name for name, _ in line_supported_species(parse_composition(composition))]


def _find_binary_pairs(composition: dict[str, float]) -> tuple[tuple[str, str, str, str], ...]:
    species_set = set(composition)
    pairs: list[tuple[str, str, str, str]] = []
    for metadata in supported_hitran_cia_pairs():
        first, second = metadata.pair.split("-")
        if first == second:
            continue
        if first in species_set and second in species_set:
            pairs.append((metadata.pair, metadata.filename, first, second))
    return tuple(pairs)


def line_supported_species(composition: dict[str, float]) -> tuple[tuple[str, float], ...]:
    supported = set(supported_hitran_species_names())
    return tuple((name, composition[name]) for name in composition if name in supported)


def compute_mixture_overview_products(args: argparse.Namespace, *, wn_range: tuple[float, float]) -> MixtureOverviewProducts:
    if args.path_length_km <= 0.0:
        raise ValueError("path-length-km must be positive")
    composition = parse_composition(args.composition)
    broadening_composition = parse_broadening_composition(
        getattr(args, "broadening_composition", None) or composition
    )
    band = build_band_from_range(wn_range, float(args.resolution))
    grid = band.grid()
    temperature_k = float(args.temperature_k)
    pressure_pa = float(args.pressure_bar) * 1.0e5
    number_density_cm3 = number_density_cm3_from_pressure_temperature(pressure_pa=pressure_pa, temperature_k=temperature_k)

    species_terms: list[MixtureSpeciesTerm] = []
    line_total = np.zeros(grid.shape, dtype=np.float64)
    secondary_total = np.zeros(grid.shape, dtype=np.float64)
    manifest_sources: list[dict[str, object]] = []

    for species_name, mole_fraction in line_supported_species(composition):
        config = _build_species_config(
            species_name=species_name,
            band=band,
            hitran_dir=args.hitran_dir,
            broadening_composition=broadening_composition,
            **line_source_options(args, species_name, temperature_k=temperature_k),
        )
        line_provider = getattr(args, "line_providers", {}).get(species_name)
        if line_provider is None or getattr(args, "draw_lines", False):
            line_db = download_hitran_lines(config, band)
            line_provider = line_provider or build_line_provider(config, line_db)
            line_list = load_hitran_line_list(config, band, line_db)
            table_name = line_db.table_name
            line_wavenumber, line_strength = line_list.wavenumber_cm1, line_list.line_intensity
        else:  # streamed lines are not kept
            table_name = line_provider.table_name
            line_wavenumber = line_strength = np.empty(0)
        print(f"{species_name} lines: {config.line_source.upper()} ({table_name})")
        print(f"{species_name} broadening: {line_provider.broadening_summary()}")
        sigma_line = np.asarray(
            line_provider.cross_section_cm2_molecule(
                wavenumber_grid_cm1=grid,
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
            ),
            dtype=np.float64,
        )
        species_terms.append(
            MixtureSpeciesTerm(
                species_name=species_name,
                mole_fraction=mole_fraction,
                table_name=table_name,
                sigma_line_cm2_molecule=sigma_line,
                line_list_wavenumber_cm1=np.asarray(line_wavenumber, dtype=np.float64),
                line_list_strength=np.asarray(line_strength, dtype=np.float64),
            )
        )
        line_total += mole_fraction * sigma_line
        manifest_sources.append(
            {
                "kind": "line",
                "species": species_name,
                "mole_fraction": mole_fraction,
                "table_name": table_name,
            }
        )

    secondary_sources: list[MixtureSecondarySource] = []

    h2o_lines = getattr(args, "line_providers", {}).get("H2O")
    if "H2O" in composition and getattr(h2o_lines, "fits_mt_ckd", True):
        h2o_fraction = composition["H2O"]
        foreign_vmr = max(0.0, 1.0 - float(h2o_fraction))
        # MT_CKD returns an H2O absorption coefficient per water molecule, so
        # convert it to the mixture-mean cross section carried by this workflow.
        # Compute self and foreign components once and store them to avoid re-opening
        # the MT_CKD coefficient file later (e.g. in xsection dump output).
        sigma_self, sigma_foreign = compute_mt_ckd_h2o_continuum_components(
            wavenumber_grid_cm1=grid,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
        )
        sigma_continuum = np.asarray(
            float(h2o_fraction) * sigma_self + float(foreign_vmr) * sigma_foreign,
            dtype=np.float64,
        )
        weighted_sigma_continuum = h2o_fraction * sigma_continuum
        secondary_total += weighted_sigma_continuum
        secondary_sources.append(
            MixtureSecondarySource(
                kind="continuum",
                label="H2O continuum (MT_CKD)",
                weight=h2o_fraction,
                source_name="MT_CKD_H2O",
                sigma_cm2_molecule=weighted_sigma_continuum,
                continuum_components=(sigma_self, sigma_foreign),
            )
        )
        manifest_sources.append(
            {
                "kind": "continuum",
                "species": "H2O",
                "mole_fraction": h2o_fraction,
                "source_name": "MT_CKD_H2O",
            }
        )

    for species_name, mole_fraction in composition.items():
        if species_name not in set(supported_hitran_species_names()):
            continue
        species = resolve_hitran_species(species_name)
        cia_filename = species.cia_filename
        if cia_filename is None or species_name == "H2O":
            continue
        cia_dataset = load_cia_dataset(
            cache_dir=args.hitran_dir,
            filename=cia_filename,
            pair=species.cia_pair,
            refresh=bool(args.refresh_cia),
        )
        binary = cia_dataset.interpolate_to_grid(temperature_k, grid)
        sigma_secondary = np.asarray(binary, dtype=np.float64) * (mole_fraction ** 2) * number_density_cm3
        secondary_total += sigma_secondary
        secondary_sources.append(
            MixtureSecondarySource(
                kind="self_cia",
                label=species.cia_pair,
                weight=mole_fraction ** 2,
                source_name=str(cia_dataset.source_path),
                sigma_cm2_molecule=sigma_secondary,
            )
        )
        manifest_sources.append(
            {
                "kind": "self_cia",
                "pair": species.cia_pair,
                "weight": mole_fraction ** 2,
                "source_name": str(cia_dataset.source_path),
            }
        )

    for pair_name, filename, first, second in _find_binary_pairs(composition):
        cia_dataset = load_cia_dataset(
            cache_dir=args.hitran_dir,
            filename=filename,
            pair=pair_name,
            refresh=bool(args.refresh_cia),
        )
        binary = cia_dataset.interpolate_to_grid(temperature_k, grid)
        pair_weight = composition[first] * composition[second]
        sigma_secondary = np.asarray(binary, dtype=np.float64) * pair_weight * number_density_cm3
        secondary_total += sigma_secondary
        secondary_sources.append(
            MixtureSecondarySource(
                kind="binary_cia",
                label=pair_name,
                weight=pair_weight,
                source_name=str(cia_dataset.source_path),
                sigma_cm2_molecule=sigma_secondary,
            )
        )
        manifest_sources.append(
            {
                "kind": "binary_cia",
                "pair": pair_name,
                "weight": pair_weight,
                "source_name": str(cia_dataset.source_path),
            }
        )

    kappa_line_cm1 = line_total * number_density_cm3
    kappa_secondary_cm1 = secondary_total * number_density_cm3
    spectrum = AbsorptionSpectrum(
        species_name=str(args.composition),
        wavenumber_cm1=np.asarray(grid, dtype=np.float64),
        sigma_line_cm2_molecule=np.asarray(line_total, dtype=np.float64),
        sigma_cia_cm2_molecule=np.asarray(secondary_total, dtype=np.float64),
        sigma_total_cm2_molecule=np.asarray(line_total + secondary_total, dtype=np.float64),
        kappa_line_cm1=np.asarray(kappa_line_cm1, dtype=np.float64),
        kappa_cia_cm1=np.asarray(kappa_secondary_cm1, dtype=np.float64),
        kappa_total_cm1=np.asarray(kappa_line_cm1 + kappa_secondary_cm1, dtype=np.float64),
        attenuation_line_m1=np.asarray(kappa_line_cm1 * 100.0, dtype=np.float64),
        attenuation_cia_m1=np.asarray(kappa_secondary_cm1 * 100.0, dtype=np.float64),
        attenuation_total_m1=np.asarray((kappa_line_cm1 + kappa_secondary_cm1) * 100.0, dtype=np.float64),
        temperature_k=temperature_k,
        pressure_pa=pressure_pa,
        number_density_cm3=number_density_cm3,
    )
    transmittance = compute_transmittance_spectrum(
        spectrum=spectrum,
        path_length_m=float(args.path_length_km) * 1000.0,
    )
    return MixtureOverviewProducts(
        band=band,
        composition=composition,
        species_terms=tuple(species_terms),
        secondary_sources=tuple(secondary_sources),
        spectrum=spectrum,
        transmittance=transmittance,
        manifest_sources=tuple(manifest_sources),
    )


def _plot_mixture_line_panel(ax, species_terms: tuple[MixtureSpeciesTerm, ...], *, xlim: tuple[float, float], min_line_strength: float = 1.0e-27) -> None:
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 1.0, max(len(species_terms), 1)))
    any_lines = False
    for color, term in zip(colors, species_terms):
        mask = (
            (term.line_list_wavenumber_cm1 >= xlim[0])
            & (term.line_list_wavenumber_cm1 <= xlim[1])
            & (term.line_list_strength >= float(min_line_strength))
        )
        wavenumber = term.line_list_wavenumber_cm1[mask]
        strength = term.line_list_strength[mask]
        if wavenumber.size == 0:
            continue
        any_lines = True
        ax.vlines(wavenumber, float(min_line_strength), strength, color=color, alpha=0.1, linewidth=0.35)
        ax.scatter(wavenumber, strength, s=4.0, color=color, alpha=0.65, linewidths=0.0, label=term.species_name)
    if not any_lines:
        ax.text(0.5, 0.5, "No line strengths above the minimum threshold in range.", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel("Line strength", fontsize=9)
        _style_shared_axis(ax, xlim=xlim)
        return
    ax.set_yscale("log")
    ax.set_ylabel("Line strength\n[cm$^{-1}$/ (molecule cm$^{-2}$)]", fontsize=9)
    ax.set_title("Molecular line positions and strengths", fontsize=10, loc="left")
    _style_shared_axis(ax, xlim=xlim)
    ax.legend(loc="upper right", fontsize=8, ncol=2)


def _plot_source_cross_section_panel(ax, products: MixtureOverviewProducts, *, xlim: tuple[float, float]) -> None:
    color_values = plt.get_cmap("tab20")(np.linspace(0.0, 1.0, max(len(products.species_terms) + len(products.secondary_sources), 1)))
    color_index = 0
    series: list[np.ndarray] = [products.spectrum.sigma_total_cm2_molecule]
    for term in products.species_terms:
        weighted_sigma = term.mole_fraction * term.sigma_line_cm2_molecule
        series.append(weighted_sigma)
        ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(weighted_sigma), color=color_values[color_index], linewidth=1.0, label=f"{term.species_name} line")
        color_index += 1
    for source in products.secondary_sources:
        series.append(source.sigma_cm2_molecule)
        ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(source.sigma_cm2_molecule), color=color_values[color_index], linewidth=1.0, label=source.label)
        color_index += 1
    ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(products.spectrum.sigma_total_cm2_molecule), color="black", linewidth=1.5, label="Total")
    if not _apply_positive_log_scale(ax, series):
        ax.text(0.5, 0.5, "No positive cross-section values.", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Cross section\n[cm$^2$ / molecule]", fontsize=9)
    ax.set_title("Absorption cross section", fontsize=10, loc="left")
    _style_shared_axis(ax, xlim=xlim)
    _add_legend_if_needed(ax)


def _plot_source_attenuation_panel(ax, products: MixtureOverviewProducts, *, xlim: tuple[float, float]) -> None:
    color_values = plt.get_cmap("tab20")(np.linspace(0.0, 1.0, max(len(products.species_terms) + len(products.secondary_sources), 1)))
    color_index = 0
    series: list[np.ndarray] = [products.spectrum.attenuation_total_m1]
    factor = products.spectrum.number_density_cm3 * 100.0
    for term in products.species_terms:
        attenuation = term.mole_fraction * term.sigma_line_cm2_molecule * factor
        series.append(attenuation)
        ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(attenuation), color=color_values[color_index], linewidth=1.0, label=f"{term.species_name} line")
        color_index += 1
    for source in products.secondary_sources:
        attenuation = source.sigma_cm2_molecule * factor
        series.append(attenuation)
        ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(attenuation), color=color_values[color_index], linewidth=1.0, label=source.label)
        color_index += 1
    ax.plot(products.spectrum.wavenumber_cm1, _mask_nonpositive(products.spectrum.attenuation_total_m1), color="black", linewidth=1.5, label="Total")
    if not _apply_positive_log_scale(ax, series):
        ax.text(0.5, 0.5, "No positive attenuation values.", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Attenuation\n[1 / m]", fontsize=9)
    ax.set_title("Attenuation coefficient", fontsize=10, loc="left")
    _style_shared_axis(ax, xlim=xlim)
    _add_legend_if_needed(ax)


def _render_mixture_overview(fig, axes_flat, *, products: MixtureOverviewProducts) -> None:
    band = products.band
    xlim = (band.wavenumber_min_cm1, band.wavenumber_max_cm1)
    fig.subplots_adjust(
        left=1.0 / 8.5,
        right=1.0 - 1.0 / 8.5,
        bottom=1.0 / 11.0,
        top=1.0 - 1.2 / 11.0,
        hspace=0.5,
    )
    comp_text = ", ".join(f"{name}:{value:.3f}" for name, value in products.composition.items())
    fig.text(
        1.0 / 8.5,
        1.0 - 0.32 / 11.0,
        (
            f"Atmosphere overview | {comp_text}\n"
            f"{band.wavenumber_min_cm1:.3f}-{band.wavenumber_max_cm1:.3f} cm$^{{-1}}$ | "
            f"T={products.spectrum.temperature_k:.1f} K | p={products.spectrum.pressure_pa / 1.0e5:.3f} bar | "
            f"L={products.transmittance.path_length_m / 1000.0:.3f} km"
        ),
        ha="left",
        va="center",
        fontsize=11,
    )
    _plot_mixture_line_panel(axes_flat[0], products.species_terms, xlim=xlim)
    _plot_source_cross_section_panel(axes_flat[1], products, xlim=xlim)
    _plot_source_attenuation_panel(axes_flat[2], products, xlim=xlim)
    _plot_transmittance_panel(axes_flat[3], products.transmittance, xlim=xlim, show_components=False, component_label="Secondary")
    for ax in axes_flat:
        ax.set_xlabel("Wavenumber [cm$^{-1}$]", fontsize=10)


def run_atm_attenuation(args: argparse.Namespace, *, wn_range: tuple[float, float]) -> None:
    products = compute_mixture_overview_products(args, wn_range=wn_range)
    figure_path = args.figure
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    xlim = (products.band.wavenumber_min_cm1, products.band.wavenumber_max_cm1)
    _plot_source_attenuation_panel(ax, products, xlim=xlim)
    ax.set_xlabel("Wavenumber [cm$^{-1}$]", fontsize=10)
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)
    print(f"Atmosphere attenuation figure: {figure_path}")
    print(f"Composition: {args.composition}")
    print(f"Grid points: {products.spectrum.wavenumber_cm1.size}")


def run_atm_transmission(args: argparse.Namespace, *, wn_range: tuple[float, float]) -> None:
    products = compute_mixture_overview_products(args, wn_range=wn_range)
    figure_path = args.figure
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    xlim = (products.band.wavenumber_min_cm1, products.band.wavenumber_max_cm1)
    _plot_transmittance_panel(ax, products.transmittance, xlim=xlim, show_components=False, component_label="Secondary")
    ax.set_xlabel("Wavenumber [cm$^{-1}$]", fontsize=10)
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)
    print(f"Atmosphere transmission figure: {figure_path}")
    print(f"Composition: {args.composition}")
    print(f"Grid points: {products.spectrum.wavenumber_cm1.size}")


def _page_manifest(products: MixtureOverviewProducts) -> dict[str, object]:
    return {
        "wavenumber_min_cm1": products.band.wavenumber_min_cm1,
        "wavenumber_max_cm1": products.band.wavenumber_max_cm1,
        "resolution_cm1": products.band.resolution_cm1,
        "grid_points": int(products.spectrum.wavenumber_cm1.size),
        "temperature_k": float(products.spectrum.temperature_k),
        "pressure_bar": float(products.spectrum.pressure_pa) / 1.0e5,
        "line_species": [term.species_name for term in products.species_terms],
        "opacity_sources": list(products.manifest_sources),
    }


def _state_pairs(args: argparse.Namespace) -> list[tuple[float, float]]:
    temperatures = _selected_temperatures(args)
    pressures = _selected_pressure_bars(args)
    if len(temperatures) != len(pressures):
        raise ValueError("temperature_k and pressure_bar must have the same number of values")
    return list(zip(temperatures, pressures, strict=True))


def build_atm_overview_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a 4-row atmospheric opacity overview PDF for a gas mixture.")
    parser.add_argument("--hitran-dir", type=Path, default=default_hitran_dir())
    parser.add_argument("--composition", required=True)
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--pressure-bar", type=float, default=1.0)
    parser.add_argument("--path-length-km", type=float, default=1.0)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--wn-range", dest="wn_ranges", action="append", type=parse_wn_range, required=True)
    parser.add_argument("--broadening-composition", default=None)
    parser.add_argument("--refresh-hitran", action="store_true")
    parser.add_argument("--refresh-cia", action="store_true")
    parser.add_argument("--hitemp-dir", type=Path, default=None)
    parser.add_argument("--line-engine", choices=LINE_ENGINES, default="hapi")
    add_exomol_arguments(parser)
    parser.add_argument("--figure", type=Path, default=Path("output/atm_overview.pdf"))
    parser.add_argument("--manifest", type=Path, default=None)
    return parser


def main_atm_overview() -> None:
    parser = build_atm_overview_parser()
    args = parser.parse_args()
    prepare_line_sources(args, parser, composition_line_species(args.composition), args.wn_ranges)
    run_atm_overview(args)


def run_atm_overview(args: argparse.Namespace) -> None:
    figure_path = args.figure
    manifest_path = args.manifest or figure_path.with_suffix(".manifest.json")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    wn_ranges = list(args.wn_ranges)
    state_pairs = _state_pairs(args)
    args = with_local_lines(args, wn_ranges, state_pairs, draw_lines=True)
    tasks: list[tuple[argparse.Namespace, tuple[float, float]]] = []
    page_metadata: list[tuple[float, float, tuple[float, float]]] = []
    for state_index, (temperature_k, pressure_bar) in enumerate(state_pairs):
        for range_index, wn_range in enumerate(wn_ranges):
            state_args = with_state_lines(args, range_index=range_index, state_index=state_index)
            state_args.temperature_k = float(temperature_k)
            state_args.pressure_bar = float(pressure_bar)
            tasks.append((state_args, wn_range))
            page_metadata.append((float(temperature_k), float(pressure_bar), wn_range))
    pages: list[dict[str, object]] = []
    with PdfPages(figure_path) as pdf:
        for (temperature_k, pressure_bar, wn_range), products in zip(
            page_metadata,
            _parallel_mixture_overview_products(tasks),
            strict=True,
        ):
            fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(8.5, 11.0), squeeze=False)
            _render_mixture_overview(fig, axes[:, 0], products=products)
            pdf.savefig(fig)
            plt.close(fig)
            pages.append(_page_manifest(products))
            print(f"Added page: T={temperature_k:.1f} K | p={pressure_bar:.3f} bar | {wn_range[0]:.3f}-{wn_range[1]:.3f} cm^-1")

    manifest = {
        "composition_input": str(args.composition),
        "composition_normalized": parse_composition(args.composition),
        "temperature_k": _selected_temperatures(args),
        "pressure_bar": _selected_pressure_bars(args),
        "path_length_km": float(args.path_length_km),
        "figure_path": str(figure_path),
        "manifest_path": str(manifest_path),
        "pages": pages,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(f"Atmosphere overview figure: {figure_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Pages: {len(pages)}")


def _compute_mixture_overview_product_task(task: tuple[argparse.Namespace, tuple[float, float]]) -> MixtureOverviewProducts:
    args, wn_range = task
    return compute_mixture_overview_products(args, wn_range=wn_range)


def _parallel_mixture_overview_products(
    tasks: list[tuple[argparse.Namespace, tuple[float, float]]],
) -> Iterator[MixtureOverviewProducts]:
    if len(tasks) <= 1:
        for task in tasks:
            yield _compute_mixture_overview_product_task(task)
        return
    max_workers = min(len(tasks), os.cpu_count() or 1)
    ctx = process_pool_context()
    try:
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
            yield from executor.map(_compute_mixture_overview_product_task, tasks)
    except PermissionError:
        yield from _parallel_mixture_overview_products_via_subprocess(tasks, max_workers=max_workers)


def _subprocess_worker_entry(task_pickle_path: str, result_pickle_path: str, worker_name: str) -> None:
    with Path(task_pickle_path).open("rb") as handle:
        task = pickle.load(handle)
    worker = globals()[worker_name]
    result = worker(task)
    with Path(result_pickle_path).open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _run_task_via_subprocess(task: tuple[argparse.Namespace, tuple[float, float]]) -> MixtureOverviewProducts:
    code = (
        "from pyharp.spectra.atm_overview import _subprocess_worker_entry; "
        "import sys; "
        "_subprocess_worker_entry(sys.argv[1], sys.argv[2], sys.argv[3])"
    )
    with tempfile.TemporaryDirectory(prefix="pyharp_overview_task_") as tmpdir:
        task_path = Path(tmpdir) / "task.pkl"
        result_path = Path(tmpdir) / "result.pkl"
        with task_path.open("wb") as handle:
            pickle.dump(task, handle, protocol=pickle.HIGHEST_PROTOCOL)
        subprocess.run(
            [sys.executable, "-c", code, str(task_path), str(result_path), "_compute_mixture_overview_product_task"],
            check=True,
        )
        with result_path.open("rb") as handle:
            return pickle.load(handle)


def _parallel_mixture_overview_products_via_subprocess(
    tasks: list[tuple[argparse.Namespace, tuple[float, float]]],
    *,
    max_workers: int,
) -> Iterator[MixtureOverviewProducts]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        yield from executor.map(_run_task_via_subprocess, tasks)
