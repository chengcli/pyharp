"""Unified plotting command for spectroscopy diagnostics."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from textwrap import dedent

from . import atm_overview, hitran_cia_plot, hitran_molecule_plot
from .config import resolve_hitran_species
from .utils import _format_value, default_hitran_dir, default_output_path, parse_wn_range, process_pool_context
from .hitran_molecule_plot import _SplitSpeciesAction
from .hitran_molecule_utils import selected_pressure_bars as _selected_pressure_bars
from .hitran_molecule_utils import selected_temperatures as _selected_temperatures
from .utils import HelpFormatter as _HelpFormatter
from .utils import parse_float_list as _parse_float_list


def _add_state_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temperature-k", type=_parse_float_list, default=[300.0], metavar="K[,K...]", help="Gas temperature in kelvin. Use a comma-separated list paired one-to-one with --pressure-bar.")
    parser.add_argument("--pressure-bar", type=_parse_float_list, default=[1.0], metavar="BAR[,BAR...]", help="Gas pressure in bar. Use a comma-separated list paired one-to-one with --temperature-k.")


def _add_common_arguments(parser: argparse.ArgumentParser, *, allow_multiple_ranges: bool = False) -> None:
    parser.add_argument("--hitran-dir", type=Path, default=default_hitran_dir(), metavar="DIR", help="Directory for downloaded HITRAN line and CIA data.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), metavar="DIR", help="Directory for auto-generated figure output paths.")
    parser.add_argument("--resolution", type=float, default=1.0, metavar="CM^-1", help="Wavenumber grid spacing in cm^-1.")
    parser.add_argument(
        "--broadening-composition",
        default=None,
        metavar="BROADENER:FRACTION,...",
        help="Line-broadening gas composition for molecular line calculations, for example air:0.8,self:0.2 or H2:0.85,He:0.15.",
    )
    if allow_multiple_ranges:
        parser.add_argument(
            "--wn-range",
            dest="wn_ranges",
            action="append",
            type=parse_wn_range,
            metavar="MIN,MAX",
            help="Wavenumber range in cm^-1. Repeat for multi-page overview PDFs.",
        )
    else:
        parser.add_argument(
            "--wn-range",
            type=parse_wn_range,
            default=None,
            metavar="MIN,MAX",
            help="Wavenumber range in cm^-1. CIA plots default to 20,10000; molecular and mixture plots default to 20,2500.",
        )


def _add_cache_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--refresh-hitran", action="store_true", help="Re-download HITRAN line tables even if cached.")
    parser.add_argument("--refresh-cia", action="store_true", help="Re-download HITRAN CIA files even if cached.")


def _add_selector_arguments(parser: argparse.ArgumentParser, *, include_composition: bool = False) -> None:
    parser.add_argument("--pair", default=None, metavar="PAIR", help="CIA pair target, for example H2-H2 or H2-He.")
    parser.add_argument("--species", default=None, metavar="NAME", help="Molecular target, for example H2O, CO2, CH4, H2, or N2.")
    if include_composition:
        parser.add_argument("--composition", default=None, metavar="SPECIES:FRACTION,...", help="Gas mixture target, for example H2O:0.1,H2:0.9.")


def _validate_single_selector(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    selectors = [bool(getattr(args, "pair", None)), bool(getattr(args, "species", None)), bool(getattr(args, "composition", None))]
    if sum(selectors) > 1:
        parser.error("choose only one of --pair, --species, or --composition")


def _validate_state_grid(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    temperatures = _selected_temperatures(args)
    pressures = _selected_pressure_bars(args)
    if len(temperatures) != len(pressures):
        parser.error("--temperature-k and --pressure-bar must have the same number of values")


def _combined_range(wn_ranges: list[tuple[float, float]]) -> tuple[float, float]:
    return min(wn_min for wn_min, _ in wn_ranges), max(wn_max for _, wn_max in wn_ranges)


def _default_figure(
    *,
    target_name: object,
    plot_type: str,
    temperature_k: float,
    pressure_bar: float,
    wn_range: tuple[float, float],
    output_dir: Path = Path("output"),
    suffix: str = ".png",
) -> Path:
    return default_output_path(
        target_name=target_name,
        plot_type=plot_type,
        temperature_k=temperature_k,
        pressure_bar=pressure_bar,
        wn_range=wn_range,
        suffix=suffix,
        output_dir=output_dir,
    )


def _state_output_suffix(temperature_k: float, pressure_bar: float) -> str:
    return f"_{_format_value(temperature_k, 'K')}_{_format_value(pressure_bar, 'bar')}"


def _stateful_output_path(
    output_path: Path | None,
    *,
    num_states: int,
    temperature_k: float,
    pressure_bar: float,
    default_path: Path,
) -> Path:
    if output_path is None:
        return default_path
    if num_states <= 1:
        return output_path
    suffix = output_path.suffix or default_path.suffix
    return output_path.with_name(f"{output_path.stem}{_state_output_suffix(temperature_k, pressure_bar)}{suffix}")


def _args_for_state(args: argparse.Namespace, *, temperature_k: float, pressure_bar: float) -> argparse.Namespace:
    scoped = argparse.Namespace(**vars(args))
    scoped.temperature_k = float(temperature_k)
    scoped.pressure_bar = float(pressure_bar)
    return scoped


def _overview_state_token(*, temperatures: list[float], pressures: list[float]) -> tuple[float | str, float | str]:
    if len(temperatures) == 1 and len(pressures) == 1:
        return temperatures[0], pressures[0]
    return (
        f"{_format_value(min(temperatures))}_{_format_value(max(temperatures))}",
        f"{_format_value(min(pressures))}_{_format_value(max(pressures))}",
    )


def _as_cia_args(args: argparse.Namespace, *, default_pair: str, plot_type: str) -> argparse.Namespace:
    wn_range = args.wn_range or (20.0, 10000.0)
    pressure_bar = getattr(args, "pressure_bar", 1.0)
    pair = args.pair or default_pair
    refresh_cia = getattr(args, "refresh_cia", getattr(args, "refresh", False))
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        cia_dir=getattr(args, "cia_dir", None),
        cia_model=getattr(args, "cia_model", "auto"),
        h2_state=getattr(args, "h2_state", "eq"),
        filename=getattr(args, "filename", None),
        pair=pair,
        temperature_k=args.temperature_k,
        wn_range=wn_range,
        resolution=args.resolution,
        refresh=refresh_cia,
        refresh_cia=refresh_cia,
        pressure_bar=pressure_bar,
        path_length_km=getattr(args, "path_length_km", 1.0),
        figure=args.figure
        or _default_figure(
            target_name=pair,
            plot_type=plot_type,
            temperature_k=args.temperature_k,
            pressure_bar=pressure_bar,
            wn_range=wn_range,
            output_dir=args.output_dir,
        ),
    )


def _as_molecule_args(args: argparse.Namespace, *, plot_type: str) -> argparse.Namespace:
    species = args.species or "H2O"
    wn_range = args.wn_range or (20.0, 2500.0)
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        species=species,
        temperature_k=args.temperature_k,
        pressure_bar=args.pressure_bar,
        wn_range=wn_range,
        resolution=args.resolution,
        refresh_hitran=args.refresh_hitran,
        cia_filename=getattr(args, "cia_filename", None),
        cia_pair=getattr(args, "cia_pair", None),
        refresh_cia=args.refresh_cia,
        broadening_composition=getattr(args, "broadening_composition", None),
        path_length_km=getattr(args, "path_length_km", 1.0),
        figure=args.figure
        or _default_figure(
            target_name=species,
            plot_type=plot_type,
            temperature_k=args.temperature_k,
            pressure_bar=args.pressure_bar,
            wn_range=wn_range,
            output_dir=args.output_dir,
        ),
    )


def _as_molecule_overview_args(args: argparse.Namespace, *, species: str, wn_range: tuple[float, float]) -> argparse.Namespace:
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        species=species,
        temperature_k=args.temperature_k,
        pressure_bar=args.pressure_bar,
        wn_range=wn_range,
        resolution=args.resolution,
        refresh_hitran=args.refresh_hitran,
        cia_filename=getattr(args, "cia_filename", None),
        cia_pair=getattr(args, "cia_pair", None),
        refresh_cia=args.refresh_cia,
        broadening_composition=getattr(args, "broadening_composition", None),
        path_length_km=args.path_length_km,
        figure=args.figure
        or _default_figure(
            target_name=species,
            plot_type="overview",
            temperature_k=args.temperature_k,
            pressure_bar=args.pressure_bar,
            wn_range=wn_range,
            output_dir=args.output_dir,
            suffix=".pdf",
        ),
    )


def _as_molecule_overview_batch_args(args: argparse.Namespace, *, species: list[str], wn_ranges: list[tuple[float, float]]) -> argparse.Namespace:
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        species=species,
        temperature_k=args.temperature_k,
        pressure_bar=args.pressure_bar,
        resolution=args.resolution,
        path_length_km=args.path_length_km,
        wn_ranges=wn_ranges,
        refresh_hitran=args.refresh_hitran,
        refresh_cia=args.refresh_cia,
        broadening_composition=getattr(args, "broadening_composition", None),
        figure=args.figure
        or _default_figure(
            target_name="_".join(species),
            plot_type="overview",
            temperature_k=args.temperature_k,
            pressure_bar=args.pressure_bar,
            wn_range=_combined_range(wn_ranges),
            output_dir=args.output_dir,
            suffix=".pdf",
        ),
    )


_LINE_SOURCE_FIELDS = ("hitemp_dir", "exomol_dir", "line_sources", "exomol_engine", "line_temperatures_k", "line_providers", "hitemp_tables_ready")


def _line_source_fields(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in _LINE_SOURCE_FIELDS if hasattr(args, name)}


def _add_line_source_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("line sources for --composition")
    group.add_argument("--hitemp-dir", type=Path, default=None, metavar="DIR", help="Directory of downloaded HITEMP files. Species found there use HITEMP lines.")
    atm_overview.add_exomol_arguments(group)


def _prepare_plot_line_sources(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Settle the line sources of a mixture; single species are plotted from HITRAN lines only."""
    if getattr(args, "composition", None):
        wn_ranges = getattr(args, "wn_ranges", None) or [getattr(args, "wn_range", None) or (20.0, 2500.0)]
        atm_overview.prepare_line_sources(args, parser, atm_overview.composition_line_species(args.composition), wn_ranges)
        return
    if any(getattr(args, name, None) for name in ("hitemp_dir", "exomol_dir", "line_sources")):
        parser.error("--hitemp-dir, --exomol-dir and --line-source need --composition")
    species = getattr(args, "species", None) or []
    for name in [species] if isinstance(species, str) else species:
        if not resolve_hitran_species(name).in_hitran:
            parser.error(
                f"HITRAN has no {name} lines, and --species plots HITRAN lines only; "
                f"use pyharp-dump, or --composition {name}:1 where the command has it"
            )


def _as_atm_overview_args(args: argparse.Namespace, *, wn_ranges: list[tuple[float, float]]) -> argparse.Namespace:
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        composition=args.composition,
        temperature_k=args.temperature_k,
        pressure_bar=args.pressure_bar,
        path_length_km=args.path_length_km,
        resolution=args.resolution,
        wn_ranges=wn_ranges,
        refresh_hitran=args.refresh_hitran,
        refresh_cia=args.refresh_cia,
        broadening_composition=getattr(args, "broadening_composition", None),
        **_line_source_fields(args),
        figure=args.figure
        or _default_figure(
            target_name=args.composition,
            plot_type="overview",
            temperature_k=args.temperature_k,
            pressure_bar=args.pressure_bar,
            wn_range=_combined_range(wn_ranges),
            output_dir=args.output_dir,
            suffix=".pdf",
        ),
        manifest=args.manifest,
    )


def _as_atm_args(args: argparse.Namespace, *, plot_type: str, wn_range: tuple[float, float]) -> argparse.Namespace:
    return argparse.Namespace(
        hitran_dir=args.hitran_dir,
        composition=args.composition,
        temperature_k=args.temperature_k,
        pressure_bar=args.pressure_bar,
        path_length_km=getattr(args, "path_length_km", 1.0),
        resolution=args.resolution,
        wn_range=wn_range,
        refresh_hitran=args.refresh_hitran,
        refresh_cia=args.refresh_cia,
        broadening_composition=getattr(args, "broadening_composition", None),
        **_line_source_fields(args),
        figure=args.figure
        or _default_figure(
            target_name=args.composition,
            plot_type=plot_type,
            temperature_k=args.temperature_k,
            pressure_bar=args.pressure_bar,
            wn_range=wn_range,
            output_dir=args.output_dir,
        ),
    )


def _parallel_plot_results(
    tasks: list[tuple[str, argparse.Namespace]],
    *,
    worker,
) -> list[None]:
    if len(tasks) <= 1:
        return [worker(task) for task in tasks]
    max_workers = min(len(tasks), os.cpu_count() or 1)
    ctx = process_pool_context()
    try:
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
            return list(executor.map(worker, tasks))
    except PermissionError:
        return _parallel_plot_results_via_subprocess(tasks, worker=worker, max_workers=max_workers)


def _subprocess_worker_entry(task_pickle_path: str, result_pickle_path: str, worker_name: str) -> None:
    with Path(task_pickle_path).open("rb") as handle:
        task = pickle.load(handle)
    worker = globals()[worker_name]
    result = worker(task)
    with Path(result_pickle_path).open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _run_task_via_subprocess(task: tuple[str, argparse.Namespace], *, worker_name: str) -> None:
    code = (
        "from pyharp.spectra.plot_cli import _subprocess_worker_entry; "
        "import sys; "
        "_subprocess_worker_entry(sys.argv[1], sys.argv[2], sys.argv[3])"
    )
    with tempfile.TemporaryDirectory(prefix="pyharp_plot_task_") as tmpdir:
        task_path = Path(tmpdir) / "task.pkl"
        result_path = Path(tmpdir) / "result.pkl"
        with task_path.open("wb") as handle:
            pickle.dump(task, handle, protocol=pickle.HIGHEST_PROTOCOL)
        subprocess.run(
            [sys.executable, "-c", code, str(task_path), str(result_path), worker_name],
            check=True,
        )
        with result_path.open("rb") as handle:
            return pickle.load(handle)


def _parallel_plot_results_via_subprocess(
    tasks: list[tuple[str, argparse.Namespace]],
    *,
    worker,
    max_workers: int,
) -> list[None]:
    worker_name = getattr(worker, "__name__", None)
    if worker_name is None or globals().get(worker_name) is not worker:
        raise ValueError("worker must be a module-level plot_cli function for subprocess fallback")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda task: _run_task_via_subprocess(task, worker_name=worker_name), tasks))


def _run_plot_task(task: tuple[str, argparse.Namespace]) -> None:
    task_kind, task_args = task
    if task_kind == "molecule_xsection":
        hitran_molecule_plot.run_xsection(task_args)
        return
    if task_kind == "molecule_attenuation":
        hitran_molecule_plot.run_attenuation(task_args)
        return
    if task_kind == "molecule_transmission":
        hitran_molecule_plot.run_transmission(task_args)
        return
    if task_kind == "molecule_overview":
        hitran_molecule_plot.run_overview(task_args)
        return
    if task_kind == "molecule_overview_batch":
        hitran_molecule_plot.run_overview_batch(task_args)
        return
    if task_kind == "cia_attenuation":
        hitran_cia_plot.run_attenuation(task_args)
        return
    if task_kind == "cia_transmission":
        hitran_cia_plot.run_transmission(task_args)
        return
    if task_kind == "atm_attenuation":
        atm_overview.run_atm_attenuation(task_args, wn_range=task_args.wn_range)
        return
    if task_kind == "atm_transmission":
        atm_overview.run_atm_transmission(task_args, wn_range=task_args.wn_range)
        return
    if task_kind == "atm_overview":
        atm_overview.run_atm_overview(task_args)
        return
    raise ValueError(f"unsupported plot task: {task_kind}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot pyharp spectroscopy diagnostics.",
        formatter_class=_HelpFormatter,
        epilog=dedent(
            """\
            Target selection:
              --pair selects a HITRAN CIA pair.
              --species selects a molecule.
              --composition selects a gas mixture.

            Examples:
              pyharp-plot binary --pair H2-H2 --temperature-k 300 --wn-range=20,10000
              pyharp-plot xsection --species CO2 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
              pyharp-plot transmission --composition H2O:0.1,H2:0.9 --path-length-km 1 --wn-range=25,2500

            Run "pyharp-plot COMMAND -h" for command-specific options.
            """
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    binary = subparsers.add_parser(
        "binary",
        help="Plot a HITRAN CIA binary coefficient.",
        description="Plot a HITRAN CIA binary absorption coefficient spectrum.",
        formatter_class=_HelpFormatter,
        epilog=dedent(
            """\
            Examples:
              pyharp-plot binary --pair H2-H2 --temperature-k 300 --wn-range=20,10000
              pyharp-plot binary --pair H2-He --temperature-k 500 --resolution 5 --output output/h2_he_cia.png
            """
        ),
    )
    _add_common_arguments(binary)
    binary.add_argument("--pair", default="H2-H2", metavar="PAIR", help="CIA pair target, for example H2-H2 or H2-He.")
    binary.add_argument("--filename", default=None, metavar="FILE", help="Use a specific CIA filename instead of resolving one from --pair.")
    binary.add_argument("--cia-dir", type=Path, default=None, metavar="DIR", help="Directory for alternate CIA tables. HITRAN uses hitran/; xiz/orton use orton_xiz_cia/ by default.")
    binary.add_argument("--cia-model", choices=("auto", "2011", "2018", "xiz", "orton"), default="auto", help="CIA model selector. auto/2011/2018 use HITRAN. xiz/orton use the legacy Orton/Xiz tables.")
    binary.add_argument("--h2-state", choices=("eq", "nm"), default="eq", help="H2 spin-state selector used by HITRAN 2018 and xiz/orton H2 tables.")
    binary.add_argument("--temperature-k", type=float, default=300.0, metavar="K", help="Gas temperature in kelvin.")
    binary.add_argument("--refresh", action="store_true", help="Re-download the CIA file even if cached.")
    binary.add_argument("--output", dest="figure", type=Path, default=None, metavar="PATH", help="Output PNG path. Defaults to an auto-generated path under --output-dir.")

    xsection = subparsers.add_parser(
        "xsection",
        help="Plot a molecular absorption cross section.",
        description="Plot molecular absorption cross section at one pressure-temperature state.",
        formatter_class=_HelpFormatter,
        epilog=dedent(
            """\
            Examples:
              pyharp-plot xsection --species CO2 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
              pyharp-plot xsection --species CH4 --temperature-k 700 --pressure-bar 0.1 --wn-range=1000,4000 --refresh-hitran
            """
        ),
    )
    _add_common_arguments(xsection)
    _add_state_arguments(xsection)
    xsection.add_argument("--species", default="H2O", metavar="NAME", help="Molecular target, for example H2O, CO2, CH4, H2, or N2.")
    _add_cache_arguments(xsection)
    xsection.add_argument("--cia-filename", default=None, metavar="FILE", help="Optional CIA filename to include as the secondary continuum source.")
    xsection.add_argument("--cia-pair", default=None, metavar="PAIR", help="Optional CIA pair to resolve as the secondary continuum source.")
    xsection.add_argument("--output", dest="figure", type=Path, default=None, metavar="PATH", help="Output PNG path. Defaults to an auto-generated path under --output-dir.")

    for name in ("attenuation", "transmission"):
        path_help = "Transmission path length in kilometers." if name == "transmission" else None
        examples = (
            f"  pyharp-plot {name} --pair H2-H2 --temperature-k 300 --pressure-bar 1 --wn-range=20,10000\n"
            f"  pyharp-plot {name} --species CO2 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500\n"
            f"  pyharp-plot {name} --composition H2O:0.1,H2:0.9 --temperature-k 300 --pressure-bar 1 --wn-range=25,2500"
        )
        if name == "transmission":
            examples = examples.replace("--wn-range=20,10000", "--path-length-km 1 --wn-range=20,10000")
            examples = examples.replace("--wn-range=20,2500", "--path-length-km 0.5 --wn-range=20,2500")
            examples = examples.replace("--wn-range=25,2500", "--path-length-km 1 --wn-range=25,2500")
        subparser = subparsers.add_parser(
            name,
            help=f"Plot {name} for a CIA pair, molecule, or gas mixture.",
            description=f"Plot {name} for exactly one target: --pair, --species, or --composition.",
            formatter_class=_HelpFormatter,
            epilog=f"Examples:\n{examples}",
        )
        _add_common_arguments(subparser)
        _add_state_arguments(subparser)
        _add_selector_arguments(subparser, include_composition=True)
        _add_line_source_arguments(subparser)
        _add_cache_arguments(subparser)
        subparser.add_argument("--filename", default=None, metavar="FILE", help="Use a specific CIA filename for --pair targets.")
        subparser.add_argument("--cia-dir", type=Path, default=None, metavar="DIR", help="Directory for alternate CIA tables. HITRAN uses hitran/; xiz/orton use orton_xiz_cia/ by default.")
        subparser.add_argument("--cia-model", choices=("auto", "2011", "2018", "xiz", "orton"), default="auto", help="CIA model selector. auto/2011/2018 use HITRAN. xiz/orton use the legacy Orton/Xiz tables.")
        subparser.add_argument("--h2-state", choices=("eq", "nm"), default="eq", help="H2 spin-state selector used by HITRAN 2018 and xiz/orton H2 tables.")
        subparser.add_argument("--cia-filename", default=None, metavar="FILE", help="Optional CIA filename to include for molecular targets.")
        subparser.add_argument("--cia-pair", default=None, metavar="PAIR", help="Optional CIA pair to include for molecular targets.")
        if name == "transmission":
            subparser.add_argument("--path-length-km", type=float, default=1.0, metavar="KM", help=path_help)
        subparser.add_argument("--output", dest="figure", type=Path, default=None, metavar="PATH", help="Output PNG path. Defaults to an auto-generated path under --output-dir.")

    overview = subparsers.add_parser(
        "overview",
        help="Generate molecule or atmosphere overview PDFs.",
        description="Generate molecule or atmosphere overview plots. Use either --species or --composition.",
        formatter_class=_HelpFormatter,
        epilog=dedent(
            """\
            Examples:
              pyharp-plot overview --species H2O --temperature-k 300 --pressure-bar 1 --path-length-km 1 --wn-range=20,2500
              pyharp-plot overview --species H2O CO2 CH4 --temperature-k 500 --pressure-bar 0.5 --wn-range=25,2500 --wn-range=2500,10000
              pyharp-plot overview --composition H2O:0.1,H2:0.9 --temperature-k 300 --pressure-bar 1 --wn-range=25,2500 --manifest output/h2o_h2_sources.json
            """
        ),
    )
    _add_common_arguments(overview, allow_multiple_ranges=True)
    _add_state_arguments(overview)
    overview.add_argument("--path-length-km", type=float, default=1.0, metavar="KM", help="Transmission path length in kilometers.")
    overview.add_argument(
        "--species",
        nargs="+",
        action=_SplitSpeciesAction,
        default=None,
        metavar="NAME",
        help="One or more molecular targets. Accepts space-separated or comma-separated names.",
    )
    overview.add_argument("--composition", default=None, metavar="SPECIES:FRACTION,...", help="Gas mixture target, for example H2O:0.1,H2:0.9.")
    _add_line_source_arguments(overview)
    _add_cache_arguments(overview)
    overview.add_argument("--cia-filename", default=None, metavar="FILE", help="Optional CIA filename to include for molecular overview pages.")
    overview.add_argument("--cia-pair", default=None, metavar="PAIR", help="Optional CIA pair to include for molecular overview pages.")
    overview.add_argument("--output", dest="figure", type=Path, default=None, metavar="PATH", help="Output PDF path. Defaults to an auto-generated path under --output-dir.")
    overview.add_argument("--manifest", type=Path, default=None, metavar="PATH", help="Output manifest JSON path for composition overview PDFs.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "binary":
        hitran_cia_plot.run_binary(_as_cia_args(args, default_pair="H2-H2", plot_type="binary"))
        return

    _validate_state_grid(args, parser)
    if args.command in {"attenuation", "transmission", "overview"}:
        _validate_single_selector(args, parser)
    _prepare_plot_line_sources(args, parser)
    state_pairs = list(zip(_selected_temperatures(args), _selected_pressure_bars(args), strict=True))

    if args.command == "xsection":
        tasks = []
        wn_range = args.wn_range or (20.0, 2500.0)
        for temperature_k, pressure_bar in state_pairs:
            state_args = _args_for_state(args, temperature_k=temperature_k, pressure_bar=pressure_bar)
            default_path = _default_figure(
                target_name=state_args.species or "H2O",
                plot_type="xsection",
                temperature_k=temperature_k,
                pressure_bar=pressure_bar,
                wn_range=wn_range,
                output_dir=state_args.output_dir,
            )
            state_args.figure = _stateful_output_path(
                state_args.figure,
                num_states=len(state_pairs),
                temperature_k=temperature_k,
                pressure_bar=pressure_bar,
                default_path=default_path,
            )
            tasks.append(("molecule_xsection", _as_molecule_args(state_args, plot_type="xsection")))
        _parallel_plot_results(tasks, worker=_run_plot_task)
        return

    if args.command in {"attenuation", "transmission"}:
        _validate_single_selector(args, parser)
        if args.composition:
            tasks = []
            wn_range = args.wn_range or (20.0, 2500.0)
            args = atm_overview.with_local_lines(args, [wn_range], state_pairs)
            for state_index, (temperature_k, pressure_bar) in enumerate(state_pairs):
                state_args = atm_overview.with_state_lines(args, range_index=0, state_index=state_index)
                state_args = _args_for_state(state_args, temperature_k=temperature_k, pressure_bar=pressure_bar)
                default_path = _default_figure(
                    target_name=state_args.composition,
                    plot_type=args.command,
                    temperature_k=temperature_k,
                    pressure_bar=pressure_bar,
                    wn_range=wn_range,
                    output_dir=state_args.output_dir,
                )
                state_args.figure = _stateful_output_path(
                    state_args.figure,
                    num_states=len(state_pairs),
                    temperature_k=temperature_k,
                    pressure_bar=pressure_bar,
                    default_path=default_path,
                )
                tasks.append((f"atm_{args.command}", _as_atm_args(state_args, plot_type=args.command, wn_range=wn_range)))
            _parallel_plot_results(tasks, worker=_run_plot_task)
            return
        if args.pair:
            tasks = []
            wn_range = args.wn_range or (20.0, 10000.0)
            for temperature_k, pressure_bar in state_pairs:
                state_args = _args_for_state(args, temperature_k=temperature_k, pressure_bar=pressure_bar)
                default_path = _default_figure(
                    target_name=state_args.pair,
                    plot_type=args.command,
                    temperature_k=temperature_k,
                    pressure_bar=pressure_bar,
                    wn_range=wn_range,
                    output_dir=state_args.output_dir,
                )
                state_args.figure = _stateful_output_path(
                    state_args.figure,
                    num_states=len(state_pairs),
                    temperature_k=temperature_k,
                    pressure_bar=pressure_bar,
                    default_path=default_path,
                )
                task_kind = "cia_attenuation" if args.command == "attenuation" else "cia_transmission"
                tasks.append((task_kind, _as_cia_args(state_args, default_pair=state_args.pair, plot_type=args.command)))
            _parallel_plot_results(tasks, worker=_run_plot_task)
            return

        tasks = []
        wn_range = args.wn_range or (20.0, 2500.0)
        for temperature_k, pressure_bar in state_pairs:
            state_args = _args_for_state(args, temperature_k=temperature_k, pressure_bar=pressure_bar)
            default_path = _default_figure(
                target_name=state_args.species or "H2O",
                plot_type=args.command,
                temperature_k=temperature_k,
                pressure_bar=pressure_bar,
                wn_range=wn_range,
                output_dir=state_args.output_dir,
            )
            state_args.figure = _stateful_output_path(
                state_args.figure,
                num_states=len(state_pairs),
                temperature_k=temperature_k,
                pressure_bar=pressure_bar,
                default_path=default_path,
            )
            task_kind = "molecule_attenuation" if args.command == "attenuation" else "molecule_transmission"
            tasks.append((task_kind, _as_molecule_args(state_args, plot_type=args.command)))
        _parallel_plot_results(tasks, worker=_run_plot_task)
        return

    if args.command == "overview":
        wn_ranges = args.wn_ranges or [(20.0, 2500.0)]
        temperatures = _selected_temperatures(args)
        pressures = _selected_pressure_bars(args)
        temperature_token, pressure_token = _overview_state_token(temperatures=temperatures, pressures=pressures)
        if args.composition:
            combined_range = _combined_range(wn_ranges)
            default_path = _default_figure(
                target_name=args.composition,
                plot_type="overview",
                temperature_k=temperature_token,
                pressure_bar=pressure_token,
                wn_range=combined_range,
                output_dir=args.output_dir,
                suffix=".pdf",
            )
            args.figure = args.figure or default_path
            atm_overview.run_atm_overview(_as_atm_overview_args(args, wn_ranges=wn_ranges))
            return

        species = args.species or ["H2O"]
        combined_range = _combined_range(wn_ranges)
        default_path = _default_figure(
            target_name=species[0] if len(species) == 1 else "_".join(species),
            plot_type="overview",
            temperature_k=temperature_token,
            pressure_bar=pressure_token,
            wn_range=combined_range,
            output_dir=args.output_dir,
            suffix=".pdf",
        )
        args.figure = args.figure or default_path
        if len(species) == 1 and len(wn_ranges) == 1:
            hitran_molecule_plot.run_overview(_as_molecule_overview_args(args, species=species[0], wn_range=wn_ranges[0]))
        else:
            hitran_molecule_plot.run_overview_batch(_as_molecule_overview_batch_args(args, species=species, wn_ranges=wn_ranges))
        return

    parser.error(f"unsupported plot command: {args.command}")
