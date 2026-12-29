"""Utility helpers for HITRAN molecular line workflows."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
import socket
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spectra_matplotlib"))

from .config import SpectralBandConfig, SpectroscopyConfig, parse_broadening_composition, resolve_hitran_cia_pair
from .exomol_lines import (
    _select_transitions,
    ExomolLineList,
    _line_list_broadening,
    find_exomol_line_lists,
    load_exomol_partition_sum,
    load_exomol_table,
    prepare_exomol_table,
)
from .exomol_stream import stream_cross_sections
from .hitemp_lines import derive_hitemp_table, prepare_hitemp_table
from .hitran_cia_utils import load_cia_dataset
from .line_kernel import LINE_DTYPE, load_line_table, volume_concentration_cm3, voigt_cross_section, voigt_cross_section_cpp
from .molecules import abundance, molecular_mass
from .pyexocross_lines import pyexocross_cross_sections
from .utils import build_band_from_range


LINE_WING_CM1 = 25.0
_HITRAN_REQUEST_METADATA_KEY = "pyharp_hitran_request"


def _import_hapi():
    try:
        return importlib.import_module("hapi")
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("HAPI is required for HITRAN line downloads.") from exc


def _resolve_continuum_sources(**kwargs):
    from .spectrum import _resolve_continuum_sources as resolve_continuum_sources

    return resolve_continuum_sources(**kwargs)


def compute_absorption_spectrum_from_sources(**kwargs):
    from .spectrum import compute_absorption_spectrum_from_sources as compute_from_sources

    return compute_from_sources(**kwargs)


def compute_transmittance_spectrum(**kwargs):
    from .transmittance import compute_transmittance_spectrum as compute_transmittance

    return compute_transmittance(**kwargs)


@dataclass(frozen=True)
class LineDatabase:
    """Description of the cached HITRAN line table."""

    table_name: str
    cache_dir: Path
    wavenumber_min_cm1: float
    wavenumber_max_cm1: float
    available_broadener_keys: tuple[str, ...] | None = None


@dataclass(frozen=True)
class HitranLineList:
    """Discrete HITRAN line positions and tabulated intensities."""

    species_name: str
    table_name: str
    wavenumber_cm1: np.ndarray
    line_intensity: np.ndarray


class HapiLineProvider:
    """Compute line absorption coefficients from a cached HAPI table."""

    def __init__(
        self,
        table_name: str,
        cache_dir: Path | None = None,
        diluent: dict[str, float] | None = None,
        min_line_strength: float = 1.0e-27,
        available_broadener_keys: tuple[str, ...] | None = None,
    ) -> None:
        self._hapi = _import_hapi()
        self.table_name = table_name
        self.cache_dir = cache_dir
        requested_diluent = dict(diluent or {"self": 1.0})
        self.requested_diluent = requested_diluent
        self.diluent, self.diluent_fallbacks = _resolve_effective_diluent(
            self._hapi,
            table_name=table_name,
            cache_dir=cache_dir,
            requested_diluent=requested_diluent,
            available=available_broadener_keys,
        )
        self.min_line_strength = float(min_line_strength)
        self._screening_temperatures_k = _screened_hitemp_temperatures(cache_dir, table_name)
        if cache_dir is not None:
            _call_hapi_quietly(self._hapi.db_begin, str(cache_dir))

    @property
    def _is_h2o(self) -> bool:
        return self.table_name.lower().startswith("h2o_")

    def _h2o_voigt_minus_pedestal(
        self,
        Nu,
        GammaD,
        Gamma0,
        Delta0,
        WnGrid,
        YRosen=0.0,
        Sw=1.0,
    ):
        """Return the local H2O Voigt line with its 25 cm-1 pedestal removed."""
        profile = self._hapi.PROFILE_VOIGT(
            Nu, GammaD, Gamma0, Delta0, WnGrid, YRosen=YRosen, Sw=Sw
        )
        shifted_center = Nu + Delta0
        pedestal = self._hapi.PROFILE_VOIGT(
            Nu,
            GammaD,
            Gamma0,
            Delta0,
            np.asarray([shifted_center + LINE_WING_CM1]),
            YRosen=YRosen,
            Sw=Sw,
        )[0]
        return np.maximum(profile - pedestal, 0.0)

    def _voigt_kwargs(self) -> dict[str, object]:
        if not self._is_h2o:
            return {
                "WavenumberWing": LINE_WING_CM1,
                "WavenumberWingHW": 0.0,
            }
        return {
            "WavenumberWing": LINE_WING_CM1,
            "WavenumberWingHW": 0.0,
            "profile": self._h2o_voigt_minus_pedestal,
            "calcpars": self._hapi.calculateProfileParametersVoigt,
        }

    @property
    def _voigt_function(self):
        if self._is_h2o:
            return self._hapi.absorptionCoefficient_Generic
        return self._hapi.absorptionCoefficient_Voigt

    def broadening_summary(self) -> str:
        """Return a compact description of requested and effective broadening."""
        return _broadening_text(self.requested_diluent, self.diluent, self.diluent_fallbacks)

    def _validate_temperature(self, temperature_k: float) -> None:
        _validate_screened_hitemp_temperature(
            self.table_name, self._screening_temperatures_k, temperature_k
        )

    def absorption_coefficient_cm1(
        self,
        wavenumber_grid_cm1: np.ndarray,
        temperature_k: float,
        pressure_pa: float,
    ) -> np.ndarray:
        """Return line absorption coefficient on the requested grid."""
        self._validate_temperature(temperature_k)
        pressure_atm = float(pressure_pa) / 101_325.0
        _, coef = _call_hapi_quietly(
            self._voigt_function,
            SourceTables=self.table_name,
            OmegaGrid=np.asarray(wavenumber_grid_cm1, dtype=np.float64),
            Environment={"T": float(temperature_k), "p": pressure_atm},
            Diluent=self.diluent,
            IntensityThreshold=self.min_line_strength,
            HITRAN_units=False,
            **self._voigt_kwargs(),
        )
        return np.asarray(coef, dtype=np.float64)

    def cross_section_cm2_molecule(
        self,
        wavenumber_grid_cm1: np.ndarray,
        temperature_k: float,
        pressure_pa: float,
    ) -> np.ndarray:
        """Return line absorption cross section in cm^2/molecule."""
        self._validate_temperature(temperature_k)
        pressure_atm = float(pressure_pa) / 101_325.0
        _, coef = _call_hapi_quietly(
            self._voigt_function,
            SourceTables=self.table_name,
            OmegaGrid=np.asarray(wavenumber_grid_cm1, dtype=np.float64),
            Environment={"T": float(temperature_k), "p": pressure_atm},
            Diluent=self.diluent,
            IntensityThreshold=self.min_line_strength,
            HITRAN_units=True,
            **self._voigt_kwargs(),
        )
        return np.asarray(coef, dtype=np.float64)


class FastLineProvider:
    """Compute line absorption with the vectorized kernel in :mod:`line_kernel`.

    Same interface and results as :class:`HapiLineProvider`, but it reads the table
    with numpy instead of HAPI's per-line parser and evaluates all lines at once.
    ``engine="cpp"`` evaluates them with the compiled kernel instead.
    """

    engine = "fast"

    def __init__(
        self,
        table_name: str,
        cache_dir: Path,
        diluent: dict[str, float] | None = None,
        min_line_strength: float = 1.0e-27,
        available_broadener_keys: tuple[str, ...] | None = None,
    ) -> None:
        self._hapi = _import_hapi()
        self.table_name = table_name
        self.cache_dir = Path(cache_dir)
        self.requested_diluent = dict(diluent or {"self": 1.0})
        if available_broadener_keys is None:
            available_broadener_keys = _available_broadener_keys_from_header(self.cache_dir, table_name)
        self.diluent, self.diluent_fallbacks = _resolve_effective_diluent(
            self._hapi,
            table_name=table_name,
            cache_dir=self.cache_dir,
            requested_diluent=self.requested_diluent,
            available=available_broadener_keys,
        )
        self.min_line_strength = float(min_line_strength)
        self._screening_temperatures_k = _screened_hitemp_temperatures(
            self.cache_dir, table_name
        )
        self._lines = load_line_table(self.cache_dir, table_name)
        self._partition_sum = self._hapi.PYTIPS

    broadening_summary = HapiLineProvider.broadening_summary

    def cross_section_cm2_molecule(
        self,
        wavenumber_grid_cm1: np.ndarray,
        temperature_k: float,
        pressure_pa: float,
    ) -> np.ndarray:
        """Return line absorption cross section in cm^2/molecule."""
        _validate_screened_hitemp_temperature(
            self.table_name, self._screening_temperatures_k, temperature_k
        )
        if self.engine == "cpp":
            compute, options = voigt_cross_section_cpp, {}
        else:
            compute, options = voigt_cross_section, {"faddeeva": self._hapi.hum1_wei}
        return compute(
            self._lines,
            np.asarray(wavenumber_grid_cm1, dtype=np.float64),
            temperature_k=float(temperature_k),
            pressure_atm=float(pressure_pa) / 101_325.0,
            diluent=self.diluent,
            intensity_threshold=self.min_line_strength,
            wing_cm1=LINE_WING_CM1,
            partition_sum=self._partition_sum,
            molecular_mass=molecular_mass,
            boltzmann_cgs=self._hapi.cBolts,
            speed_of_light_cgs=self._hapi.cc,
            subtract_wing_pedestal=self.table_name.lower().startswith("h2o_"),
            **options,
        )

    def absorption_coefficient_cm1(
        self,
        wavenumber_grid_cm1: np.ndarray,
        temperature_k: float,
        pressure_pa: float,
    ) -> np.ndarray:
        """Return line absorption coefficient on the requested grid."""
        sigma = self.cross_section_cm2_molecule(wavenumber_grid_cm1, temperature_k, pressure_pa)
        return sigma * volume_concentration_cm3(float(pressure_pa) / 101_325.0, float(temperature_k), self._hapi.cBolts)


class ExomolLineProvider(FastLineProvider):
    """Compute line absorption from an ExoMol table built by :mod:`exomol_lines`.

    Uses the line list's own partition function and J-dependent broadening.
    """

    def __init__(
        self,
        table_name: str,
        cache_dir: Path,
        diluent: dict[str, float] | None = None,
        min_line_strength: float = 1.0e-27,
        available_broadener_keys: tuple[str, ...] | None = None,
    ) -> None:
        self._hapi = _import_hapi()
        self.table_name = table_name
        self.cache_dir = Path(cache_dir)
        self.requested_diluent = dict(diluent or {"self": 1.0})
        self._lines, metadata = load_exomol_table(self.cache_dir, table_name)
        self.diluent, self.diluent_fallbacks = _resolve_effective_diluent(
            self._hapi,
            table_name=table_name,
            cache_dir=self.cache_dir,
            requested_diluent=self.requested_diluent,
            available=tuple(metadata["broadeners"]),
        )
        self.min_line_strength = float(min_line_strength)
        self._screening_temperatures_k = None
        self._partition_sum = load_exomol_partition_sum(self.cache_dir, table_name)
        self._notes = [note for note in metadata["notes"] if note.partition(":")[0] in {*self.requested_diluent, *self.diluent}]

    def broadening_summary(self) -> str:
        """Return the effective broadening, naming any ``.def`` default widths in use."""
        return "; ".join([super().broadening_summary(), *self._notes])


@dataclass(frozen=True)
class StreamedLineProvider:
    """Line cross section already computed for one state by :func:`stream_exomol_lines`."""

    table_name: str
    grid: np.ndarray
    temperature_k: float
    pressure_pa: float
    sigma_cm2_molecule: np.ndarray
    summary: str
    # Whether H2O lines have the 25 cm^-1 pedestal removed, as the MT_CKD continuum expects.
    fits_mt_ckd: bool = True

    def broadening_summary(self) -> str:
        return self.summary

    def cross_section_cm2_molecule(
        self, wavenumber_grid_cm1: np.ndarray, temperature_k: float, pressure_pa: float
    ) -> np.ndarray:
        if (
            not np.array_equal(wavenumber_grid_cm1, self.grid)
            or not np.isclose(temperature_k, self.temperature_k, rtol=1e-12)
            or not np.isclose(pressure_pa, self.pressure_pa, rtol=1e-12)
        ):
            raise ValueError(f"{self.table_name} was streamed for another grid, temperature or pressure.")
        return self.sigma_cm2_molecule


def _available_broadener_keys_from_header(cache_dir: Path, table_name: str) -> tuple[str, ...]:
    header = json.loads((Path(cache_dir) / f"{table_name}.header").read_text())
    names = list(header.get("order", [])) + list(header.get("extra", []))
    return tuple(sorted(str(name)[len("gamma_") :].lower() for name in names if str(name).startswith("gamma_")))


def _screened_hitemp_temperatures(cache_dir: Path | None, table_name: str) -> tuple[float, ...] | None:
    if cache_dir is None:
        return None
    try:
        metadata = json.loads((Path(cache_dir) / f"{table_name}.header").read_text()).get(
            "pyharp_hitemp"
        )
    except (OSError, ValueError, TypeError):
        return None
    if not metadata or metadata.get("strength_pruned") is False:
        return None
    return tuple(float(value) for value in metadata.get("screening_temperatures_k", ()))


def _validate_screened_hitemp_temperature(
    table_name: str,
    screening_temperatures_k: tuple[float, ...] | None,
    temperature_k: float,
) -> None:
    temperature = float(temperature_k)
    if screening_temperatures_k is None or temperature in screening_temperatures_k:
        return
    supported = ", ".join(f"{value:g}" for value in screening_temperatures_k)
    raise ValueError(
        f"{table_name} is a screened HITEMP table valid only at "
        f"{supported} K; rebuild it for {temperature:g} K."
    )


def _resolve_global_isotopologue_ids(hapi, config: SpectroscopyConfig) -> tuple[int, ...]:
    """Translate molecule-local isotope numbers to HITRAN global isotope ids."""
    iso_index = hapi.ISO_INDEX["id"]
    global_ids: list[int] = []
    for local_iso_id in config.resolved_isotopologue_ids():
        try:
            global_ids.append(int(hapi.ISO[(config.molecule_id, int(local_iso_id))][iso_index]))
        except KeyError as exc:
            raise ValueError(
                f"Unsupported isotopologue {(config.molecule_id, int(local_iso_id))} "
                "for the configured molecule."
            ) from exc
    return tuple(global_ids)


def _call_hapi_quietly(func, *args, **kwargs):
    return func(*args, **kwargs)


def _hitran_request_metadata(
    config: SpectroscopyConfig, bounds_min: float, bounds_max: float
) -> dict[str, object]:
    return {
        "molecule_id": int(config.molecule_id),
        "local_iso_ids": sorted({int(value) for value in config.resolved_isotopologue_ids()}),
        "wavenumber_range_cm1": [float(bounds_min), float(bounds_max)],
    }


def _cache_matches_hitran_request(header_path: Path, request: dict[str, object]) -> bool:
    try:
        return json.loads(header_path.read_text()).get(_HITRAN_REQUEST_METADATA_KEY) == request
    except (OSError, ValueError, TypeError):
        return False


def _write_hitran_request_metadata(header_path: Path, request: dict[str, object]) -> None:
    header = json.loads(header_path.read_text())
    header[_HITRAN_REQUEST_METADATA_KEY] = request
    temporary = header_path.with_name(f".{header_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(header))
    os.replace(temporary, header_path)


def _cache_matches_requested_molecule_from_data(data: dict[str, object], molecule_id: int) -> bool:
    try:
        molec_ids = data["molec_id"]
    except Exception:
        return False
    return {int(value) for value in molec_ids} == {int(molecule_id)}


def _available_broadener_keys_from_data(data: dict[str, object]) -> set[str]:
    return {
        str(key)[len("gamma_") :].lower()
        for key in data
        if str(key).startswith("gamma_")
    }


def _load_cached_table_data(hapi, table_name: str, cache_dir: Path | None) -> dict[str, object] | None:
    if cache_dir is not None:
        _call_hapi_quietly(hapi.db_begin, str(cache_dir))
    try:
        _call_hapi_quietly(hapi.storage2cache, table_name)
        return hapi.LOCAL_TABLE_CACHE[table_name]["data"]
    except Exception:
        return None


def _resolve_effective_diluent(
    hapi,
    *,
    table_name: str,
    cache_dir: Path | None,
    requested_diluent: dict[str, float],
    available: tuple[str, ...] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    available_keys = set(available) if available is not None else _available_broadener_keys_from_data(_load_cached_table_data(hapi, table_name, cache_dir) or {})
    effective: dict[str, float] = {}
    fallbacks: dict[str, str] = {}
    needs_air_fallback = False
    for broadener_name, fraction in requested_diluent.items():
        key = str(broadener_name).strip().lower()
        amount = float(fraction)
        if amount <= 0.0:
            continue
        if key == "self" or key in available_keys:
            effective[key] = effective.get(key, 0.0) + amount
            continue
        needs_air_fallback = True
        fallbacks[key] = "air"
        effective["air"] = effective.get("air", 0.0) + amount
    if needs_air_fallback and "air" not in available_keys:
        missing = ", ".join(sorted(name for name, target in fallbacks.items() if target == "air"))
        raise ValueError(
            f"Requested broadeners {missing} are unavailable for table {table_name}, "
            "and air broadening parameters are not available for fallback."
        )
    if not effective:
        return {"self": 1.0}, {}
    total = sum(effective.values())
    return ({name: value / total for name, value in effective.items()}, fallbacks)


def _broadening_text(requested: dict[str, float], effective: dict[str, float], fallbacks: dict[str, str]) -> str:
    text = f"requested={_format_diluent(requested)} -> effective={_format_diluent(effective)}"
    if not fallbacks:
        return text
    return text + f" (fallback: {', '.join(f'{name}->{target}' for name, target in sorted(fallbacks.items()))})"


def _format_diluent(diluent: dict[str, float]) -> str:
    return ",".join(f"{name}:{value:.3f}" for name, value in sorted(diluent.items()))


def _line_source_band(band: SpectralBandConfig) -> SpectralBandConfig:
    """Return the line-center range needed to cover the output-band wings."""
    return SpectralBandConfig(
        name=f"{band.name}_line_source",
        wavenumber_min_cm1=max(0.0, band.wavenumber_min_cm1 - LINE_WING_CM1),
        wavenumber_max_cm1=band.wavenumber_max_cm1 + LINE_WING_CM1,
        resolution_cm1=band.resolution_cm1,
    )


def download_hitran_lines(config: SpectroscopyConfig, band: SpectralBandConfig) -> LineDatabase:
    """Fetch line centers over the output band plus the fixed line wings."""
    if config.line_source == "hitemp":
        return load_hitemp_lines(config, band)
    if config.line_source == "exomol":
        return load_exomol_lines(config, band)
    config.ensure_directories()
    hapi = _import_hapi()
    line_band = _line_source_band(band)
    bounds_min = line_band.wavenumber_min_cm1
    bounds_max = line_band.wavenumber_max_cm1
    table_name = config.resolved_line_table_name(line_band)
    global_iso_ids = _resolve_global_isotopologue_ids(hapi, config)
    data_path = config.hitran_cache_dir / f"{table_name}.data"
    header_path = config.hitran_cache_dir / f"{table_name}.header"
    request_metadata = _hitran_request_metadata(config, bounds_min, bounds_max)
    request_matches = _cache_matches_hitran_request(header_path, request_metadata)
    if config.line_engine != "hapi" and not config.refresh_hitran and data_path.exists() and header_path.exists():
        # HAPI's db_begin parses every table in the cache folder, which dominates a fast run;
        # validate the cached table with numpy instead.
        try:
            lines = load_line_table(config.hitran_cache_dir, table_name)
        except ValueError:
            lines = None
        if request_matches and lines is not None and set(np.unique(lines["molec_id"]).tolist()) == {int(config.molecule_id)}:
            return LineDatabase(
                table_name=table_name,
                cache_dir=config.hitran_cache_dir,
                wavenumber_min_cm1=bounds_min,
                wavenumber_max_cm1=bounds_max,
                available_broadener_keys=_available_broadener_keys_from_header(config.hitran_cache_dir, table_name),
            )
    _call_hapi_quietly(hapi.db_begin, str(config.hitran_cache_dir))
    cached_data = None
    available_broadener_keys: tuple[str, ...] | None = None
    if data_path.exists() and header_path.exists():
        cached_data = _load_cached_table_data(hapi, table_name, config.hitran_cache_dir)
        if cached_data is not None:
            available_broadener_keys = tuple(sorted(_available_broadener_keys_from_data(cached_data)))
    cache_is_valid = (
        data_path.exists()
        and header_path.exists()
        and cached_data is not None
        and _cache_matches_requested_molecule_from_data(cached_data, config.molecule_id)
        and request_matches
    )
    if config.refresh_hitran or not cache_is_valid:
        previous_timeout = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(30.0)
            _call_hapi_quietly(
                hapi.fetch_by_ids,
                table_name,
                list(global_iso_ids),
                bounds_min,
                bounds_max,
            )
            _write_hitran_request_metadata(header_path, request_metadata)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download HITRAN lines for {config.hitran_species.name} over "
                f"{bounds_min:g}-{bounds_max:g} cm^-1 into {config.hitran_cache_dir}. "
                "The requested table is not available in the local cache and HAPI could not fetch it."
            ) from exc
        finally:
            socket.setdefaulttimeout(previous_timeout)
    return LineDatabase(
        table_name=table_name,
        cache_dir=config.hitran_cache_dir,
        wavenumber_min_cm1=bounds_min,
        wavenumber_max_cm1=bounds_max,
        available_broadener_keys=available_broadener_keys,
    )


def load_hitemp_lines(config: SpectroscopyConfig, band: SpectralBandConfig) -> LineDatabase:
    """Build (or reuse) a HAPI table from local HITEMP files over the band plus line wings.

    The compressed HITEMP files are read once per band into a wide-temperature parent
    table. For HAPI, each run then screens that parent at its own temperatures; the fast
    engine skips weak lines at each state's temperature itself, so it reads the parent.
    """
    config.ensure_directories()
    hapi = _import_hapi()
    line_band = _line_source_band(band)
    table_name = config.resolved_line_table_name(line_band)
    parent_name = config.resolved_hitemp_parent_table_name(line_band)
    # HAPI's db_begin loads every table in a folder, so each HITEMP table gets its own.
    parent_dir = config.hitran_cache_dir / "hitemp" / parent_name
    table_dir = config.hitran_cache_dir / "hitemp" / table_name
    n_lines = prepare_hitemp_table(
        hitemp_dir=config.hitemp_dir,
        table_dir=parent_dir,
        table_name=parent_name,
        molecule_id=config.molecule_id,
        local_iso_ids=config.resolved_isotopologue_ids(),
        wavenumber_min_cm1=line_band.wavenumber_min_cm1,
        wavenumber_max_cm1=line_band.wavenumber_max_cm1,
        temperature_range_k=config.resolved_hitemp_parent_temperature_range_k(),
        min_line_strength=config.min_line_strength,
        default_header=hapi.HITRAN_DEFAULT_HEADER,
        partition_sum=hapi.partitionSum,
        refresh=config.refresh_hitran,
    )
    if config.line_engine != "hapi":
        # Build the .npy cache here, so parallel workers only memory-map it.
        load_line_table(parent_dir, parent_name)
        table_name, table_dir = parent_name, parent_dir
    elif config.hitemp_temperatures_k is None:
        table_name, table_dir = parent_name, parent_dir
    else:
        n_lines = derive_hitemp_table(
            parent_dir=parent_dir,
            parent_name=parent_name,
            table_dir=table_dir,
            table_name=table_name,
            temperatures_k=config.resolved_hitemp_temperatures_k(),
            partition_sum=hapi.partitionSum,
            refresh=config.refresh_hitran,
        )
    if n_lines == 0:
        raise RuntimeError(
            f"No HITEMP lines for {config.hitran_species.name} over "
            f"{line_band.wavenumber_min_cm1:g}-{line_band.wavenumber_max_cm1:g} cm^-1 in {config.hitemp_dir}."
        )
    return LineDatabase(
        table_name=table_name,
        cache_dir=table_dir,
        wavenumber_min_cm1=line_band.wavenumber_min_cm1,
        wavenumber_max_cm1=line_band.wavenumber_max_cm1,
        available_broadener_keys=("air", "self"),
    )


def _wanted_exomol_line_lists(config: SpectroscopyConfig) -> list[ExomolLineList]:
    name = config.hitran_species.name
    # Isotopologues with unstable nuclides have no natural abundance.
    result = [
        item
        for item in find_exomol_line_lists(config.exomol_dir, name)
        if (config.isotopologue_ids is None or item.local_iso_id in config.isotopologue_ids)
        and abundance(config.molecule_id, item.local_iso_id) > 0.0
    ]
    if not result:
        raise ValueError(f"{config.exomol_dir} has no line list of a naturally occurring or selected {name} isotopologue.")
    return result


def stream_exomol_lines(
    config: SpectroscopyConfig,
    bands: list[SpectralBandConfig],
    states: list[tuple[float, float]],
    *,
    workers: int | None = None,
) -> list[list[StreamedLineProvider]]:
    """Compute ExoMol lines for every band and (K, Pa) state in one pass, without a line table.

    Returns one provider per state for each band. ``workers`` defaults to 4 threads,
    or fewer if their copies of the output would exceed 8 GB.
    """
    hapi = _import_hapi()
    name = config.hitran_species.name
    line_lists = _wanted_exomol_line_lists(config)
    widths = [_line_list_broadening(item) for item in line_lists]
    requested = config.resolved_line_diluent()
    diluent, fallbacks = _resolve_effective_diluent(
        hapi, table_name=name, cache_dir=None, requested_diluent=requested,
        available=tuple(set.intersection(*(set(table) for table, _ in widths))),
    )
    notes = dict.fromkeys(note for _, items in widths for note in items if note.partition(":")[0] in {*requested, *diluent})
    use_pyexocross = config.exomol_engine == "pyexocross"
    if use_pyexocross:  # it reads the .broad files by its own rules, so only notes on absent files hold
        listed = set.intersection(*(set(item.broadening) for item in line_lists))
        notes = [note for note in notes if note.partition(":")[0] not in listed]
    summary = "; ".join([_broadening_text(requested, diluent, fallbacks), *notes])

    grids = [band.grid() for band in bands]
    grid = np.unique(np.concatenate(grids))

    if workers is None:
        workers = max(1, min(4, int(8.0e9 // (8 * grid.size * len(states)))))

    def progress(done: int, total: int) -> None:
        if done * 10 // total > (done - 1) * 10 // total:
            print(f"{name} lines: read {done} of {total} ExoMol transition files", flush=True)

    states_atm = [(temperature_k, pressure_pa / 101_325.0) for temperature_k, pressure_pa in states]
    no_lines = f"No ExoMol lines for {name} near the requested wavenumbers in {config.exomol_dir}."
    if use_pyexocross:
        cross_section = np.zeros((len(states), grid.size))
        for band_grid in grids:  # each is regular, but their union may not be
            print(f"{name} lines: PyExoCross, {band_grid[0]:g}-{band_grid[-1]:g} cm^-1", flush=True)
            cross_section[:, np.searchsorted(grid, band_grid)] = pyexocross_cross_sections(
                line_lists, band_grid, states_atm, species_name=name, molecule_id=config.molecule_id, diluent=diluent,
                abundance=abundance, wing_cm1=LINE_WING_CM1, intensity_threshold=config.min_line_strength, workers=workers,
                work_dir=config.hitran_cache_dir,
            )
        if not cross_section.any():
            raise RuntimeError(no_lines)
        summary += "; line cross sections from PyExoCross"
        if name == "H2O":
            print("H2O lines: PyExoCross keeps the 25 cm^-1 pedestal of each line, so the MT_CKD continuum is left out", flush=True)
            summary += ", with the 25 cm^-1 pedestal and without MT_CKD"
    else:
        result = stream_cross_sections(
            line_lists,
            grid,
            states_atm,
            molecule_id=config.molecule_id,
            diluent=diluent,
            abundance=abundance,
            molecular_mass=molecular_mass,
            boltzmann_cgs=hapi.cBolts,
            speed_of_light_cgs=hapi.cc,
            wing_cm1=LINE_WING_CM1,
            intensity_threshold=config.min_line_strength,
            subtract_wing_pedestal=name == "H2O",
            workers=workers,
            progress=progress,
        )
        for warning in result.warnings:
            print(f"{name} lines: {warning}")
        if result.transitions_used == 0:
            raise RuntimeError(no_lines)
        cross_section = result.cross_section
    return [
        [
            StreamedLineProvider(
                table_name=config.resolved_line_table_name(_line_source_band(band)),
                grid=band_grid,
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
                sigma_cm2_molecule=sigma[np.searchsorted(grid, band_grid)],
                summary=summary,
                fits_mt_ckd=not use_pyexocross,
            )
            for (temperature_k, pressure_pa), sigma in zip(states, cross_section)
        ]
        for band, band_grid in zip(bands, grids)
    ]


def report_exomol_table_size(config: SpectroscopyConfig, band: SpectralBandConfig) -> None:
    """Print the expected size of a line table that does not exist yet, and stop if the disk is too small."""
    line_band = _line_source_band(band)
    table_name = config.resolved_line_table_name(line_band)
    if (config.hitran_cache_dir / "exomol" / table_name / f"{table_name}.lines.bin").exists():
        return
    size = 0.0
    for item in _wanted_exomol_line_lists(config):
        for path in _select_transitions(item, line_band.wavenumber_min_cm1, line_band.wavenumber_max_cm1):
            # About 10 bytes per compressed and 34 per plain record; every broadener adds two columns.
            lines = path.stat().st_size / (10.0 if path.name.endswith(".bz2") else 34.0)
            size += lines * (LINE_DTYPE.itemsize + 16 * len(set(item.broadening) - {"air", "self"}))
    config.ensure_directories()
    free = shutil.disk_usage(config.hitran_cache_dir).free
    text = f"{config.hitran_species.name} lines: the ExoMol line table takes up to about {size / 1e9:.1f} GB in {config.hitran_cache_dir}"
    if size > free:
        raise RuntimeError(f"{text}, which has {free / 1e9:.1f} GB free. pyharp-dump needs no table.")
    print(text, flush=True)


def load_exomol_lines(config: SpectroscopyConfig, band: SpectralBandConfig) -> LineDatabase:
    """Build (or reuse) the table of local ExoMol transitions over the band plus line wings."""
    config.ensure_directories()
    hapi = _import_hapi()
    line_band = _line_source_band(band)
    table_name = config.resolved_line_table_name(line_band)
    table_dir = config.hitran_cache_dir / "exomol" / table_name
    line_lists = _wanted_exomol_line_lists(config)
    metadata = prepare_exomol_table(
        line_lists=line_lists,
        table_dir=table_dir,
        table_name=table_name,
        molecule_id=config.molecule_id,
        wavenumber_min_cm1=line_band.wavenumber_min_cm1,
        wavenumber_max_cm1=line_band.wavenumber_max_cm1,
        abundance=abundance,
        refresh=config.refresh_hitran,
    )
    for warning in metadata["warnings"]:
        print(f"{config.hitran_species.name} lines: {warning}")
    if metadata["number_of_rows"] == 0:
        raise RuntimeError(
            f"No ExoMol lines for {config.hitran_species.name} over "
            f"{line_band.wavenumber_min_cm1:g}-{line_band.wavenumber_max_cm1:g} cm^-1 in {config.exomol_dir}."
        )
    return LineDatabase(
        table_name=table_name,
        cache_dir=table_dir,
        wavenumber_min_cm1=line_band.wavenumber_min_cm1,
        wavenumber_max_cm1=line_band.wavenumber_max_cm1,
        available_broadener_keys=tuple(metadata["broadeners"]),
    )


def load_hitran_line_list(
    config: SpectroscopyConfig,
    band: SpectralBandConfig,
    line_db: LineDatabase | None = None,
) -> HitranLineList:
    """Load discrete HITRAN line positions and tabulated intensities for the configured species."""
    line_db = line_db or download_hitran_lines(config, band)
    if config.line_source == "exomol":
        data, _ = load_exomol_table(line_db.cache_dir, line_db.table_name)
    elif config.line_engine != "hapi":
        data = load_line_table(line_db.cache_dir, line_db.table_name)
    else:
        hapi = _import_hapi()
        _call_hapi_quietly(hapi.db_begin, str(line_db.cache_dir))
        _call_hapi_quietly(hapi.storage2cache, line_db.table_name)
        data = hapi.LOCAL_TABLE_CACHE[line_db.table_name]["data"]
    wavenumber_cm1 = np.asarray(data["nu"], dtype=np.float64)
    line_intensity = np.asarray(data["sw"], dtype=np.float64)
    valid = (
        np.isfinite(wavenumber_cm1)
        & np.isfinite(line_intensity)
        & (wavenumber_cm1 > 0.0)
        & (line_intensity >= float(config.min_line_strength))
    )
    order = np.argsort(wavenumber_cm1[valid])
    return HitranLineList(
        species_name=config.hitran_species.name,
        table_name=line_db.table_name,
        wavenumber_cm1=wavenumber_cm1[valid][order],
        line_intensity=line_intensity[valid][order],
    )


def build_line_provider(
    config: SpectroscopyConfig,
    line_db: LineDatabase,
) -> HapiLineProvider | FastLineProvider:
    """Construct the configured line provider using the config's broadening rules."""
    if config.line_source == "exomol":
        provider = ExomolLineProvider
    else:
        provider = FastLineProvider if config.line_engine != "hapi" else HapiLineProvider
    result = provider(
        line_db.table_name,
        cache_dir=line_db.cache_dir,
        diluent=config.resolved_line_diluent(),
        min_line_strength=config.min_line_strength,
        available_broadener_keys=line_db.available_broadener_keys,
    )
    if config.line_engine != "hapi":
        result.engine = config.line_engine
    return result


def _build_band_and_config(args: argparse.Namespace) -> tuple[SpectralBandConfig, SpectroscopyConfig]:
    band = build_band_from_range(tuple(args.wn_range), float(args.resolution))
    config = SpectroscopyConfig(
        output_path=Path("output") / "unused.nc",
        hitran_cache_dir=args.hitran_dir,
        species_name=args.species,
        broadening_composition=parse_broadening_composition(getattr(args, "broadening_composition", None)),
        refresh_hitran=args.refresh_hitran,
    )
    return band, config


def _resolve_cia_pair(args: argparse.Namespace, config: SpectroscopyConfig) -> str:
    return str(args.cia_pair or f"{config.hitran_species.name}-{config.hitran_species.name}")


def _resolve_self_component_filename(args: argparse.Namespace, config: SpectroscopyConfig) -> str | None:
    explicit = getattr(args, "cia_filename", None)
    if explicit:
        return str(explicit)
    explicit_pair = getattr(args, "cia_pair", None)
    if explicit_pair:
        return resolve_hitran_cia_pair(explicit_pair).filename
    return config.hitran_species.cia_filename


def load_requested_cia_dataset(args: argparse.Namespace, config: SpectroscopyConfig):
    cia_filename = _resolve_self_component_filename(args, config)
    if cia_filename is None:
        return None
    return load_cia_dataset(
        cache_dir=args.hitran_dir,
        filename=cia_filename,
        pair=_resolve_cia_pair(args, config),
        refresh=bool(args.refresh_cia),
    )


_MISSING = object()


def compute_requested_absorption_spectrum(
    args: argparse.Namespace,
    *,
    line_db: LineDatabase | None = None,
    cia_dataset=_MISSING,
):
    band, config = _build_band_and_config(args)
    temperature_k = float(args.temperature_k)
    pressure_pa = float(args.pressure_bar) * 1.0e5
    if cia_dataset is _MISSING:
        cia_dataset = load_requested_cia_dataset(args, config)
    line_db = line_db or download_hitran_lines(config, band)
    line_provider = build_line_provider(config, line_db)
    grid = band.grid()
    cia_cross_section_cm2_molecule = None
    if cia_dataset is None:
        cia_dataset, cia_cross_section_cm2_molecule = _resolve_continuum_sources(
            config=config,
            wavenumber_grid_cm1=grid,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
        )
    spectrum = compute_absorption_spectrum_from_sources(
        species_name=config.hitran_species.name,
        wavenumber_grid_cm1=grid,
        temperature_k=temperature_k,
        pressure_pa=pressure_pa,
        line_provider=line_provider,
        cia_dataset=cia_dataset,
        cia_cross_section_cm2_molecule=cia_cross_section_cm2_molecule,
    )
    return band, config, spectrum, line_provider


def compute_requested_transmittance(args: argparse.Namespace):
    if args.path_length_km <= 0.0:
        raise ValueError("path-length-km must be positive")
    _, _, spectrum, line_provider = compute_requested_absorption_spectrum(args)
    transmittance = compute_transmittance_spectrum(
        spectrum=spectrum,
        path_length_m=float(args.path_length_km) * 1000.0,
    )
    return spectrum, transmittance, line_provider


def selected_temperatures(args: argparse.Namespace) -> list[float]:
    values = getattr(args, "temperature_k", [300.0])
    if isinstance(values, (list, tuple)):
        return [float(value) for value in values]
    return [float(values)]


def selected_pressure_bars(args: argparse.Namespace) -> list[float]:
    values = getattr(args, "pressure_bar", [1.0])
    if isinstance(values, (list, tuple)):
        return [float(value) for value in values]
    return [float(values)]


def state_pairs(args: argparse.Namespace) -> list[tuple[float, float]]:
    temperatures = selected_temperatures(args)
    pressures = selected_pressure_bars(args)
    if len(temperatures) != len(pressures):
        raise ValueError("temperature_k and pressure_bar must have the same number of values")
    return list(zip(temperatures, pressures, strict=True))
