"""Runtime configuration for HITRAN spectroscopy helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .hitemp_lines import DEFAULT_HITEMP_TEMPERATURE_RANGE_K
from .molecules import HITRAN_MOLECULES, MOLECULE_IDS

LINE_SOURCES = ("hitran", "hitemp", "exomol")
LINE_ENGINES = ("hapi", "fast", "cpp")
EXOMOL_ENGINES = ("pyexocross", "cpp")  # the first is the default


@dataclass(frozen=True)
class SpectralBandConfig:
    """Configuration for one spectral band on a regular wavenumber grid."""

    name: str
    wavenumber_min_cm1: float
    wavenumber_max_cm1: float
    resolution_cm1: float = 1.0

    def grid(self) -> np.ndarray:
        """Return the wavenumber grid with both endpoints included."""
        if self.resolution_cm1 <= 0:
            raise ValueError("resolution_cm1 must be positive")
        span_cm1 = self.wavenumber_max_cm1 - self.wavenumber_min_cm1
        if span_cm1 < 0:
            raise ValueError("wavenumber_max_cm1 must be >= wavenumber_min_cm1")
        count = int(round(span_cm1 / self.resolution_cm1))
        if not np.isclose(
            span_cm1,
            count * self.resolution_cm1,
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError(
                "wavenumber range must be an integer multiple of resolution_cm1 "
                "to produce an endpoint-inclusive grid"
            )
        return self.wavenumber_min_cm1 + np.arange(count + 1, dtype=np.float64) * self.resolution_cm1


@dataclass(frozen=True)
class HitranSpecies:
    """Resolved metadata for one molecular species.

    A species found in ExoMol only has a made-up molecule id and no HITRAN isotopologues.
    """

    name: str
    molecule_id: int
    isotopologue_ids: tuple[int, ...]
    cia_filename: str | None = None

    @property
    def line_table_prefix(self) -> str:
        """Return the cache prefix used for the species line table."""
        return f"{self.name.lower().replace('+', '_p').replace('-', '_')}_lines"

    @property
    def in_hitran(self) -> bool:
        """Return whether HITRAN has this species."""
        return bool(self.isotopologue_ids)

    @property
    def cia_pair(self) -> str:
        """Return the self-broadening CIA pair name."""
        return f"{self.name}-{self.name}"


@dataclass(frozen=True)
class HitranCiaPair:
    """Resolved HITRAN CIA metadata for one collisional pair."""

    pair: str
    filename: str


def _normalize_cia_pair_name(pair: str) -> str:
    return "-".join(part.strip().upper() for part in str(pair).split("-") if part.strip())


_HITRAN_CIA_PAIRS_BY_NAME: dict[str, HitranCiaPair] = {
    # Default file for each pair of HITRAN CIA (https://hitran.org/cia/): the main-set
    # file, except for CH4-CH4, which is only in the alternate set.
    "CH4-CH4": HitranCiaPair(pair="CH4-CH4", filename="CH4-CH4_2011.cia"),
    "CH4-HE": HitranCiaPair(pair="CH4-He", filename="CH4-He_2018.cia"),
    "CO2-AR": HitranCiaPair(pair="CO2-Ar", filename="CO2-Ar_2021.cia"),
    "CO2-CH4": HitranCiaPair(pair="CO2-CH4", filename="CO2-CH4_2024.cia"),
    "CO2-CO2": HitranCiaPair(pair="CO2-CO2", filename="CO2-CO2_2024.cia"),
    "CO2-H2": HitranCiaPair(pair="CO2-H2", filename="CO2-H2_2024.cia"),
    "CO2-H2O": HitranCiaPair(pair="CO2-H2O", filename="CO2-H2O_2024.cia"),
    "CO2-HE": HitranCiaPair(pair="CO2-He", filename="CO2-He_2018.cia"),
    # The main set has only spin-state-specific H2-CH4 files; equilibrium H2 by default.
    "H2-CH4": HitranCiaPair(pair="H2-CH4", filename="H2-CH4_eq_2011.cia"),
    "H2-H": HitranCiaPair(pair="H2-H", filename="H2-H_2011.cia"),
    "H2-H2": HitranCiaPair(pair="H2-H2", filename="H2-H2_2011.cia"),
    "H2-HE": HitranCiaPair(pair="H2-He", filename="H2-He_2011.cia"),
    "HE-H": HitranCiaPair(pair="He-H", filename="He-H_2011.cia"),
    "N2-AIR": HitranCiaPair(pair="N2-Air", filename="N2-air_2018.cia"),
    "N2-AR": HitranCiaPair(pair="N2-Ar", filename="N2-Ar_2024.cia"),
    "N2-CH4": HitranCiaPair(pair="N2-CH4", filename="N2-CH4_2024.cia"),
    "N2-H2": HitranCiaPair(pair="N2-H2", filename="N2-H2_2024.cia"),
    "N2-H2O": HitranCiaPair(pair="N2-H2O", filename="N2-H2O_2018.cia"),
    "N2-HE": HitranCiaPair(pair="N2-He", filename="N2-He_2018.cia"),
    "N2-N2": HitranCiaPair(pair="N2-N2", filename="N2-N2_2021.cia"),
    "O2-AIR": HitranCiaPair(pair="O2-Air", filename="O2-air_2024.cia"),
    "O2-CO2": HitranCiaPair(pair="O2-CO2", filename="O2-CO2_2024.cia"),
    "O2-N2": HitranCiaPair(pair="O2-N2", filename="O2-N2_2024.cia"),
    "O2-O2": HitranCiaPair(pair="O2-O2", filename="O2-O2_2024.cia"),
}


_HITRAN_SPECIES_BY_NAME: dict[str, HitranSpecies] = {
    "CO2": HitranSpecies(
        name="CO2",
        molecule_id=2,
        isotopologue_ids=(1, 2, 3, 4, 5, 6, 7),
        cia_filename="CO2-CO2_2024.cia",
    ),
    "H2O": HitranSpecies(
        name="H2O",
        molecule_id=1,
        isotopologue_ids=(1, 2, 3, 4, 5, 6, 7),
        cia_filename=None,
    ),
    "O3": HitranSpecies(
        name="O3",
        molecule_id=3,
        isotopologue_ids=(1, 2, 3, 4, 5),
        cia_filename=None,
    ),
    "CO": HitranSpecies(
        name="CO",
        molecule_id=5,
        isotopologue_ids=(1, 2, 3, 4, 5, 6),
        cia_filename=None,
    ),
    "H2": HitranSpecies(
        name="H2",
        molecule_id=45,
        isotopologue_ids=(1, 2),
        cia_filename="H2-H2_2011.cia",
    ),
    "CH4": HitranSpecies(
        name="CH4",
        molecule_id=6,
        isotopologue_ids=(1, 2, 3, 4),
        cia_filename="CH4-CH4_2011.cia",
    ),
    "O2": HitranSpecies(
        name="O2",
        molecule_id=7,
        isotopologue_ids=(1, 2, 3),
        cia_filename="O2-O2_2024.cia",
    ),
    "NH3": HitranSpecies(
        name="NH3",
        molecule_id=11,
        isotopologue_ids=(1, 2),
        cia_filename=None,
    ),
    "N2": HitranSpecies(
        name="N2",
        molecule_id=22,
        isotopologue_ids=(1, 2),
        cia_filename="N2-N2_2021.cia",
    ),
    "H2S": HitranSpecies(
        name="H2S",
        molecule_id=31,
        isotopologue_ids=(1, 2, 3),
        cia_filename=None,
    ),
}

_HITRAN_SPECIES_BY_NAME = {
    **{
        name.upper(): HitranSpecies(
            name=name,
            molecule_id=molecule_id,
            isotopologue_ids=tuple(range(1, HITRAN_MOLECULES.get(name, (0, 0))[1] + 1)),
        )
        for name, molecule_id in MOLECULE_IDS.items()
    },
    **_HITRAN_SPECIES_BY_NAME,
}

# HAPI's spellings of the ions.
_SPECIES_ALIASES = {"NOP": "NO+", "H3P": "H3+"}

_USER_BROADENER_CANONICAL_NAMES: dict[str, str] = {
    "AIR": "air",
    "SELF": "self",
    "H2": "H2",
    "H2S": "H2S",
    "HE": "He",
    "NH3": "NH3",
    "CO2": "CO2",
}

_HAPI_BROADENER_KEYS: dict[str, str] = {
    "air": "air",
    "self": "self",
    "H2": "h2",
    "He": "he",
    "CO2": "co2",
}


def resolve_hitran_cia_pair(pair: str) -> HitranCiaPair:
    """Resolve a supported HITRAN CIA pair by name, allowing reversed order."""
    key = _normalize_cia_pair_name(pair)
    resolved = _HITRAN_CIA_PAIRS_BY_NAME.get(key)
    if resolved is not None:
        return resolved
    parts = key.split("-")
    if len(parts) == 2:
        reversed_key = f"{parts[1]}-{parts[0]}"
        resolved = _HITRAN_CIA_PAIRS_BY_NAME.get(reversed_key)
        if resolved is not None:
            return resolved
    supported = ", ".join(sorted(metadata.pair for metadata in _HITRAN_CIA_PAIRS_BY_NAME.values()))
    raise ValueError(f"Unsupported CIA pair {pair!r}. Supported pairs: {supported}.")


def resolve_hitran_cia_filename(*, pair: str, model: str = "auto", state: str = "eq") -> HitranCiaPair:
    """Resolve a HITRAN CIA filename for an optional H2-pair vintage/state override."""
    resolved_pair = _normalize_cia_pair_name(pair)
    model_key = str(model).strip().lower()
    state_key = str(state).strip().lower()
    if model_key == "auto":
        return resolve_hitran_cia_pair(pair)
    if model_key == "2011":
        if resolved_pair == "H2-H2":
            return HitranCiaPair(pair="H2-H2", filename="H2-H2_2011.cia")
        if resolved_pair in {"H2-HE", "HE-H2"}:
            return HitranCiaPair(pair="H2-He", filename="H2-He_2011.cia")
        if resolved_pair in {"H2-CH4", "CH4-H2"}:
            if state_key == "eq":
                return HitranCiaPair(pair="H2-CH4", filename="H2-CH4_eq_2011.cia")
            if state_key == "nm":
                return HitranCiaPair(pair="H2-CH4", filename="H2-CH4_norm_2011.cia")
            raise ValueError(f"Unsupported HITRAN CIA state {state!r}. Supported states: eq, nm.")
        raise ValueError(f"No HITRAN {model_key} CIA file is configured for pair {pair!r}.")
    if model_key == "2018":
        if resolved_pair != "H2-H2":
            raise ValueError(f"No HITRAN {model_key} CIA file is configured for pair {pair!r}.")
        if state_key == "eq":
            return HitranCiaPair(pair="H2-H2", filename="H2-H2_eq_2018.cia")
        if state_key == "nm":
            return HitranCiaPair(pair="H2-H2", filename="H2-H2_norm_2018.cia")
        raise ValueError(f"Unsupported HITRAN CIA state {state!r}. Supported states: eq, nm.")
    raise ValueError(f"Unsupported HITRAN CIA model {model!r}. Supported values: auto, 2011, 2018.")


def cia_database_for_model(model: str) -> str:
    """Return the CIA backend implied by one CLI model selector."""
    model_key = str(model).strip().lower()
    if model_key in {"auto", "2011", "2018"}:
        return "hitran"
    if model_key in {"xiz", "orton"}:
        return "orton_xiz"
    raise ValueError(f"Unsupported CIA model {model!r}. Supported values: auto, 2011, 2018, xiz, orton.")


def supported_hitran_cia_pairs() -> tuple[HitranCiaPair, ...]:
    """Return the built-in HITRAN CIA pair metadata."""
    return tuple(_HITRAN_CIA_PAIRS_BY_NAME[key] for key in sorted(_HITRAN_CIA_PAIRS_BY_NAME))


def supported_hitran_species_names() -> tuple[str, ...]:
    """Return the names of all species with lines in HITRAN or ExoMol."""
    return tuple(sorted(species.name for species in _HITRAN_SPECIES_BY_NAME.values()))


def parse_broadening_composition(value: str | Mapping[str, float] | None) -> dict[str, float] | None:
    """Parse and normalize a line-broadening composition specification."""
    if value is None:
        return None
    entries = value.items() if isinstance(value, Mapping) else _split_broadening_string(value)
    totals: dict[str, float] = {}
    for name, fraction_value in entries:
        broadener_name = _canonical_broadener_name(name)
        try:
            fraction = float(fraction_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid broadening fraction {fraction_value!r} for {name!r}.") from exc
        if fraction < 0.0:
            raise ValueError("broadening fractions must be non-negative")
        totals[broadener_name] = totals.get(broadener_name, 0.0) + fraction
    if not totals:
        raise ValueError("broadening composition must contain at least one BROADENER:FRACTION entry")
    total_fraction = sum(totals.values())
    if total_fraction <= 0.0:
        raise ValueError("broadening fractions must sum to a positive value")
    return {name: fraction / total_fraction for name, fraction in totals.items()}


def resolve_broadening_diluent(
    absorber_species: str,
    composition: str | Mapping[str, float] | None,
) -> dict[str, float]:
    """Resolve a user-facing broadening composition into HAPI Diluent keys."""
    parsed = parse_broadening_composition(composition)
    if parsed is None:
        return {"self": 1.0}
    absorber = resolve_hitran_species(absorber_species).name
    diluent: dict[str, float] = {}
    for broadener_name, fraction in parsed.items():
        if broadener_name == absorber:
            key = "self"
        else:
            key = _HAPI_BROADENER_KEYS.get(broadener_name, str(broadener_name).strip().lower())
        diluent[key] = diluent.get(key, 0.0) + float(fraction)
    return diluent


def _split_broadening_string(value: str) -> tuple[tuple[str, str], ...]:
    entries: list[tuple[str, str]] = []
    for chunk in str(value).split(","):
        piece = chunk.strip()
        if not piece:
            continue
        name, sep, fraction_text = piece.partition(":")
        if not sep:
            raise ValueError("broadening entries must have the form BROADENER:FRACTION")
        entries.append((name.strip(), fraction_text.strip()))
    return tuple(entries)


def _canonical_broadener_name(name: object) -> str:
    text = str(name).strip()
    if not text:
        raise ValueError("broadening species names must be non-empty")
    upper = text.upper()
    if upper in _USER_BROADENER_CANONICAL_NAMES:
        return _USER_BROADENER_CANONICAL_NAMES[upper]
    try:
        return resolve_hitran_species(text).name
    except ValueError:
        return text


def resolve_hitran_species(name: str) -> HitranSpecies:
    """Resolve a HITRAN or ExoMol species by name, ignoring case."""
    key = str(name).strip().upper()
    key = _SPECIES_ALIASES.get(key, key)
    try:
        return _HITRAN_SPECIES_BY_NAME[key]
    except KeyError as exc:
        supported = ", ".join(supported_hitran_species_names())
        raise ValueError(f"Unsupported species {name!r}. Supported species: {supported}.") from exc


@dataclass(frozen=True)
class SpectroscopyConfig:
    """Configuration shared by single-state spectroscopy calculations.

    Set ``refresh_hitran=True`` after replacing local HITEMP source files.
    With no HITEMP temperatures configured, the unpruned parent is screened at
    evaluation time; explicit temperatures enumerate supported evaluation points.
    """

    output_path: Path
    hitran_cache_dir: Path
    species_name: str = "CO2"
    isotopologue_ids: tuple[int, ...] | None = None
    broadening_composition: dict[str, float] | str | None = None
    refresh_hitran: bool = False
    min_line_strength: float = 1.0e-27
    line_source: str = "hitran"
    hitemp_dir: Path | None = None
    hitemp_temperatures_k: tuple[float, ...] | None = None
    line_engine: str = "hapi"
    exomol_dir: Path | None = None
    exomol_engine: str = EXOMOL_ENGINES[0]

    def __post_init__(self) -> None:
        if self.line_engine not in LINE_ENGINES:
            raise ValueError(f"line_engine must be one of {LINE_ENGINES}, got {self.line_engine!r}")
        if self.exomol_engine not in EXOMOL_ENGINES:
            raise ValueError(f"exomol_engine must be one of {EXOMOL_ENGINES}, got {self.exomol_engine!r}")
        if self.line_source not in LINE_SOURCES:
            raise ValueError(f"line_source must be one of {LINE_SOURCES}, got {self.line_source!r}")
        if self.line_source == "hitemp" and self.hitemp_dir is None:
            raise ValueError("hitemp_dir is required when line_source='hitemp'")
        if self.line_source == "hitran" and not self.hitran_species.in_hitran:
            raise ValueError(f"HITRAN has no {self.hitran_species.name} lines; use an ExoMol line list.")
        if self.line_source == "exomol":
            if self.exomol_dir is None:
                raise ValueError("exomol_dir is required when line_source='exomol'")
            if self.line_engine == "hapi":
                raise ValueError("ExoMol lines need line_engine='fast' or 'cpp'")

    @property
    def hitran_species(self) -> HitranSpecies:
        """Return the resolved HITRAN species metadata."""
        return resolve_hitran_species(self.species_name)

    @property
    def molecule_id(self) -> int:
        """Return the HITRAN molecule id for the selected species."""
        return self.hitran_species.molecule_id

    @property
    def cia_pair(self) -> str:
        """Return the configured self-CIA pair name."""
        return self.hitran_species.cia_pair

    @property
    def cia_filename(self) -> str:
        """Return the configured CIA filename for the selected species."""
        cia_filename = self.hitran_species.cia_filename
        if cia_filename is None:
            raise ValueError(f"No CIA file is configured for species {self.hitran_species.name}.")
        return cia_filename

    def resolved_isotopologue_ids(self) -> tuple[int, ...]:
        """Return the active local isotopologue ids for the selected species."""
        if self.isotopologue_ids is None:
            return self.hitran_species.isotopologue_ids
        return tuple(int(value) for value in self.isotopologue_ids)

    def resolved_broadening_composition(self) -> dict[str, float] | None:
        """Return the normalized user-facing broadening composition."""
        return parse_broadening_composition(self.broadening_composition)

    def resolved_line_diluent(self) -> dict[str, float]:
        """Return the HAPI Diluent mapping for the selected absorber."""
        return resolve_broadening_diluent(self.hitran_species.name, self.broadening_composition)

    def resolved_line_table_name(self, band: SpectralBandConfig) -> str:
        """Return a cache-stable HITRAN table name keyed by spectral bounds."""
        lower = band.wavenumber_min_cm1
        upper = band.wavenumber_max_cm1
        lower_tag = str(int(round(lower)))
        upper_tag = str(int(round(upper)))
        name = f"{self.hitran_species.line_table_prefix}_{lower_tag}_{upper_tag}"
        if self.line_source == "hitemp":
            tmin, tmax = self.resolved_hitemp_temperature_range_k()
            name += f"_hitemp_{int(round(tmin))}_{int(round(tmax))}K"
        elif self.line_source == "exomol":
            name += "_exomol"
        return name

    def resolved_hitemp_parent_table_name(self, band: SpectralBandConfig) -> str:
        """Return the temperature-independent HITEMP table that per-run tables are screened from."""
        return self.resolved_line_table_name(band).rsplit("_", 2)[0]

    def resolved_hitemp_temperatures_k(self) -> tuple[float, ...]:
        """Return the configured evaluation points, or the unpruned parent's default bounds.

        Explicit temperatures enumerate supported points; they do not imply support between them.
        """
        return tuple(sorted(float(item) for item in self.hitemp_temperatures_k or DEFAULT_HITEMP_TEMPERATURE_RANGE_K))

    def resolved_hitemp_temperature_range_k(self) -> tuple[float, float]:
        """Return the bounds of the configured points or default parent support."""
        temperatures = self.resolved_hitemp_temperatures_k()
        return temperatures[0], temperatures[-1]

    def resolved_hitemp_parent_temperature_range_k(self) -> tuple[float, float]:
        """Return the parent table's support bounds, widened to cover this run if needed."""
        tmin, tmax = self.resolved_hitemp_temperature_range_k()
        default_min, default_max = DEFAULT_HITEMP_TEMPERATURE_RANGE_K
        return min(tmin, default_min), max(tmax, default_max)

    def ensure_directories(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.hitran_cache_dir.mkdir(parents=True, exist_ok=True)
