"""Molecules of the HITRAN and ExoMol databases, their isotopologues, masses and abundances.

HITRAN molecule and isotopologue ids follow HAPI. ExoMol names follow https://www.exomol.com/exomol.all
(version 20261107). Isotopologues without a HITRAN id are numbered from 101, and molecules without one
from 1001; their masses and terrestrial abundances come from the NIST table of isotopic compositions,
except that hydrogen has the D/H ratio of ocean water, as in HITRAN.
"""

from __future__ import annotations

import importlib
import re
from math import factorial


# HITRAN name -> (molecule id, number of isotopologues).
HITRAN_MOLECULES: dict[str, tuple[int, int]] = {
    "H2O": (1, 7),
    "CO2": (2, 12),
    "O3": (3, 5),
    "N2O": (4, 5),
    "CO": (5, 6),
    "CH4": (6, 4),
    "O2": (7, 3),
    "NO": (8, 3),
    "SO2": (9, 4),
    "NO2": (10, 3),
    "NH3": (11, 2),
    "HNO3": (12, 2),
    "OH": (13, 3),
    "HF": (14, 2),
    "HCl": (15, 4),
    "HBr": (16, 4),
    "HI": (17, 2),
    "ClO": (18, 2),
    "OCS": (19, 6),
    "H2CO": (20, 3),
    "HOCl": (21, 2),
    "N2": (22, 2),
    "HCN": (23, 3),
    "CH3Cl": (24, 2),
    "H2O2": (25, 1),
    "C2H2": (26, 3),
    "C2H6": (27, 2),
    "PH3": (28, 1),
    "COF2": (29, 2),
    "SF6": (30, 1),
    "H2S": (31, 3),
    "HCOOH": (32, 2),
    "HO2": (33, 1),
    "O": (34, 1),
    "ClONO2": (35, 2),
    "NO+": (36, 1),
    "HOBr": (37, 2),
    "C2H4": (38, 2),
    "CH3OH": (39, 1),
    "CH3Br": (40, 2),
    "CH3CN": (41, 1),
    "CF4": (42, 1),
    "C4H2": (43, 1),
    "HC3N": (44, 1),
    "H2": (45, 2),
    "CS": (46, 4),
    "SO3": (47, 1),
    "C2N2": (48, 1),
    "COCl2": (49, 2),
    "SO": (50, 3),
    "CH3F": (51, 2),
    "GeH4": (52, 5),
    "CS2": (53, 4),
    "CH3I": (54, 1),
    "NF3": (55, 1),
    "H3+": (56, 1),
    "CH3": (57, 1),
    "S2": (58, 1),
    "COFCl": (59, 2),
    "HONO": (60, 1),
    "ClNO2": (61, 2),
}

# ExoMol molecule -> {isotopologue as named in ExoMol files: isotopologue id}.
EXOMOL_ISOTOPOLOGUES: dict[str, dict[str, int]] = {
    "AlCl": {"27Al-35Cl": 101, "27Al-37Cl": 102},
    "AlF": {"27Al-19F": 101},
    "AlH": {"27Al-1H": 101, "27Al-2H": 102},
    "AlO": {"26Al-16O": 101, "27Al-16O": 102, "27Al-17O": 103, "27Al-18O": 104},
    "AsH3": {"75As-1H3": 101},
    "BeH": {"9Be-1H": 101, "9Be-2H": 102, "9Be-3H": 103},
    "BH": {"10B-1H": 101, "10B-2H": 102, "10B-3H": 103, "11B-1H": 104, "11B-2H": 105, "11B-3H": 106},
    "C2": {"12C-13C": 101, "12C2": 102, "13C2": 103},
    "C2H2": {"12C2-1H2": 1},
    "C2H4": {"12C2-1H4": 1},
    "C3": {"12C-12C-13C": 101, "12C-13C-12C": 102, "12C3": 103},
    "CaCl": {"40Ca-35Cl": 101, "40Ca-37Cl": 102},
    "CaF": {"40Ca-19F": 101, "42Ca-19F": 102, "43Ca-19F": 103, "44Ca-19F": 104, "46Ca-19F": 105, "48Ca-19F": 106},
    "CaH": {"40Ca-1H": 101},
    "CaO": {"40Ca-16O": 101},
    "CaOH": {"40Ca-16O-1H": 101},
    "CH": {"12C-1H": 101, "13C-1H": 102},
    "CH3": {"12C-1H3": 1},
    "CH3Cl": {"12C-1H3-35Cl": 1, "12C-1H3-37Cl": 2},
    "CH3F": {"12C-1H3-19F": 1},
    "CH4": {"12C-1H4": 1, "13C-1H4": 2},
    "CH+": {"12C-1H_p": 101, "13C-1H_p": 102},
    "cis-P2H2": {"cis-31P2-1H2": 101},
    "CN": {"12C-14N": 101, "12C-15N": 102, "13C-14N": 103, "13C-15N": 104},
    "CO": {"12C-16O": 1, "13C-16O": 2, "12C-18O": 3, "12C-17O": 4, "13C-18O": 5, "13C-17O": 6},
    "CO2": {
        "12C-16O2": 1, "13C-16O2": 2, "16O-12C-18O": 3, "16O-12C-17O": 4, "16O-13C-18O": 5, "16O-13C-17O": 6,
        "12C-18O2": 7, "12C-17O2": 9, "13C-17O2": 12, "13C-18O2": 10, "17O-12C-18O": 8, "17O-13C-18O": 11,
    },
    "CP": {"12C-31P": 101},
    "CrH": {"52Cr-1H": 101},
    "CS": {
        "12C-32S": 1, "12C-33S": 4, "12C-34S": 2, "12C-36S": 101, "13C-32S": 3, "13C-33S": 102,
        "13C-34S": 103, "13C-36S": 104,
    },
    "FeH": {"56Fe-1H": 101},
    "H2": {"1H2": 1, "1H-2H": 2},
    "H2CO": {"1H2-12C-16O": 1},
    "H2CS": {"1H2-12C-32S": 101},
    "H2O": {"1H2-16O": 1, "1H2-18O": 2, "1H2-17O": 3, "1H-2H-16O": 4, "1H2-15O": 101},
    "H2O2": {"1H2-16O2": 1},
    "H2S": {"1H2-32S": 1, "1H2-34S": 2, "1H2-33S": 3},
    "H2+": {"1H-2H_p": 101},
    "H3O+": {"1H3-16O_p": 101},
    "H3+": {"1H2-2H_p": 101, "1H3_p": 1, "2H2-1H_p": 102, "2H3_p": 103},
    "HBO": {"1H-10B-16O": 101, "1H-11B-16O": 102},
    "HBr": {"1H-79Br": 1},
    "HCl": {"1H-35Cl": 1, "1H-37Cl": 2, "2H-35Cl": 3, "2H-37Cl": 4},
    "HCN": {"1H-12C-14N": 1},
    "HeH+": {"3He-1H_p": 101, "3He-2H_p": 102, "4He-1H_p": 103, "4He-2H_p": 104},
    "HF": {"1H-19F": 1},
    "HNO3": {"1H-14N-16O3": 1},
    "KCl": {"39K-35Cl": 101, "39K-37Cl": 102, "41K-35Cl": 103, "41K-37Cl": 104},
    "KF": {"39K-19F": 101, "41K-19F": 102},
    "KH": {"39K-1H": 101, "40K-1H": 102, "41K-1H": 103},
    "KOH": {"39K-16O-1H": 101},
    "LaO": {"139La-16O": 101},
    "LiCl": {"6Li-35Cl": 101, "6Li-37Cl": 102, "7Li-35Cl": 103, "7Li-37Cl": 104},
    "LiF": {"6Li-19F": 101, "7Li-19F": 102},
    "LiH": {"7Li-1H": 101},
    "LiH+": {"7Li-1H_p": 101},
    "LiOH": {"6Li-16O-1H": 101, "7Li-16O-1H": 102},
    "MgF": {"24Mg-19F": 101, "25Mg-19F": 102, "26Mg-19F": 103},
    "MgH": {"24Mg-1H": 101, "25Mg-1H": 102, "26Mg-1H": 103},
    "MgO": {"24Mg-16O": 101, "24Mg-17O": 102, "24Mg-18O": 103, "25Mg-16O": 104, "26Mg-16O": 105},
    "N2": {"14N2": 1},
    "N2O": {"14N-15N-16O": 2, "14N2-16O": 1, "14N2-17O": 5, "14N2-18O": 4, "15N-14N-16O": 3},
    "NaCl": {"23Na-35Cl": 101, "23Na-37Cl": 102},
    "NaF": {"23Na-19F": 101},
    "NaH": {"23Na-1H": 101, "23Na-2H": 102},
    "NaO": {"23Na-16O": 101},
    "NaOH": {"23Na-16O-1H": 101},
    "NH": {"14N-1H": 101, "14N-2H": 102, "15N-1H": 103, "15N-2H": 104},
    "NH3": {"14N-1H3": 1, "15N-1H3": 2, "14N-1H2-2H": 101, "14N-2H2-1H": 102},
    "NiH": {"58Ni-1H": 101, "58Ni-2H": 102, "60Ni-1H": 103, "62Ni-1H": 104},
    "NO": {"14N-16O": 1},
    "NO+": {"14N-16O_p": 1},
    "NS": {"14N-32S": 101, "14N-33S": 102, "14N-34S": 103, "14N-36S": 104, "15N-32S": 105},
    "O2": {"16O2": 1, "16O-17O": 3, "16O-18O": 2},
    "OCS": {"16O-12C-32S": 1},
    "OH": {"16O-1H": 1},
    "OH+": {"16O-1H_p": 101},
    "PF3": {"31P-19F3": 101},
    "PH": {"31P-1H": 101},
    "PH3": {"31P-1H3": 1},
    "PN": {"31P-14N": 101, "31P-15N": 102},
    "PO": {"31P-16O": 101},
    "PS": {"31P-32S": 101},
    "S2": {"32S2": 1},
    "ScH": {"45Sc-1H": 101},
    "ScO": {"45Sc-16O": 101},
    "SH": {"32S-1H": 101, "32S-2H": 102, "33S-1H": 103, "34S-1H": 104, "36S-1H": 105},
    "SiH": {"28Si-1H": 101, "28Si-2H": 102, "29Si-1H": 103, "30Si-1H": 104},
    "SiH2": {"28Si-1H2": 101},
    "SiH4": {"28Si-1H4": 101},
    "SiN": {"28Si-14N": 101, "28Si-15N": 102, "29Si-14N": 103, "30Si-14N": 104},
    "SiO": {"28Si-16O": 101},
    "SiO2": {"28Si-16O2": 101},
    "SiS": {
        "28Si-32S": 101, "28Si-33S": 102, "28Si-34S": 103, "28Si-36S": 104, "29Si-32S": 105, "29Si-33S": 106,
        "29Si-34S": 107, "29Si-36S": 108, "30Si-32S": 109, "30Si-33S": 110, "30Si-34S": 111, "30Si-36S": 112,
    },
    "SO": {"32S-16O": 1},
    "SO2": {"32S-16O2": 1},
    "SO3": {"32S-16O3": 1},
    "TiH": {"48Ti-1H": 101},
    "TiO": {"46Ti-16O": 101, "47Ti-16O": 102, "48Ti-16O": 103, "49Ti-16O": 104, "50Ti-16O": 105},
    "trans-P2H2": {"trans-31P2-1H-2H": 101, "trans-31P2-1H2": 102},
    "VO": {"51V-16O": 101},
    "YO": {"89Y-16O": 101, "89Y-17O": 102, "89Y-18O": 103},
    "ZrO": {"90Zr-16O": 101, "91Zr-16O": 102, "92Zr-16O": 103, "93Zr-16O": 104, "94Zr-16O": 105, "96Zr-16O": 106},
    "O3": {"16O3": 1},
}

# Nuclide -> (mass in g/mol, terrestrial abundance; 0 if it does not occur naturally).
NUCLIDES: dict[str, tuple[float, float]] = {
    "26Al": (25.98689186, 0.0),
    "27Al": (26.98153853, 1.0),
    "75As": (74.92159457, 1.0),
    "10B": (10.01293695, 0.199),
    "11B": (11.00930536, 0.801),
    "9Be": (9.012183065, 1.0),
    "79Br": (78.9183376, 0.5069),
    "12C": (12.0, 0.9893),
    "13C": (13.00335483507, 0.0107),
    "40Ca": (39.962590863, 0.96941),
    "42Ca": (41.95861783, 0.00647),
    "43Ca": (42.95876644, 0.00135),
    "44Ca": (43.95548156, 0.02086),
    "46Ca": (45.953689, 4e-05),
    "48Ca": (47.95252276, 0.00187),
    "35Cl": (34.968852682, 0.7576),
    "37Cl": (36.965902602, 0.2424),
    "52Cr": (51.94050623, 0.83789),
    "19F": (18.99840316273, 1.0),
    "56Fe": (55.93493633, 0.91754),
    "1H": (1.00782503223, 0.99984426),
    "2H": (2.01410177812, 0.00015574),
    "3H": (3.0160492779, 0.0),
    "3He": (3.0160293201, 1.34e-06),
    "4He": (4.00260325413, 0.99999866),
    "39K": (38.9637064864, 0.932581),
    "40K": (39.963998166, 0.000117),
    "41K": (40.9618252579, 0.067302),
    "139La": (138.9063563, 0.9991119),
    "6Li": (6.0151228874, 0.0759),
    "7Li": (7.0160034366, 0.9241),
    "24Mg": (23.985041697, 0.7899),
    "25Mg": (24.985836976, 0.1),
    "26Mg": (25.982592968, 0.1101),
    "14N": (14.00307400443, 0.99636),
    "15N": (15.00010889888, 0.00364),
    "23Na": (22.989769282, 1.0),
    "58Ni": (57.93534241, 0.68077),
    "60Ni": (59.93078588, 0.26223),
    "62Ni": (61.92834537, 0.036346),
    "15O": (15.00306562, 0.0),
    "16O": (15.99491461957, 0.99757),
    "17O": (16.9991317565, 0.00038),
    "18O": (17.99915961286, 0.00205),
    "31P": (30.97376199842, 1.0),
    "32S": (31.9720711744, 0.9499),
    "33S": (32.9714589098, 0.0075),
    "34S": (33.967867004, 0.0425),
    "36S": (35.96708071, 0.0001),
    "45Sc": (44.95590828, 1.0),
    "28Si": (27.97692653465, 0.92223),
    "29Si": (28.9764946649, 0.04685),
    "30Si": (29.973770136, 0.03092),
    "46Ti": (45.95262772, 0.0825),
    "47Ti": (46.95175879, 0.0744),
    "48Ti": (47.94794198, 0.7372),
    "49Ti": (48.94786568, 0.0541),
    "50Ti": (49.94478689, 0.0518),
    "51V": (50.94395704, 0.9975),
    "89Y": (88.9058403, 1.0),
    "90Zr": (89.9046977, 0.5145),
    "91Zr": (90.9056396, 0.1122),
    "92Zr": (91.9050347, 0.1715),
    "93Zr": (92.9064699, 0.0),
    "94Zr": (93.9063108, 0.1738),
    "96Zr": (95.9082714, 0.028),
}


# Nuclides in inequivalent positions, which the count in _arrangements cannot tell apart.
_ARRANGEMENTS = {"12C-12C-13C": 2, "12C-13C-12C": 1, "14N-15N-16O": 1, "15N-14N-16O": 1}


def _molecule_ids() -> dict[str, int]:
    ids = {name: molecule_id for name, (molecule_id, _) in HITRAN_MOLECULES.items()}
    extra = [name for name in EXOMOL_ISOTOPOLOGUES if name not in ids]
    return {**ids, **{name: 1001 + index for index, name in enumerate(extra)}}


MOLECULE_IDS: dict[str, int] = _molecule_ids()
_NAMES = {molecule_id: name for name, molecule_id in MOLECULE_IDS.items()}


def nuclides(isotopologue: str) -> list[tuple[str, int]]:
    """Return the (nuclide, count) entries of an ExoMol isotopologue name such as ``12C-16O2``."""
    text = re.sub(r"^(cis|trans)-|_[pn]$", "", isotopologue)
    parts = [re.fullmatch(r"(\d+[A-Z][a-z]?)(\d*)", part) for part in text.split("-")]
    if None in parts:
        raise ValueError(f"Cannot read isotopologue name {isotopologue!r}.")
    return [(part[1], int(part[2] or 1)) for part in parts]


def _arrangements(isotopologue: str) -> int:
    """Return in how many equivalent ways the nuclides of each element can be placed."""
    if isotopologue in _ARRANGEMENTS:
        return _ARRANGEMENTS[isotopologue]
    counts: dict[str, dict[str, int]] = {}
    for nuclide, count in nuclides(isotopologue):
        element = counts.setdefault(nuclide.lstrip("0123456789"), {})
        element[nuclide] = element.get(nuclide, 0) + count
    result = 1
    for element in counts.values():
        result *= factorial(sum(element.values()))
        for count in element.values():
            result //= factorial(count)
    return result


def natural_abundance(isotopologue: str) -> float:
    """Return the terrestrial abundance of an ExoMol isotopologue from its nuclides."""
    result = float(_arrangements(isotopologue))
    for nuclide, count in nuclides(isotopologue):
        result *= NUCLIDES[nuclide][1] ** count
    return result


def _own_isotopologue(molecule_id: int, isotopologue_id: int) -> str | None:
    """Return the ExoMol name of an isotopologue that HITRAN does not number."""
    if molecule_id <= 1000 and isotopologue_id <= 100:
        return None
    names = EXOMOL_ISOTOPOLOGUES[_NAMES[molecule_id]]
    return next(name for name, value in names.items() if value == isotopologue_id)


def abundance(molecule_id: int, isotopologue_id: int) -> float:
    """Return HITRAN's abundance, or the natural one for isotopologues outside HITRAN."""
    name = _own_isotopologue(molecule_id, isotopologue_id)
    if name is None:
        return float(importlib.import_module("hapi").abundance(molecule_id, isotopologue_id))
    return natural_abundance(name)


def molecular_mass(molecule_id: int, isotopologue_id: int) -> float:
    """Return HITRAN's mass in g/mol, or the sum of nuclide masses for isotopologues outside HITRAN."""
    name = _own_isotopologue(molecule_id, isotopologue_id)
    if name is None:
        return float(importlib.import_module("hapi").molecularMass(molecule_id, isotopologue_id))
    return sum(count * NUCLIDES[nuclide][0] for nuclide, count in nuclides(name))
