"""
Generate LAMMPS data files for ligand-coated nanocrystals (NCs) above a
lipid monolayer.

Each input xyz file must contain, in this order:

1. ``n_ncs`` NC units. Each unit is ``NC_ATOMS`` NC atoms followed by
   ``LIGANDS_PER_NC`` lead oleate ligands of ``LIGAND_ATOMS`` atoms each
   (the output layout of ``generate_ncs.py``).
2. A monolayer of identical lipid molecules (DPPC, DMPC, or DLPC).

For every xyz file the script assigns force-field labels, builds the bond,
angle and dihedral lists, and writes ``<name>.data``. Files are processed
in parallel, one process per file. The xyz files must have the lipid molecule
name in the filename.

Usage
-----
    python write_input_file.py                    # every .xyz in the cwd
    python write_input_file.py a.xyz b.xyz -w 4   # chosen files, 4 workers

Requires ``smrff_parameters.txt`` and ``bonding_parameters.txt`` in a directory
named ``parameters`` next to this script (or the directory given with
``--parameters-dir``).

Please note that this text file generation code is hard-coded to work with the three
molecule types listed above, as well as oleic acid ligands on the nanocrystal surfaces.
To use different molecules, significant changes must be made to the code in order for
it to work properly.
"""

import argparse
import glob
import logging
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from squid import files

logger = logging.getLogger(__name__)

# Directory holding the parameter files, next to this script, so the script
# works from any working directory.
PARAMETERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters")
SMRFF_FILE = "smrff_parameters.txt"
BONDING_PARAMS_FILE = "bonding_parameters.txt"

# NC unit layout (see module docstring). The defaults describe the 4848-atom
# PbS NC with 100 Pb ions replaced by lead oleate ligands: 4748 NC atoms
# plus 100 * 21 ligand atoms = 6848 atoms per unit. Change these if the
# NC size or ligand count changes.
NC_ATOMS = 4748
LIGANDS_PER_NC = 100
LIGAND_ATOMS = 21
N_NCS = 2

# Atoms per lipid and index (within the lipid) of the C10 atom that ends the
# first tail. The second tail starts at the following atom.
LIPIDS = {
    "dppc": (50, 34),
    "dmpc": (46, 32),
    "dlpc": (42, 30),
}

# Padding added around the atoms to form the simulation box. The lower z
# bound is not padded.
BOX_PADDING = 20.0

# Allowed deviation from a net charge of zero.
CHARGE_TOLERANCE = 1e-5

# Label of every atom in a lead oleate ligand, in order.
LIGAND_LABELS = (
    ["xPb", "OS", "C", "OC"] + ["CH2"] * 7 + ["CH", "CH"] + ["CH2"] * 7 + ["CH3"]
)

# Order of the atom labels used to look up bond types. This must match the
# order listed in the parameter files (checked in load_parameters).
LABEL_ORDER = [
    "xPb",
    "xS",
    "OS",
    "C",
    "OC",
    "CH2",
    "CH",
    "CH3",
    "N",
    "C1",
    "C2",
    "C3",
    "P",
    "O1",
    "O2",
    "C4",
    "C5",
    "O3",
    "C6",
    "O4",
    "C7",
    "C8",
    "C9",
    "C10",
]
BOND_LABEL_INDEX = {label: i + 1 for i, label in enumerate(LABEL_ORDER)}

# ---------------------------------------------------------------------------
# Force-field parameters
# ---------------------------------------------------------------------------


@dataclass
class Parameters:
    """
    Force-field parameters read from the SMRFF and bonding parameter files.

    Attributes
    ----------
    masses : list of list
        ``[atom_type_id, mass]`` for every atom type, in COULOMB order.
    charges : dict
        Partial charge of every atom label, in COULOMB order.
    bond_types : list of list
        ``[bond_type_id, label_index_1, label_index_2]``, with the label
        indices in increasing order (see ``LABEL_ORDER``).
    bond_coeffs : list of list
        Bond coefficients, one row per bond type, starting with the type id.
    angle_types : list of list
        ``[angle_type_id, atom_type_1, atom_type_2, atom_type_3]``.
    angle_coeffs : list of list
        Angle coefficients, one row per angle type.
    dihedral_types : list of list
        ``[dihedral_type_id, atom_type_1, ..., atom_type_4]``.
    dihedral_coeffs : list of list
        Dihedral coefficients, one row per dihedral type.
    atom_type_ids : dict
        Atom type id (from 1) of every label. Built automatically.
    bond_lookup, angle_lookup, dihedral_lookup : dict
        Maps from the type definitions to the type id. Built automatically.
    """

    masses: list
    charges: dict
    bond_types: list
    bond_coeffs: list
    angle_types: list
    angle_coeffs: list
    dihedral_types: list
    dihedral_coeffs: list
    atom_type_ids: dict = field(init=False)
    bond_lookup: dict = field(init=False)
    angle_lookup: dict = field(init=False)
    dihedral_lookup: dict = field(init=False)

    def __post_init__(self):
        self.atom_type_ids = {label: i + 1 for i, label in enumerate(self.charges)}
        self.bond_lookup = {}
        for type_id, first, second in self.bond_types:
            self.bond_lookup.setdefault((first, second), type_id)
        self.angle_lookup = {tuple(row[1:4]): row[0] for row in self.angle_types}
        self.dihedral_lookup = {tuple(row[1:5]): row[0] for row in self.dihedral_types}


def _parse_value(text):
    """Convert text to an int or float if possible, else return it as is."""
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _check_label_table(text, coulomb_labels, path):
    """
    Check that every source of atom-type order agrees.

    The atom types in the COULOMB section of the SMRFF file define the
    atom type ids written to the data file. This checks them against the
    ``ATOM INDICES AND LABELS`` table at the top of the bonding parameter
    file and against ``LABEL_ORDER``, which is used to look up bond types.

    Parameters
    ----------
    text : str
        Text of the bonding parameter file before the first ``END``.
    coulomb_labels : list of str
        Atom labels in COULOMB order.
    path : str
        Bonding parameter file, for error messages.

    Raises
    ------
    ValueError
        If the table is missing or any order differs.
    """
    lines = [line.split("#")[0].strip() for line in text.strip().split("\n")]
    lines = [line for line in lines if line]
    if not lines or lines[0] != "ATOM INDICES AND LABELS":
        raise ValueError(f"{path} must start with an ATOM INDICES AND LABELS table.")
    rows = [line.split() for line in lines[1:]]
    table_labels = [row[0] for row in rows]
    table_ids = [int(row[1]) for row in rows]
    if table_ids != list(range(1, len(rows) + 1)):
        raise ValueError(f"Atom indices in {path} are not 1, 2, 3, ...")
    for name, labels in (
        ("the bonding file table", table_labels),
        ("LABEL_ORDER", LABEL_ORDER),
    ):
        if labels != coulomb_labels:
            raise ValueError(
                f"Atom type order of {name} differs from the COULOMB "
                f"section: {labels} vs {coulomb_labels}."
            )


def load_parameters(
    parameters_dir=PARAMETERS_DIR,
    smrff_name=SMRFF_FILE,
    bonding_params_name=BONDING_PARAMS_FILE,
):
    """
    Read the force-field parameters.

    Parameters
    ----------
    parameters_dir : str, optional
        Directory containing the two parameter files. Defaults to the
        ``parameters`` directory next to this script.
    smrff_name : str, optional
        Name of the SMRFF parameter file. Atom types, charges and masses
        are read from its COULOMB section, one ``label charge element
        mass`` line each.
    bonding_params_name : str, optional
        Name of the file holding the bond, angle and dihedral definitions
        and parameters. Sections are separated by ``END`` lines and start
        with a header such as ``BOND DEFINITIONS``. Data lines look like
        ``[1, 2.0, 3.5]``; anything after ``#`` is ignored.

    Returns
    -------
    Parameters
        The parsed parameters.

    Raises
    ------
    FileNotFoundError
        If either parameter file is missing from ``parameters_dir``.
    ValueError
        If the COULOMB section is missing or empty.
    """
    smrff_file = os.path.join(parameters_dir, smrff_name)
    bonding_params_file = os.path.join(parameters_dir, bonding_params_name)
    for path in (smrff_file, bonding_params_file):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Parameter file not found: {path}")
    charges, masses = {}, []
    in_coulomb = False
    with open(smrff_file) as handle:
        for line in handle:
            line = line.split("#")[0].strip()
            if line == "COULOMB":
                in_coulomb = True
                continue
            if line == "END" and in_coulomb:
                break
            if in_coulomb and line:
                parts = line.split()
                if len(parts) == 4:
                    charges[parts[0]] = float(parts[1])
                    masses.append([len(masses) + 1, float(parts[3])])
    if not charges:
        raise ValueError(f"No COULOMB section found in {smrff_file}.")
    sections = {
        "BOND DEFINITIONS": [],
        "BOND PARAMETERS": [],
        "ANGLE DEFINITIONS": [],
        "ANGLE PARAMETERS": [],
        "DIHEDRAL DEFINITIONS": [],
        "DIHEDRAL PARAMETERS": [],
    }
    with open(bonding_params_file) as handle:
        content = handle.read()
    blocks = re.split(r"^\s*END\s*$", content, flags=re.MULTILINE)
    _check_label_table(blocks[0], list(charges), bonding_params_file)
    for block in blocks[1:]:
        lines = block.strip().split("\n")
        header = lines[0].strip()
        if header not in sections:
            continue
        for line in lines[1:]:
            line = line.split("#")[0].strip()
            if line.startswith("["):
                items = line.strip("[]").split(",")
                sections[header].append([_parse_value(x) for x in items])
    return Parameters(
        masses=masses,
        charges=charges,
        bond_types=sections["BOND DEFINITIONS"],
        bond_coeffs=sections["BOND PARAMETERS"],
        angle_types=sections["ANGLE DEFINITIONS"],
        angle_coeffs=sections["ANGLE PARAMETERS"],
        dihedral_types=sections["DIHEDRAL DEFINITIONS"],
        dihedral_coeffs=sections["DIHEDRAL PARAMETERS"],
    )


def _layout(n_ncs, nc_atoms, ligands_per_nc):
    """Return (atoms per NC unit, index of the first lipid atom)."""
    unit = nc_atoms + ligands_per_nc * LIGAND_ATOMS
    return unit, n_ncs * unit


def _ligand_starts(n_ncs, nc_atoms, ligands_per_nc):
    """Yield the index of the first atom of every ligand."""
    unit, _ = _layout(n_ncs, nc_atoms, ligands_per_nc)
    for k in range(n_ncs):
        first = k * unit + nc_atoms
        yield from range(first, (k + 1) * unit, LIGAND_ATOMS)


def _lipid_labels(length, chain1_end):
    """
    Return the label of every atom in one lipid molecule.

    Parameters
    ----------
    length : int
        Number of atoms in the lipid.
    chain1_end : int
        Index of the C10 atom that ends the first tail.

    Returns
    -------
    list of str
        Labels, in atom order.
    """
    labels = [
        "N",
        "C1",
        "C1",
        "C1",
        "C2",
        "C3",
        "P",
        "O2",
        "O2",
        "O1",
        "O1",
        "C4",
        "C5",
        "O3",
        "C6",
        "O4",
        "C7",
        "C8",
        "O3",
        "C6",
        "O4",
    ]
    labels += ["C9"] * (chain1_end - 21)
    labels += ["C10", "C7"]
    labels += ["C9"] * (length - 1 - (chain1_end + 2))
    labels += ["C10"]
    return labels


def _lipid_bonds(length, chain1_end):
    """
    Return the bonds of one lipid molecule as pairs of atom offsets.

    Parameters
    ----------
    length : int
        Number of atoms in the lipid.
    chain1_end : int
        Index of the C10 atom that ends the first tail.

    Returns
    -------
    list of tuple of int
        ``length - 1`` bonds. Offsets are relative to the first lipid atom.
    """
    second = chain1_end + 1  # the C7 atom that starts the second tail
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4)]  # N-C1, N-C2
    bonds += [(4, 5), (5, 9)]  # C2-C3, C3-O1
    bonds += [(6, j) for j in range(7, 11)]  # P-O2, P-O1
    bonds += [(10, 11)]  # O1-C4
    bonds += [(12, 11), (12, 13), (12, 17)]  # C5-C4, C5-O3, C5-C8
    bonds += [(17, 18)]  # C8-O3
    bonds += [(13, 14), (18, 19)]  # O3-C6
    bonds += [(14, 15), (19, 20)]  # C6-O4
    bonds += [(14, 16), (19, second)]  # C6-C7
    bonds += [(16, 21)]  # C7-C9
    bonds += [(j, j + 1) for j in range(21, second - 1)]  # first tail
    bonds += [(j, j + 1) for j in range(second, length - 1)]  # second tail
    return bonds


def _lipid_type(lipid_type, n_extra_atoms):
    """
    Return (length, chain1_end) for a lipid, or None if there is no lipid.

    Raises
    ------
    ValueError
        If ``lipid_type`` is unknown but the structure has lipid atoms.
    """
    if lipid_type in LIPIDS:
        return LIPIDS[lipid_type]
    if n_extra_atoms:
        raise ValueError(
            f"Unknown lipid type {lipid_type!r}; expected one of " f"{sorted(LIPIDS)}."
        )
    return None


def assign_labels(
    atoms, lipid_type, n_ncs=N_NCS, nc_atoms=NC_ATOMS, ligands_per_nc=LIGANDS_PER_NC
):
    """
    Assign a force-field label to every atom (modifies ``atoms``).

    NC Pb and S atoms become ``xPb`` and ``xS``; ligand and lipid atoms get
    the labels of their position in the molecule.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        All atoms, in the layout described in the module docstring.
    lipid_type : str or None
        ``"dppc"``, ``"dmpc"`` or ``"dlpc"``. May be None if the structure
        has no lipid atoms.
    n_ncs : int, optional
        Number of NC units.
    nc_atoms : int, optional
        NC atoms per unit, excluding ligands.
    ligands_per_nc : int, optional
        Ligands per NC unit.

    Raises
    ------
    ValueError
        If the atom count does not match the layout.
    """
    _, lipid_start = _layout(n_ncs, nc_atoms, ligands_per_nc)
    extra = len(atoms) - lipid_start
    lipid = _lipid_type(lipid_type, extra)
    if extra < 0 or (lipid and extra % lipid[0]) or (not lipid and extra):
        raise ValueError(
            f"{len(atoms)} atoms do not match {n_ncs} NC unit(s) of "
            f"{lipid_start // n_ncs} atoms plus whole lipid molecules."
        )

    for atom in atoms[:lipid_start]:
        if atom.element in ("Pb", "S"):
            atom.label = "x" + atom.element
    for start in _ligand_starts(n_ncs, nc_atoms, ligands_per_nc):
        for offset, label in enumerate(LIGAND_LABELS):
            atoms[start + offset].label = label
    if lipid:
        length, chain1_end = lipid
        labels = _lipid_labels(length, chain1_end)
        for start in range(lipid_start, len(atoms), length):
            for offset, label in enumerate(labels):
                atoms[start + offset].label = label


def find_bonds(
    n_atoms, lipid_type, n_ncs=N_NCS, nc_atoms=NC_ATOMS, ligands_per_nc=LIGANDS_PER_NC
):
    """
    Find every bond in the system from the molecule layout.

    Ligands are bonded OS-C, C=OC, C-CH2 and along the tail. The ligand Pb
    is not bonded to the ligand. Lipids are bonded as a tree, with
    ``length - 1`` bonds each.

    Parameters
    ----------
    n_atoms : int
        Total number of atoms.
    lipid_type : str or None
        ``"dppc"``, ``"dmpc"`` or ``"dlpc"``.
    n_ncs, nc_atoms, ligands_per_nc : int, optional
        Layout of the NC units, as in ``assign_labels``.

    Returns
    -------
    list of tuple of int
        Pairs of 0-based atom indices, ligands first and then lipids.
    """
    bonds = []
    ligand_pattern = [(1, 2), (2, 3), (2, 4)] + [(j, j + 1) for j in range(4, 20)]
    for start in _ligand_starts(n_ncs, nc_atoms, ligands_per_nc):
        bonds += [(start + a, start + b) for a, b in ligand_pattern]
    _, lipid_start = _layout(n_ncs, nc_atoms, ligands_per_nc)
    lipid = _lipid_type(lipid_type, n_atoms - lipid_start)
    if lipid:
        length, chain1_end = lipid
        pattern = _lipid_bonds(length, chain1_end)
        if len(pattern) != length - 1:
            raise ValueError(
                f"Incorrect number of bonds: {len(pattern)} instead of " f"{length - 1}"
            )
        for start in range(lipid_start, n_atoms, length):
            bonds += [(start + a, start + b) for a, b in pattern]
    return bonds


def generate_bond_list(bonds, labels, params):
    """
    Number the bonds and assign bond types.

    Parameters
    ----------
    bonds : list of tuple of int
        Pairs of 0-based atom indices, from ``find_bonds``.
    labels : list of str
        Label of every atom.
    params : Parameters
        Force-field parameters.

    Returns
    -------
    list of list
        ``[bond_id, bond_type, atom_id_1, atom_id_2]`` with 1-based ids.

    Raises
    ------
    KeyError
        If a bond has no defined type.
    """
    bond_list = []
    for number, (i, j) in enumerate(bonds, start=1):
        first = BOND_LABEL_INDEX[labels[i]]
        second = BOND_LABEL_INDEX[labels[j]]
        key = (first, second) if first <= second else (second, first)
        if key not in params.bond_lookup:
            raise KeyError(f"No bond type defined for {labels[i]}-{labels[j]} {key}.")
        bond_list.append([number, params.bond_lookup[key], i + 1, j + 1])
    return bond_list


def _lookup_type(table, key, kind):
    """Look up ``key`` in ``table``, falling back to the reversed key."""
    for candidate in (key, key[::-1]):
        try:
            return table[candidate]
        except KeyError:
            pass
    raise KeyError(f"No {kind} type defined for atom types {key}.")


def _unique(tuples):
    """Drop tuples that repeat an earlier one, forwards or reversed."""
    seen, result = set(), []
    for item in tuples:
        key = min(item, item[::-1])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def generate_angles(bond_list, atom_types, angle_lookup):
    """
    Generate every angle from the bond list and assign angle types.

    An angle is a pair of bonds that share an atom.

    Parameters
    ----------
    bond_list : list of list
        Output of ``generate_bond_list``.
    atom_types : list of int
        Atom type of every atom, indexed by 0-based atom index.
    angle_lookup : dict
        Maps ``(type_1, type_2, type_3)`` to the angle type, with
        ``type_1 <= type_3``.

    Returns
    -------
    list of list
        ``[angle_id, angle_type, atom_id_1, atom_id_2, atom_id_3]`` with
        the vertex atom in the middle.
    """
    bonds_of_atom = defaultdict(list)
    for index, (_, _, a, b) in enumerate(bond_list):
        bonds_of_atom[a].append(index)
        bonds_of_atom[b].append(index)
    triples = []
    for i, (_, _, a, b) in enumerate(bond_list):
        later = sorted({j for atom in (a, b) for j in bonds_of_atom[atom] if j > i})
        for j in later:
            _, _, c, d = bond_list[j]
            if a == c:
                triples.append((b, a, d))
            elif a == d:
                triples.append((b, a, c))
            elif b == c:
                triples.append((a, b, d))
            elif b == d:
                triples.append((a, b, c))
    angles = []
    for number, (x, y, z) in enumerate(_unique(triples), start=1):
        types = (atom_types[x - 1], atom_types[y - 1], atom_types[z - 1])
        if types[0] > types[2]:
            types = types[::-1]
        angle_type = _lookup_type(angle_lookup, types, "angle")
        angles.append([number, angle_type, x, y, z])
    return angles


def generate_dihedrals(bond_list, angle_list, atom_types, dihedral_lookup):
    """
    Generate every dihedral from the bond and angle lists.

    A dihedral is an angle extended by a bond at either end.

    Parameters
    ----------
    bond_list : list of list
        Output of ``generate_bond_list``.
    angle_list : list of list
        Output of ``generate_angles``.
    atom_types : list of int
        Atom type of every atom, indexed by 0-based atom index.
    dihedral_lookup : dict
        Maps ``(type_1, ..., type_4)`` to the dihedral type, with
        ``type_1 <= type_4``.

    Returns
    -------
    list of list
        ``[dihedral_id, dihedral_type, atom_id_1, ..., atom_id_4]``.
    """
    angles_at_end = defaultdict(list)
    for index, (_, _, a1, _, a3) in enumerate(angle_list):
        angles_at_end[a1].append(index)
        angles_at_end[a3].append(index)
    quads = []
    for _, _, p, q in bond_list:
        for j in sorted(set(angles_at_end[p]) | set(angles_at_end[q])):
            _, _, a1, a2, a3 = angle_list[j]
            if p == a1 and q != a2:
                quads.append((q, p, a2, a3))
            if p == a3 and q != a2:
                quads.append((q, p, a2, a1))
            if q == a1 and p != a2:
                quads.append((p, q, a2, a3))
            if q == a3 and p != a2:
                quads.append((p, q, a2, a1))
    dihedrals = []
    for number, quad in enumerate(_unique(quads), start=1):
        types = tuple(atom_types[x - 1] for x in quad)
        if types[0] > types[3]:
            types = types[::-1]
        dihedral_type = _lookup_type(dihedral_lookup, types, "dihedral")
        dihedrals.append([number, dihedral_type, *quad])
    return dihedrals


def _format_row(row):
    """Format a coefficient row as ``' a b c'``."""
    return "".join(f" {item}" for item in row)


def _write_data_file(path, atom_rows, bonds, angles, dihedrals, params, box):
    """
    Write a LAMMPS data file.

    Parameters
    ----------
    path : str
        Output file.
    atom_rows : list of list
        ``[id, molecule_id, type, charge, x, y, z]`` per atom.
    bonds, angles, dihedrals : list of list
        Rows from ``generate_bond_list``, ``generate_angles`` and
        ``generate_dihedrals``.
    params : Parameters
        Force-field parameters, for masses and coefficients.
    box : sequence of (float, float)
        Lower and upper bounds along x, y and z.
    """
    with open(path, "w") as out:
        out.write("LAMMPS Description \n\n")
        out.write(f"{len(atom_rows)} atoms\n")
        out.write(f"{len(bonds)} bonds\n")
        out.write(f"{len(angles)} angles\n")
        out.write(f"{len(dihedrals)} dihedrals\n\n")
        out.write(f"{len(params.masses)} atom types\n")
        out.write(f"{len(params.bond_types)} bond types\n")
        out.write(f"{len(params.angle_types)} angle types\n")
        out.write(f"{len(params.dihedral_types)} dihedral types\n\n")
        for (low, high), axis in zip(box, "xyz"):
            out.write(f"{low} {high} {axis}lo {axis}hi\n")
        out.write("\n")
        for title, rows in (
            ("Masses", params.masses),
            ("Bond Coeffs", params.bond_coeffs),
            ("Angle Coeffs", params.angle_coeffs),
            ("Dihedral Coeffs", params.dihedral_coeffs),
        ):
            out.write(f"{title}\n\n")
            for row in rows:
                out.write(_format_row(row) + "\n")
            out.write("\n")
        out.write("Atoms\n\n")
        for r in atom_rows:
            out.write(f"  {r[0]} {r[1]} {r[2]} {r[3]} {r[4]}    {r[5]} {r[6]}\n")
        out.write("\nBonds\n\n")
        for r in bonds:
            out.write(f"  {r[0]} {r[1]} {r[2]} {r[3]}\n")
        out.write("\nAngles\n\n")
        for r in angles:
            out.write(f"  {r[0]}    {r[1]} {r[2]} {r[3]} {r[4]}\n")
        out.write("\nDihedrals\n\n")
        for r in dihedrals:
            out.write(f"  {r[0]} {r[1]}    {r[2]} {r[3]} {r[4]} {r[5]}\n")


def lipid_type_from_name(file_name):
    """
    Guess the lipid type from a file name.

    Parameters
    ----------
    file_name : str
        Path or name containing ``dppc``, ``dmpc`` or ``dlpc``.

    Returns
    -------
    str or None
        The lipid type, or None if the name contains none of them.
    """
    name = os.path.basename(file_name).lower()
    for lipid in LIPIDS:
        if lipid in name:
            return lipid
    return None


def generate_lammps_data(
    xyz_file,
    params,
    lipid_type=None,
    n_ncs=N_NCS,
    nc_atoms=NC_ATOMS,
    ligands_per_nc=LIGANDS_PER_NC,
    output_dir=None,
    write_cml=False,
):
    """
    Build the LAMMPS data file for one xyz file.

    Parameters
    ----------
    xyz_file : str
        Single-frame xyz file in the layout described in the module
        docstring.
    params : Parameters
        Force-field parameters, from ``load_parameters``.
    lipid_type : str, optional
        ``"dppc"``, ``"dmpc"`` or ``"dlpc"``. If None, it is taken from
        the file name.
    n_ncs, nc_atoms, ligands_per_nc : int, optional
        Layout of the NC units, as in ``assign_labels``.
    output_dir : str, optional
        Directory for the output. Defaults to the directory of ``xyz_file``.
    write_cml : bool, optional
        If True, also write the labeled structure to ``<name>.cml``.

    Returns
    -------
    str
        Path of the data file.

    Raises
    ------
    ValueError
        If the structure is not charge neutral (net charge beyond
        ``CHARGE_TOLERANCE``), has unlabeled atoms, or does not match the
        layout.
    """
    base = os.path.splitext(os.path.basename(xyz_file))[0]
    output_dir = output_dir or os.path.dirname(os.path.abspath(xyz_file))
    tag = f"[{base}]"
    lipid_type = lipid_type or lipid_type_from_name(xyz_file)

    logger.info("%s Reading geometry and assigning labels...", tag)
    atoms = list(files.read_xyz(xyz_file))
    assign_labels(atoms, lipid_type, n_ncs, nc_atoms, ligands_per_nc)
    if write_cml:
        files.write_cml(atoms, name=os.path.join(output_dir, base))

    labels = [atom.label for atom in atoms]
    if None in labels:
        raise ValueError(f"Atom {labels.index(None)} has no label.")
    atom_types = [params.atom_type_ids[label] for label in labels]
    charges = [params.charges[label] for label in labels]
    total_charge = sum(charges)
    logger.info("%s Total charge = %s", tag, total_charge)
    if abs(total_charge) > CHARGE_TOLERANCE:
        raise ValueError(f"{base}: charge is not neutral ({total_charge}).")

    atom_rows = [
        [i + 1, 1, atom_types[i], charges[i], a.x, a.y, a.z]
        for i, a in enumerate(atoms)
    ]
    coords = [(a.x, a.y, a.z) for a in atoms]
    lows = [min(c[k] for c in coords) for k in range(3)]
    highs = [max(c[k] for c in coords) for k in range(3)]
    box = [
        (lows[0] - BOX_PADDING, highs[0] + BOX_PADDING),
        (lows[1] - BOX_PADDING, highs[1] + BOX_PADDING),
        (lows[2], highs[2] + BOX_PADDING),
    ]

    logger.info("%s Processing bonds, angles and dihedrals...", tag)
    bonds = find_bonds(len(atoms), lipid_type, n_ncs, nc_atoms, ligands_per_nc)
    bond_list = generate_bond_list(bonds, labels, params)
    angle_list = generate_angles(bond_list, atom_types, params.angle_lookup)
    dihedral_list = generate_dihedrals(
        bond_list, angle_list, atom_types, params.dihedral_lookup
    )

    data_file = os.path.join(output_dir, base + ".data")
    _write_data_file(
        data_file, atom_rows, bond_list, angle_list, dihedral_list, params, box
    )
    logger.info("%s Wrote %s", tag, data_file)
    return data_file


def process_file(xyz_file, params, **kwargs):
    """
    Generate the data file for one xyz file (the unit of parallel work).

    Parameters
    ----------
    xyz_file : str
        Path of the xyz file.
    params : Parameters
        Force-field parameters.
    **kwargs
        Passed to ``generate_lammps_data``.

    Returns
    -------
    str
        Path of the data file.
    """
    return generate_lammps_data(xyz_file, params, **kwargs)


def main(argv=None):
    """
    Run the script from the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        0 if every file succeeded, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "xyz_files", nargs="*", help="xyz files to convert (default: all in the cwd)"
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="number of parallel processes",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="directory for the output (default: next to " "each xyz file)",
    )
    parser.add_argument(
        "--parameters-dir",
        default=PARAMETERS_DIR,
        help="directory with parameter files (default: 'parameters' "
        "next to this script)",
    )
    parser.add_argument(
        "--write-cml",
        action="store_true",
        help="also write the labeled structures as CML files",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = load_parameters(args.parameters_dir)
    xyz_files = args.xyz_files or sorted(glob.glob("*.xyz"))
    if not xyz_files:
        logger.error("No xyz files found.")
        return 1
    failures = []
    workers = max(1, min(args.workers, len(xyz_files)))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_file,
                path,
                params,
                output_dir=args.output_dir,
                write_cml=args.write_cml,
            ): path
            for path in xyz_files
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(futures[future])
                logger.error(
                    "FAILED %s: %s: %s", futures[future], type(error).__name__, error
                )
    logger.info(
        "%d of %d files succeeded.", len(xyz_files) - len(failures), len(xyz_files)
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
