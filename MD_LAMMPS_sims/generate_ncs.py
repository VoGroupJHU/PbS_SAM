"""
Generate faceted nanocrystals (NCs), add ligands to the surfaces, and build NC pairs.
"""

import copy
import os
import random
import numpy as np
from squid import files, structures

# Specify directory for holding xyz files
GEOMETRY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometries") + "/"

# Facet search settings used to locate surface ions are defined here.
# These were tuned by hand for the 4848-atom PbS NC, where there are
# 20 layers and an interatomic distance of 3.6 angstroms. The search
# direction vectors are not normalized (e.g. |(1, 1, 0)| = sqrt(2)),
# so ``step_size`` and ``plane_threshold`` are effectively scaled by
# the vector length.
FACET_PARAMS = {
    "100": {"plane_atoms": 88, "step_size": 1.8, "plane_threshold": 3.6},
    "110": {"plane_atoms": 43, "step_size": 2.5, "plane_threshold": 5.0},
    "111": {"plane_atoms": 92, "step_size": 1.0, "plane_threshold": 10.0},
}

# Edge length of the dim=20, spacing=3.6 dot: (20 - 1) * 3.6 Angstroms.
DEFAULT_DIAMETER = 68.4


"""
Functions for generating an individual nanocrystal
"""


def _positions(atoms):
    """Return an (N, 3) float array of atom coordinates."""
    return np.array([[a.x, a.y, a.z] for a in atoms], dtype=float)


def construct_lattice(atom1, atom2, dim, spacing):
    """
    Construct an alternating (rock-salt-like) cubic lattice of particles.

    Particles are placed on a simple cubic grid of ``dim`` points per side.
    The two species alternate along every axis, so nearest neighbors always
    differ in type.

    Parameters
    ----------
    atom1 : str
        Element label for the first species.
    atom2 : str
        Element label for the second species.
    dim : int
        Number of lattice points along each axis. The total particle
        count is ``dim**3``.
    spacing : float
        Distance between neighboring lattice points, in the same length
        units used by the rest of the simulation (e.g. Angstroms).

    Returns
    -------
    list of squid.structures.Atom
        Particles with ``element``, ``x``, ``y`` and ``z`` set, ordered
        with z varying fastest.
    """
    grid = np.arange(dim) * spacing
    species = (atom1, atom2)
    atoms = []
    for i, x in enumerate(grid):
        for j, y in enumerate(grid):
            for k, z in enumerate(grid):
                atoms.append(structures.Atom(species[(i + j + k) % 2], x, y, z))
    return atoms


def _slab_filter(atoms, normals, cutoff):
    """
    Keep atoms lying within ``cutoff`` of the center along every normal.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        Particles to filter.
    normals : array_like, shape (n, 3)
        Unit vectors defining the slab directions.
    cutoff : float
        Half-width of the retained slab along each normal, in coordinate
        units (e.g. Angstroms).

    Returns
    -------
    list of squid.structures.Atom
        The retained atoms, in their original order.
    """
    xyz = _positions(atoms)
    proj = (xyz - xyz.mean(axis=0)) @ np.asarray(normals).T
    keep = np.all(np.abs(proj) < cutoff, axis=1)
    return [a for a, k in zip(atoms, keep) if k]


def remove_corners(cube, cutoff, angle=55.0):
    """
    Remove the eight corners of a cubic dot to produce faceted corners.

    For each of the four body-diagonal-like directions, atoms whose
    projection onto that direction (measured from the center of geometry)
    lies outside ``(-cutoff, cutoff)`` are removed. Each direction trims
    the two opposite corners it points toward, so the four directions
    remove all eight corners. The remaining atoms keep their original
    positions and orientation.

    Parameters
    ----------
    cube : squid.structures.Molecule
        Cubic particle, e.g. built from the output of ``construct_lattice``.
    cutoff : float
        Half-width of the retained slab along each direction, in the same
        length units as the coordinates (e.g. Angstroms). Smaller values
        cut deeper into the corners.
    angle : float, optional
        Tilt of each cutting direction away from the z axis, in degrees.
        The default of 55 approximates the true cube body diagonal
        (about 54.74 degrees).

    Returns
    -------
    cube : squid.structures.Molecule
        New molecule containing only the retained atoms.
    natoms : int
        Number of atoms retained.
    """
    theta = np.radians(angle)
    s, c = np.sin(theta) / np.sqrt(2.0), np.cos(theta)
    normals = np.array([[s, s, c], [s, -s, c], [-s, s, c], [-s, -s, c]])
    new_atoms = _slab_filter(list(cube.atoms), normals, cutoff)
    return structures.Molecule(new_atoms), len(new_atoms)


def remove_sides(cube, cutoff, angle=45.0):
    """
    Remove the edges of a cubic dot to produce the remaining facets.

    Six slab cuts are applied, measured from the center of geometry. The
    final geometry will have {100}, {110}, and {111} facets.

    Parameters
    ----------
    cube : squid.structures.Molecule
        Particle to trim, specifically the output of ``remove_corners``.
    cutoff : float
        Half-width of the retained slab along each direction, in the same
        length units as the coordinates (e.g. Angstroms). Smaller values
        cut deeper.
    angle : float, optional
        Tilt of the four non-horizontal cutting directions away from the
        z axis, in degrees.

    Returns
    -------
    cube : squid.structures.Molecule
        New molecule containing only the retained atoms.
    natoms : int
        Number of atoms retained.
    """
    theta = np.radians(angle)
    s, c = np.sin(theta), np.cos(theta)
    r = 1.0 / np.sqrt(2.0)
    normals = np.array(
        [
            [0.0, s, c],
            [0.0, -s, c],
            [s, 0.0, c],
            [-s, 0.0, c],
            [r, r, 0.0],
            [r, -r, 0.0],
        ]
    )
    new_atoms = _slab_filter(list(cube.atoms), normals, cutoff)
    return structures.Molecule(new_atoms), len(new_atoms)


def generate_dot(
    atom1,
    atom2,
    dim,
    spacing,
    write_file=False,
    remove_sides_flag=True,
    corner_divisor=2.0,
    side_divisor=1.9,
):
    """
    Build a faceted cubic quantum dot and optionally write it to an xyz file.

    A cubic lattice of alternating species is constructed and centered at
    the origin. The eight corners are removed, then (optionally) the
    sides, using slab cutoffs derived from the lattice edge length
    ``dim * spacing``.

    Parameters
    ----------
    atom1 : str
        Element label for the first species.
    atom2 : str
        Element label for the second species.
    dim : int
        Number of lattice points along each axis of the starting cube.
    spacing : float
        Distance between neighboring lattice points (e.g. Angstroms).
    write_file : bool, optional
        If True, write the final structure to
        ``{atom1}{atom2}_{natoms}atoms.xyz`` in the working directory.
    remove_sides_flag : bool, optional
        If True, also apply ``remove_sides`` after ``remove_corners``.
    corner_divisor : float, optional
        The corner-removal cutoff is ``base / corner_divisor``, where
        ``base = sqrt(L**2 - 2*L)`` and ``L = dim * spacing``.
    side_divisor : float, optional
        Same as ``corner_divisor``, for the side-removal cutoff. Smaller
        values retain more material.

    Returns
    -------
    squid.structures.Molecule
        The final dot, centered at the origin, with atom indices
        renumbered from 0.
    """
    edge = dim * spacing
    if edge <= 2:
        raise ValueError(
            "dim * spacing must be greater than 2 to define a valid cutoff."
        )
    base_cutoff = np.sqrt(edge**2 - 2 * edge)
    atoms = construct_lattice(atom1, atom2, dim, spacing)
    cube = structures.Molecule(atoms)
    cube -= cube.get_center_of_geometry()
    dot, natoms = remove_corners(cube, base_cutoff / corner_divisor)
    if remove_sides_flag:
        dot, natoms = remove_sides(dot, base_cutoff / side_divisor)
    for index, atom in enumerate(dot.atoms):
        atom.index = index
    if write_file:
        name = GEOMETRY_DIR + f"{atom1}{atom2}_{natoms}atoms.xyz"
        print(f"Writing file {name}")
        files.write_xyz(dot.atoms, name=name)
    return dot


"""
Functions for adding ligands to the surface
"""


def _rotation_aligning(vec_from, vec_to):
    """
    Return the 3x3 rotation matrix that rotates ``vec_from`` onto ``vec_to``.

    The matrix acts on column vectors, ``R @ v``. Parallel and antiparallel
    inputs are handled explicitly.

    Parameters
    ----------
    vec_from : array_like, shape (3,)
        Vector to rotate. Need not be normalized.
    vec_to : array_like, shape (3,)
        Target direction. Need not be normalized.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Rotation matrix ``R`` such that ``R @ vec_from`` is parallel to
        ``vec_to``.
    """
    a = np.asarray(vec_from, dtype=float)
    b = np.asarray(vec_to, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cross = np.cross(a, b)
    sin_t = np.linalg.norm(cross)
    cos_t = float(np.dot(a, b))
    if sin_t < 1e-8:
        if cos_t > 0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        k = np.cross(a, helper)
        k /= np.linalg.norm(k)
        return 2.0 * np.outer(k, k) - np.eye(3)
    k = cross / sin_t
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin_t * kx + (1.0 - cos_t) * (kx @ kx)


def add_ligand(dot, ligand, ion_in_dot, dot_vec, ligand_ion_index, ligand_vec):
    """
    Replace one ion of the NC with a ligand, oriented along ``dot_vec``.

    A copy of the ligand is rotated so that ``ligand_vec`` points along
    ``dot_vec``, then translated so its ion sits where ``ion_in_dot`` was.
    The NC ion is removed and the ligand atoms are appended.

    Parameters
    ----------
    dot : list of squid.structures.Atom
        Atoms of the NC (plus any ligands already added). Modified in
        place.
    ligand : list of squid.structures.Atom
        Template ligand atoms.
    ion_in_dot : squid.structures.Atom
        The atom object in ``dot`` to replace (matched by identity).
    dot_vec : array_like, shape (3,)
        Direction the ligand should point, typically from the NC center
        to ``ion_in_dot``.
    ligand_ion_index : int
        Index in ``ligand`` of the atom that takes the place of
        ``ion_in_dot``.
    ligand_vec : array_like, shape (3,)
        Direction of the ligand in its template orientation, from its
        ion to its farthest atom.

    Returns
    -------
    list of squid.structures.Atom
        The same ``dot`` list, now containing the ligand.
    """
    lig = copy.deepcopy(ligand)
    rotation = _rotation_aligning(ligand_vec, dot_vec)
    pos = _positions(lig) @ rotation.T
    pos += _positions([ion_in_dot])[0] - pos[ligand_ion_index]
    for atom, (x, y, z) in zip(lig, pos):
        atom.x, atom.y, atom.z = x, y, z
    for index, atom in enumerate(dot):
        if atom is ion_in_dot:
            del dot[index]
            break
    else:
        raise ValueError("ion_in_dot was not found in dot.")
    dot.extend(lig)
    return dot


def get_center_atom(atoms, center_index=None):
    """
    Get the atom closest to the center of geometry.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        Atoms to search.
    center_index : int, optional
        If given, skip the search and use this index.

    Returns
    -------
    center_atom : squid.structures.Atom
        The selected atom.
    center_index : int
        Its index in ``atoms``.
    """
    if center_index is None:
        pos = _positions(atoms)
        offsets = np.linalg.norm(pos - pos.mean(axis=0), axis=1)
        center_index = int(np.argmin(offsets))
    return atoms[center_index], center_index


def find_lattice_axes(atoms, center_index=None):
    """
    Find the three lattice axes of the NC from the central atom's neighbors.

    The six nearest neighbors of the central atom are grouped into three
    opposite pairs. Each pair defines one axis, oriented toward the
    positive Cartesian direction it is closest to. If the three axes map
    cleanly onto x, y and z they are returned in that order; otherwise
    they are returned in neighbor order. The facet vectors built from the
    axes include every sign combination, so the order does not change
    which facets are found.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        NC atoms (without ligands).
    center_index : int, optional
        Index of the central atom. Defaults to the atom nearest the
        center of geometry.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Unit vectors of the three lattice axes, one per row.

    Raises
    ------
    ValueError
        If the six nearest neighbors do not form three opposite pairs.
    """
    _, center_index = get_center_atom(atoms, center_index)
    pos = _positions(atoms)
    dists = np.linalg.norm(pos - pos[center_index], axis=1)
    neighbors = np.argsort(dists, kind="stable")[1:7]
    rel = pos[neighbors] - pos[center_index]
    axes, used = [], set()
    for i in range(6):
        if i in used:
            continue
        for j in range(i + 1, 6):
            opposite = np.linalg.norm(rel[i] + rel[j]) < 0.1 * np.linalg.norm(rel[i])
            if j not in used and opposite:
                used.update((i, j))
                axes.append(rel[i] / np.linalg.norm(rel[i]))
                break
    if len(axes) != 3:
        raise ValueError(
            "The six nearest neighbors of the central atom do not form "
            "three opposite pairs; cannot determine lattice axes."
        )
    dominant = []
    for index, axis in enumerate(axes):
        d = int(np.argmax(np.abs(axis)))
        if axis[d] < 0:
            axes[index] = -axis
        dominant.append(d)
    if sorted(dominant) == [0, 1, 2]:
        axes = [axes[dominant.index(d)] for d in range(3)]
    return np.array(axes)


def find_facet(atoms, direction, plane_atoms, step_size, plane_threshold):
    """
    Return the atoms on the NC surface facing ``direction``.

    A plane perpendicular to ``direction`` starts at the center of
    geometry and moves outward in steps until at most ``plane_atoms``
    atoms lie within ``plane_threshold`` of it. The atoms within the
    threshold of that final plane are returned.

    ``direction`` is used as given, not normalized. Distances to the plane
    and the step length are therefore scaled by ``|direction|``; the
    settings in ``FACET_PARAMS`` assume this.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        NC atoms (without ligands).
    direction : array_like, shape (3,)
        Facet direction vector.
    plane_atoms : int
        Stop moving the plane once this many atoms or fewer are within
        the threshold.
    step_size : float
        Plane step, in units of ``|direction|`` times coordinate units.
    plane_threshold : float
        Maximum scaled distance from the plane for an atom to count as on
        the facet.

    Returns
    -------
    list of squid.structures.Atom
        Atoms on the facet, in their original order.
    """
    normal = np.asarray(direction, dtype=float)
    proj = _positions(atoms) @ normal
    plane = _positions(atoms).mean(axis=0) @ normal
    step = step_size * (normal @ normal)
    tol = 1e-9
    while np.count_nonzero(np.abs(proj - plane) <= plane_threshold + tol) > plane_atoms:
        plane += step
    on_facet = np.abs(proj - plane) <= plane_threshold + tol
    return [a for a, m in zip(atoms, on_facet) if m]


def get_ligand_geometry(ligand_atoms, ion):
    """
    Find the ligand's ion and the direction it points.

    Parameters
    ----------
    ligand_atoms : list of squid.structures.Atom
        Atoms of the ligand template.
    ion : str
        Element of the ligand atom that replaces an NC ion.

    Returns
    -------
    ion_index : int
        Index of the first atom with element ``ion``.
    vector : numpy.ndarray, shape (3,)
        Vector from the ion to the farthest atom that is not ``ion``.

    Raises
    ------
    ValueError
        If the ligand contains no atom of element ``ion``.
    """
    ion_indices = [i for i, a in enumerate(ligand_atoms) if a.element == ion]
    if not ion_indices:
        raise ValueError(f"Ligand contains no {ion} atom.")
    ion_index = ion_indices[0]
    pos = _positions(ligand_atoms)
    dists = np.linalg.norm(pos - pos[ion_index], axis=1)
    others = [i for i, a in enumerate(ligand_atoms) if a.element != ion]
    farthest = sorted(others, key=lambda i: dists[i])[-1]
    return ion_index, pos[farthest] - pos[ion_index]


def _place_ligands(
    dot, facets, per_facet, ion, used, center, ligand, ligand_ion_index, ligand_vec, rng
):
    """
    Add up to ``per_facet`` ligands to each facet (modifies ``dot``).

    Ions are chosen at random from each facet. Ions already in ``used``
    are skipped, and chosen ions are added to it. Each chosen ion is
    replaced by a ligand oriented along the vector from ``center`` to
    that ion.

    Parameters
    ----------
    dot : list of squid.structures.Atom
        NC atoms, plus any ligands already added. Modified in place: each
        chosen ion is removed and the ligand atoms are appended.
    facets : list of list of squid.structures.Atom
        Surface atoms of each facet, taken from the original NC. Each
        list is shuffled in place.
    per_facet : int
        Maximum number of ligands to add to each facet.
    ion : str
        Element of the NC ions eligible for replacement.
    used : set of int
        ``id`` of every ion already replaced. Updated in place, so an ion
        shared by several facets is only replaced once.
    center : numpy.ndarray, shape (3,)
        Center of the NC. Ligands point away from this position.
    ligand : list of squid.structures.Atom
        Template ligand atoms. Not modified.
    ligand_ion_index : int
        Index in ``ligand`` of the atom that takes the place of the
        removed NC ion.
    ligand_vec : numpy.ndarray, shape (3,)
        Direction of the ligand in its template orientation, from its ion
        to its farthest atom.
    rng : random.Random
        Random number generator used to shuffle each facet.

    Returns
    -------
    None
        ``dot``, ``facets`` and ``used`` are modified in place.
    """
    for facet in facets:
        rng.shuffle(facet)
        count = 0
        for atom in facet:
            if count >= per_facet:
                break
            if atom.element != ion or id(atom) in used:
                continue
            used.add(id(atom))
            count += 1
            ion_vector = _positions([atom])[0] - center
            add_ligand(dot, ligand, atom, ion_vector, ligand_ion_index, ligand_vec)


def add_ligands_to_single_nc(
    dot, ligand_file, ligands_to_add=(0, 0, 10), ion="Pb", rng=None
):
    """
    Add ligands to randomly chosen surface ions of one NC.

    Facet directions come from the lattice axes (see
    ``find_lattice_axes``): 6 for {100}, 12 for {110} and 8 for {111}.
    On each facet, up to the requested number of ``ion`` atoms are
    replaced by ligands, oriented radially outward. An ion is never
    replaced twice, even if it belongs to several facets.

    Parameters
    ----------
    dot : list of squid.structures.Atom
        NC atoms. Not modified; a deep copy is used.
    ligand_file : str
        Path to a CML file whose first structure is the ligand template.
        It must contain at least one atom of element ``ion``.
    ligands_to_add : sequence of int, optional
        Maximum number of ligands per facet for the {100}, {110} and
        {111} families, in that order.
    ion : str, optional
        Element of the NC ions to replace, and of the ligand atom that
        takes their place.
    rng : random.Random, optional
        Random number generator. Pass ``random.Random(seed)`` for
        reproducible placement.

    Returns
    -------
    list of squid.structures.Atom
        NC and ligand atoms, indexed from 0.
    """
    rng = rng or random.Random()
    nc_atoms = copy.deepcopy(list(dot))
    nc_snapshot = list(nc_atoms)
    center = _positions(nc_snapshot).mean(axis=0)
    ligand = files.read_cml(ligand_file)[0].atoms
    ligand_ion_index, ligand_vec = get_ligand_geometry(ligand, ion)
    a, b, c = find_lattice_axes(nc_snapshot)
    directions = {
        "100": [a, -a, b, -b, c, -c],
        "110": [
            a + b,
            -a + b,
            a - b,
            -a - b,
            a + c,
            -a + c,
            a - c,
            -a - c,
            b + c,
            -b + c,
            b - c,
            -b - c,
        ],
        "111": [
            a + b + c,
            -a + b + c,
            a - b + c,
            a + b - c,
            -a - b + c,
            -a + b - c,
            a - b - c,
            -a - b - c,
        ],
    }
    used = set()
    for family, per_facet in zip(("100", "110", "111"), ligands_to_add):
        if per_facet <= 0:
            continue
        facets = [
            find_facet(nc_snapshot, vec, **FACET_PARAMS[family])
            for vec in directions[family]
        ]
        _place_ligands(
            nc_atoms,
            facets,
            per_facet,
            ion,
            used,
            center,
            ligand,
            ligand_ion_index,
            ligand_vec,
            rng,
        )
    for index, atom in enumerate(nc_atoms):
        atom.index = index
    return nc_atoms


def add_ligands_to_multiple_ncs(
    atoms, ligand_file, ligands_to_add, atoms_per_nc, ion="Pb", rng=None
):
    """
    Add ligands to several NCs stored back to back in one atom list.

    Parameters
    ----------
    atoms : list of squid.structures.Atom
        Atoms of all NCs, concatenated.
    ligand_file : str
        Path to the ligand CML file.
    ligands_to_add : sequence of int
        Maximum ligands per facet for {100}, {110}, {111}.
    atoms_per_nc : int
        Number of atoms in each NC. ``len(atoms)`` must be a multiple.
    ion : str, optional
        Element of the ions to replace.
    rng : random.Random, optional
        Random number generator shared across all NCs.

    Returns
    -------
    list of squid.structures.Atom
        Atoms of all decorated NCs, concatenated.
    """
    if len(atoms) % atoms_per_nc:
        raise ValueError(
            f"{len(atoms)} atoms is not a multiple of atoms_per_nc={atoms_per_nc}."
        )
    rng = rng or random.Random()
    result = []
    for start in range(0, len(atoms), atoms_per_nc):
        group = atoms[start : start + atoms_per_nc]
        result.extend(
            add_ligands_to_single_nc(group, ligand_file, ligands_to_add, ion, rng)
        )
    return result


"""
Function for creating the system box with two ligand-clad nanocrystals
"""


def _load_atoms(source):
    """
    Return an independent list of atoms from a file path or atom collection.

    Parameters
    ----------
    source : str, os.PathLike, squid.structures.Molecule, or list
        Path to a single-frame xyz file, a molecule, or a list of atoms.
        Molecules and lists are deep-copied so the caller's atoms are
        never modified.

    Returns
    -------
    list of squid.structures.Atom
        The atoms.
    """
    if isinstance(source, (str, os.PathLike)):
        return list(files.read_xyz(source))
    return copy.deepcopy(list(getattr(source, "atoms", source)))


def combine_dots(nc1, nc2, gap, diameter=DEFAULT_DIAMETER, output_file=None):
    """
    Place two NCs side by side along x, optionally writing the pair to xyz.

    The first NC stays where it is. The second is translated by
    ``gap + diameter`` along +x. The pair is then centered on its center
    of geometry and the atoms are renumbered from 0. The inputs are not
    modified.

    Parameters
    ----------
    nc1 : str, os.PathLike, squid.structures.Molecule, or list
        First NC: either the path of a single-frame xyz file or the atoms
        themselves (e.g. the output of ``add_ligands_to_single_nc``).
    nc2 : str, os.PathLike, squid.structures.Molecule, or list
        Second NC, in any of the same forms.
    gap : float
        Extra separation added to ``diameter`` (e.g. Angstroms).
    diameter : float, optional
        Edge length of the bare NC along x. The default of 68.4 is
        ``(dim - 1) * spacing`` for ``dim=20`` and ``spacing=3.6``. The
        ligands are not included, so ``gap`` is not a surface-to-surface
        distance.
    output_file : str, optional
        Path of the xyz file to write. If None, nothing is written.

    Returns
    -------
    list of squid.structures.Atom
        The atoms of the pair.
    """
    atoms1 = _load_atoms(nc1)
    atoms2 = _load_atoms(nc2)
    for atom in atoms2:
        atom.x += gap + diameter
    pair = atoms1 + atoms2
    shift = _positions(pair).mean(axis=0)
    for index, atom in enumerate(pair):
        atom.x -= shift[0]
        atom.y -= shift[1]
        atom.z -= shift[2]
        atom.index = index
    if output_file is not None:
        files.write_xyz(pair, output_file)
        print(f"Writing file {output_file}")
    return pair


if __name__ == "__main__":
    # Specify ligand geometry
    LIGAND_FILE = GEOMETRY_DIR + "lead_oleate_cg.cml"
    # Specify the number of ligands to be added to the {100}, {110}, and {111}
    # facets, respectively.
    LIGANDS_PER_FACET = (0, 5, 10)
    # Specify the number of pairs you want to generate
    N_PAIRS = 1
    # Specify the distance (in angstroms) between the two nanocrystals
    PAIR_GAP = 40
    # Define flags for when you want xyz geometry files to be written
    WRITE_DOT_FILE = False
    WRITE_LIGAND_NC_FILES = False
    WRITE_PAIR_FILES = True
    # Generate the base PbS NC
    dot = generate_dot("Pb", "S", 20, 3.6, WRITE_DOT_FILE, True)
    # Add ligands to a specified number of individual NCs
    ligand_ncs = []
    for k in range(N_PAIRS * 2):
        decorated = add_ligands_to_single_nc(
            dot.atoms, LIGAND_FILE, LIGANDS_PER_FACET, rng=random.Random(k)
        )
        if WRITE_LIGAND_NC_FILES:
            output_file_ligand = GEOMETRY_DIR + f"PbS_lead_oleate_{k}.xyz"
            print(f"Writing file {output_file_ligand}")
            files.write_xyz(decorated, name=output_file_ligand)
        ligand_ncs.append(decorated)
    # Pair individual NCs together
    for pair_index in range(N_PAIRS):
        combine_dots(
            ligand_ncs[2 * pair_index],
            ligand_ncs[2 * pair_index + 1],
            PAIR_GAP,
            output_file=(
                GEOMETRY_DIR + f"PbS_pair_{pair_index}.xyz"
                if WRITE_PAIR_FILES
                else None
            ),
        )
