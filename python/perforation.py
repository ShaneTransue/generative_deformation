"""Volumetric perforation of tetrahedral meshes.

A compact implementation of the geometry in "Generative Deformation: Procedural
Perforation for Elastic Structures" (Transue and Choi). Needs only numpy.

Every face of every tetrahedron gets a triangular window. The window is the face
inset towards its incenter by a fraction in [0, 1]: near 0 leaves thin struts, 1
closes the face. The material left around the windows is split into smaller
tetrahedra, so one result serves as both a simulation mesh and a printable surface:

    corner   4 per tetrahedron, 1 piece each    vertex + its 3 window corners
    edge     6 per tetrahedron, 3 pieces each   wedge between two windows
    solid    a fan from the center over the tetrahedron's faces

    nodes, tets = load_tets("bar")                  # bar.node + bar.ele
    result = perforate(nodes, tets, 0.4)            # one inset, or one per tetrahedron
    save_obj("bar.obj", result.nodes, result.faces)
"""

from typing import NamedTuple

import numpy as np

FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # face i is opposite vertex i, facing out
EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


class PerforatedMesh(NamedTuple):
    nodes: np.ndarray   # (n, 3) positions, the input nodes first and in order
    tets: np.ndarray    # (m, 4) material, positively oriented
    faces: np.ndarray   # (k, 3) surface of the material, facing out
    parent: np.ndarray  # (m,) input tetrahedron each piece came from
    slope: np.ndarray   # (n, 3) how far each node moves per unit of its face's inset
    owners: np.ndarray  # (n, 2) the two input tetrahedra whose insets set that face's inset


# Perforation ------------------------------------------------------------------

def perforate(nodes, tets, inset, *, absolute=False, min_volume=0.0):
    """Perforate a tetrahedral mesh.

    inset       one value, or one per tetrahedron. A fraction in [0, 1], where 1 is
                solid, or with absolute=True the strut width in mesh units.
    min_volume  tetrahedra smaller than this stay solid.

    Where two tetrahedra with different insets meet, their shared window takes the mean.
    """
    nodes = np.asarray(nodes, float)
    tets = orient(nodes, np.asarray(tets, int))
    inset = np.broadcast_to(np.asarray(inset, float), len(tets))
    if not (inset > 0).all():
        raise ValueError("insets must be greater than 0")

    # Number each distinct face once. Its vertices are kept in ascending order.
    corners, face_of, owners = unique_faces(tets)
    a, b, c = np.moveaxis(nodes[corners], 1, 0)
    lengths = np.stack([norm(b - c), norm(c - a), norm(a - b)], axis=1)
    perimeter = lengths.sum(axis=1)
    full = norm(np.cross(b - a, c - a)) / perimeter if absolute else np.ones(len(corners))  # inset that closes the face

    # A tetrahedron is solid when its inset closes any of its faces, or when it is tiny.
    solid = (inset[:, None] >= full[face_of] * (1 - 1e-6)).any(axis=1) | (volumes(nodes, tets) < min_volume)

    # A shared face has one window, sized by the mean. Where one side is solid, the open side decides.
    first, last = owners.T
    windowed = ~(solid[first] & solid[last])
    voters = np.stack([np.where(solid[first], last, first), np.where(solid[last], first, last)], axis=1)
    fraction = inset[voters].mean(axis=1) / full

    # Insetting every side by the same fraction of the inradius scales the face about its incenter.
    incenter = np.einsum("fi,fix->fx", lengths / perimeter[:, None], nodes[corners])
    inward = incenter[:, None] - nodes[corners]
    window = nodes[corners] + fraction[:, None, None] * inward

    all_nodes = np.concatenate([nodes, window.reshape(-1, 3), nodes[tets].mean(axis=1)])
    slope, owners = np.zeros_like(all_nodes), np.zeros((len(all_nodes), 2), int)
    windows = slice(len(nodes), len(nodes) + 3 * len(corners))
    slope[windows] = (inward / full[:, None, None]).reshape(-1, 3)
    owners[windows] = np.repeat(voters, 3, axis=0)
    window_id = len(nodes) + np.arange(3 * len(corners)).reshape(-1, 3)
    center_id = len(nodes) + window_id.size + np.arange(len(tets))

    def window_corner(tet, face, vertex):
        """Node of the window corner nearest a vertex, for local face and vertex numbers."""
        f = face_of[tet, face]
        return window_id[f, np.argmax(corners[f] == tets[tet, vertex][:, None], axis=1)]

    pieces, parents = [], []

    def add(tet, *columns):
        pieces.append(np.stack(columns, axis=1))
        parents.append(tet)

    open_tets = np.flatnonzero(~solid)
    for v in range(4):
        add(open_tets, tets[open_tets, v], *(window_corner(open_tets, f, v) for f in range(4) if f != v))

    for i, j in EDGES:
        f, g = (k for k in range(4) if k not in (i, j))
        # Start from the lower numbered vertex so both sides of a face split it along the same diagonal.
        swap = tets[open_tets, i] > tets[open_tets, j]
        low, high = np.where(swap, j, i), np.where(swap, i, j)
        a, b = tets[open_tets, low], tets[open_tets, high]
        fa, fb = window_corner(open_tets, f, low), window_corner(open_tets, f, high)
        ga, gb = window_corner(open_tets, g, low), window_corner(open_tets, g, high)
        add(open_tets, a, b, fb, gb)
        add(open_tets, a, fa, fb, gb)
        add(open_tets, a, fa, gb, ga)

    for f in range(4):
        tet = np.flatnonzero(solid)
        face = face_of[tet, f]
        plain, framed = ~windowed[face], windowed[face]
        add(tet[plain], center_id[tet[plain]], *corners[face[plain]].T)
        tet, face = tet[framed], face[framed]
        add(tet, center_id[tet], *window_id[face].T)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b, wa, wb = corners[face, i], corners[face, j], window_id[face, i], window_id[face, j]
            add(tet, center_id[tet], a, b, wb)
            add(tet, center_id[tet], a, wa, wb)

    pieces = orient(all_nodes, np.concatenate(pieces))
    used, pieces = np.unique(pieces, return_inverse=True)
    pieces = pieces.reshape(-1, 4)
    return PerforatedMesh(all_nodes[used], pieces, surface(pieces), np.concatenate(parents), slope[used], owners[used])


def box(size, cells):
    """Nodes and tetrahedra of a box split into cells, 5 tetrahedra each, mirrored between neighbors.

    Each cell has one tetrahedron in its middle and four at its corners. The corner ones meet in
    octahedra around every lattice vertex whose position adds up to an even number."""
    grid = np.stack(np.meshgrid(*(np.arange(n + 1) for n in cells), indexing="ij"), axis=-1)
    number = np.arange(grid[..., 0].size).reshape(grid.shape[:3])
    nodes = grid.reshape(-1, 3) * np.asarray(size, float) / cells

    cell = np.stack(np.meshgrid(*map(np.arange, cells), indexing="ij"), axis=-1).reshape(-1, 3)
    corner = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), axis=-1).reshape(-1, 3)
    split = np.array([[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]])
    corner = np.where((cell % 2)[:, None] == 0, 1 - corner, corner)
    ids = number[tuple(np.moveaxis(cell[:, None] + corner, -1, 0))]
    return nodes, orient(nodes, ids[:, split].reshape(-1, 4))


# Mesh helpers -----------------------------------------------------------------

def norm(vectors):
    return np.linalg.norm(vectors, axis=-1)


def volumes(nodes, tets):
    a, b, c, d = np.moveaxis(nodes[tets], 1, 0)
    return np.einsum("ix,ix->i", np.cross(b - a, c - a), d - a) / 6


def orient(nodes, tets):
    """Reorder vertices where needed so every volume is positive."""
    flipped = volumes(nodes, tets) < 0
    return np.where(flipped[:, None], tets[:, [1, 0, 2, 3]], tets)


def unique_faces(tets):
    """Distinct faces (sorted vertices), each tetrahedron's 4 face numbers, and each face's
    two tetrahedra, lower numbered first. A face on the outside lists its tetrahedron twice."""
    corners, face_of, count = np.unique(
        np.sort(tets[:, FACES].reshape(-1, 3), axis=1), axis=0, return_inverse=True, return_counts=True)
    if count.max() > 2:
        raise ValueError("a face is shared by more than two tetrahedra")
    face_of = face_of.reshape(-1)
    tet = np.arange(len(face_of)) // 4
    first, last = np.full(len(corners), len(tets)), np.zeros(len(corners), int)
    np.minimum.at(first, face_of, tet)
    np.maximum.at(last, face_of, tet)
    return corners, face_of.reshape(-1, 4), np.stack([first, last], axis=1)


def surface(tets, owners=False):
    """Faces that belong to only one tetrahedron, facing out. owners=True also returns that tetrahedron."""
    faces = tets[:, FACES].reshape(-1, 3)
    _, index, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    index = index[count == 1]
    return (faces[index], index // 4) if owners else faces[index]


# Files ------------------------------------------------------------------------

def load_tets(stem):
    """Read a TetGen <stem>.node and <stem>.ele pair."""
    nodes = np.loadtxt(f"{stem}.node", skiprows=1)
    tets = np.loadtxt(f"{stem}.ele", skiprows=1, dtype=int)
    return nodes[:, 1:4], tets[:, 1:5] - int(nodes[0, 0])


def save_obj(path, nodes, faces):
    with open(path, "w") as file:
        np.savetxt(file, nodes, fmt="v %.9g %.9g %.9g")
        np.savetxt(file, np.asarray(faces) + 1, fmt="f %d %d %d")


def save_tets(stem, nodes, tets):
    """Write a TetGen <stem>.node and <stem>.ele pair."""
    for path, header, rows, fmt in ((f"{stem}.node", f"{len(nodes)} 3 0 0", nodes, " %.17g"),
                                    (f"{stem}.ele", f"{len(tets)} 4 0", tets, " %d")):
        np.savetxt(path, np.column_stack([np.arange(len(rows)), rows]),
                   fmt="%d" + fmt * rows.shape[1], header=header, comments="")
