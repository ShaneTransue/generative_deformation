"""Patterns for bars made by perforation.box, including the printed designs of the paper.

In that mesh every tetrahedron either belongs to an octahedron around a lattice vertex, which shows
on a face as a diamond, or sits in the middle of a cell. A pattern is a rule over those vertices. It
returns a few named groups, each with a weight per tetrahedron, and the weights of a tetrahedron add
up to 1. A group has one inset, so the whole bar is set by 2 to 5 numbers:

    groups = PATTERNS["design 4"](nodes, tets, (8, 4, 4))
    inset = blend(groups, {"closed": 0.8, "open": 0.15, "inside": 0.4})

Most groups are all or nothing. "near" and "far" fade into each other along the length, for regions
that the paper leaves to the simulation. x runs along the bar, and cell counts should be even.

Designs 0 to 4 are read from the photographs in Figures 12 and 13, and A and B from the drawings in
Figure 7. Those only show the outside, so what the inside does is an assumption.
"""

import numpy as np


class Lattice:
    """Where each tetrahedron sits in the bar. Positions are counted in cells."""

    def __init__(self, nodes, tets, cells):
        self.length, *self.section = cells
        places = np.rint((nodes - nodes.min(axis=0)) / np.ptp(nodes, axis=0) * cells).astype(int)[tets]
        centers = places.sum(axis=2) % 2 == 0
        self.diamond = centers.any(axis=1)  # part of an octahedron, not the middle of a cell
        self.x, self.y, self.z = places[np.arange(len(tets)), centers.argmax(axis=1)].T  # its vertex
        self.slice = places[:, :, 0].min(axis=1)  # cell along the length
        self.along = places[:, :, 0].mean(axis=1) / self.length
        self.from_middle = np.abs(places.mean(axis=1) - np.array(cells) / 2)

        self.end = (self.x == 0) | (self.x == self.length)
        self.sides = sum((p == 0) | (p == n) for p, n in zip((self.y, self.z), self.section))
        self.even = self.diamond & (self.x % 2 == 0) & (self.y % 2 == 0) & (self.z % 2 == 0)


def split(*rules, rest):
    """Groups from (name, where) rules. The first rule that holds decides, and rest takes what is left."""
    groups, left = {}, np.ones(len(rules[0][1]), bool)
    for name, where in rules:
        groups[name] = groups.get(name, 0) + (left & where).astype(float)
        left = left & ~where
    if rest is not None:
        groups[rest] = groups.get(rest, 0) + left.astype(float)
        return groups
    return groups, left.astype(float)


def graded(groups_and_left, along):
    """Let the tetrahedra that no rule took fade from near to far."""
    groups, left = groups_and_left
    return {**groups, "near": left * (1 - along), "far": left * along}


# The paper's designs

def design_0(m):
    """Open edges. Diamonds on the center line of each face closed, open, closed along the length."""
    waves = np.abs(m.x - m.length // 2) % 4 == 0
    return split(("closed", m.even & (m.end | (m.sides < 2) & ~waves)), ("open", m.even), rest="medium")


def design_1(m):
    """Closed edges, and every diamond on the faces open."""
    border = m.diamond & (m.sides + m.end >= 2)
    return split(("closed", border), ("open", m.diamond & (m.sides == 1)), rest="inside")


def design_2(m):
    """Figure 7 C: edges and the clamped end closed, the rest graded along the length."""
    border = m.diamond & ((m.sides + m.end >= 2) | (m.x == 0))
    return graded(split(("closed", border), rest=None), m.along)


def design_3(m):
    """Open edges. Diamonds on the center line of each face open, closed, open along the length."""
    waves = np.abs(m.x - m.length // 2) % 4 == 0
    return split(("closed", m.even & (m.end | (m.sides < 2) & waves)), ("open", m.even), rest="medium")


def design_4(m):
    """Diamonds at odd positions open, those at even positions and both ends closed."""
    return split(("closed", m.even | m.diamond & m.end), ("open", m.diamond), rest="inside")


def figure_7a(m):
    """Slabs one cell thick across the far half and half a slab before them, the rest graded."""
    half = m.length // 2
    slab = (m.slice % 2 == 0) & (m.slice >= half) & (m.slice < m.length)
    partial = m.diamond & (m.slice == half - 2) & (m.x == half - 1)
    return graded(split(("slabs", slab | partial), rest=None), m.along)


def figure_7b(m):
    """Diamonds next to both ends, a slab in the middle with its own flanks, the rest graded."""
    half = m.length // 2
    middle = (m.slice == half - 1) | (m.slice == half)
    return graded(split(("ends", m.diamond & ((m.x == 1) | (m.x == m.length - 1))),
                        ("middle", m.diamond & (m.x == half)),
                        ("flanks", m.diamond & middle), rest=None), m.along)


# Simple symmetric patterns

def edges(m):
    """The four long edges against everything else."""
    return split(("edges", m.diamond & (m.sides == 2)), rest="rest")


def shell(m):
    """The outer faces against the inside."""
    return split(("shell", m.diamond & (m.sides >= 1)), rest="inside")


def bands(m):
    """Slices two cells wide that alternate along the length."""
    return split(("middle band", (m.from_middle[:, 0] + 1) // 2 % 2 == 0), rest="other band")


def checker(m):
    """Alternating cells, mirrored about the middle."""
    return split(("one", m.from_middle.astype(int).sum(axis=1) % 2 == 0), rest="other")


def edges_and_bands(m):
    """Edges, outer faces, and an inside that alternates along the length."""
    return split(("edges", m.diamond & (m.sides == 2)), ("faces", m.diamond & (m.sides == 1)),
                 ("middle band", (m.from_middle[:, 0] + 1) // 2 % 2 == 0), rest="other band")


RULES = {"design 0": design_0, "design 1": design_1, "design 2": design_2, "design 3": design_3, "design 4": design_4,
         "figure 7 A": figure_7a, "figure 7 B": figure_7b, "edges": edges, "shell": shell, "bands": bands,
         "checker": checker, "edges and bands": edges_and_bands}

PATTERNS = {name: lambda nodes, tets, cells, rule=rule: rule(Lattice(nodes, tets, cells)) for name, rule in RULES.items()}


def blend(groups, values):
    """Insets per tetrahedron from one value per group."""
    return sum(values[name] * weight for name, weight in groups.items())
