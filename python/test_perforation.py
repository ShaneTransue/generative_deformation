"""Checks the geometry, the solver and the derivatives. Run with: pytest"""

import numpy as np
import pytest

from fem import Body
from optimize import Design, least_stress, peak_stress, stress_gradient
from patterns import PATTERNS
from perforation import box, perforate, unique_faces, volumes

SOFT = dict(young=1e5, poisson=0.3)


def bar():
    """A bar with a random inset in every tetrahedron, clamped at one end and pushed down at the other."""
    nodes, tets = box((1.0, 0.3, 0.3), (6, 2, 2))
    inset = np.random.default_rng(0).uniform(0.2, 0.8, len(tets))
    tip = np.flatnonzero(nodes[:, 0] > 1 - 1e-9)
    force = np.zeros_like(nodes)
    force[tip, 1] = -5.0 / len(tip)
    return nodes, tets, inset, force, np.flatnonzero(nodes[:, 0] < 1e-9)


def solve(nodes, tets, inset, force, clamped):
    part = perforate(nodes, tets, inset)
    body, load = Body(part.nodes, part.tets, clamped, **SOFT), np.zeros_like(part.nodes)
    load[:len(nodes)] = force
    return body, body.equilibrium(load)


@pytest.mark.parametrize("solid", [False, True])
def test_pieces_fit_together(solid):
    nodes, tets, inset, *_ = bar()
    if solid:
        inset[::4] = 1
    part = perforate(nodes, tets, inset)
    volume = volumes(part.nodes, part.tets)
    assert volume.min() > 0
    unique_faces(part.tets)  # raises when more than two pieces meet at a face
    edges = part.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    assert np.array_equal(np.unique(edges, axis=0), np.unique(edges[:, ::-1], axis=0))  # closed
    a, b, c = np.moveaxis(part.nodes[part.faces], 1, 0)
    assert np.isclose(np.einsum("ix,ix->", a, np.cross(b, c)) / 6, volume.sum())  # and encloses just the pieces
    assert solid or len(part.tets) == 22 * len(tets)


def test_turning_costs_nothing():
    nodes, tets = box((1, 2, 1), (2, 4, 2))
    body = Body(nodes, tets, **SOFT)
    assert body.von_mises(nodes @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]) + 3).max() < 1e-6


def test_stiffness_is_the_force_gradient():
    nodes, tets = box((1, 1, 1), (2, 2, 2))
    rng = np.random.default_rng(1)
    body, x, d = Body(nodes, tets, **SOFT), nodes + rng.normal(0, 0.05, nodes.shape), rng.normal(size=nodes.shape)
    numeric = (body.internal(x + 1e-6 * d) - body.internal(x - 1e-6 * d)) / 2e-6
    assert np.allclose(body.stiffness(x) @ d.reshape(-1), numeric.reshape(-1), atol=1e-6 * np.abs(numeric).max())


def test_stress_gradient():
    """The derivative over insets matches finite differences of the whole nonlinear solve."""
    nodes, tets, inset, force, clamped = bar()
    change = np.random.default_rng(2).normal(size=len(tets))
    body, x = solve(nodes, tets, inset, force, clamped)
    exact = Design(nodes, tets, inset).pull_back(stress_gradient(body, x)) @ change
    value = lambda step: np.log(peak_stress(*solve(nodes, tets, inset + step * change, force, clamped)))
    assert np.isclose(exact, (value(1e-5) - value(-1e-5)) / 2e-5, rtol=1e-4)


def test_least_stress_with_the_same_material():
    nodes, tets, _, force, clamped = bar()
    best = least_stress(nodes, tets, 0.45, force, clamped, iterations=6, **SOFT)
    before, after = solve(nodes, tets, 0.45, force, clamped), solve(nodes, tets, best, force, clamped)
    assert peak_stress(*after) < 0.85 * peak_stress(*before)
    assert np.isclose(after[0].volume.sum(), before[0].volume.sum(), rtol=1e-6)


def test_least_stress_can_be_even_and_save_material():
    nodes, tets, _, force, clamped = bar()
    inset = np.full(len(tets), 0.45)
    inset[:10] = 1  # solid pieces stay solid
    rough = least_stress(nodes, tets, inset, force, clamped, iterations=6, **SOFT)
    even = least_stress(nodes, tets, inset, force, clamped, iterations=6, evenness=1, saving=0.1, **SOFT)
    before, after = solve(nodes, tets, inset, force, clamped), solve(nodes, tets, even, force, clamped)
    assert np.isclose(after[0].volume.sum(), 0.9 * before[0].volume.sum(), rtol=1e-6)
    assert (even[:10] == 1).all() and even[10:].min() >= 0.15 - 1e-9 and even[10:].max() <= 0.9 + 1e-9
    assert peak_stress(*after) < peak_stress(*before)
    one, two = unique_faces(tets)[2].T
    calm = (nodes[tets].mean(axis=1)[:, 0] > 0.6)  # the load is light toward the tip
    pairs = (one != two) & calm[one] & calm[two]
    unlike = lambda inset: np.sqrt(((inset[one] - inset[two])[pairs] ** 2).mean())
    assert unlike(even) < 0.7 * unlike(rough)
    with pytest.raises(ValueError):
        least_stress(nodes, tets, inset, force, clamped, saving=0.95, **SOFT)


@pytest.mark.parametrize("name", PATTERNS)
def test_patterns_cover_the_bar(name):
    nodes, tets = box((4, 2, 2), (8, 4, 4))
    weights = np.stack(list(PATTERNS[name](nodes, tets, (8, 4, 4)).values()), axis=1)
    assert weights.min() >= 0 and np.allclose(weights.sum(axis=1), 1)
