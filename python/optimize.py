"""Choosing the insets: for a load, or for a motion.

least_stress   The load is given. Moves a given amount of material to where it lowers the peak stress.
fit_motion     The motion is given: where a clamp, a grip and the surface between them should go. With the
               deformation gradient F known, the balance of forces Div(k P(F)) = 0 is a linear PDE in the
               stiffness k, and so in the insets. Its solution is refined on the perforated object itself.

A motion can be fitted by two classes of design. SymmetricDesign varies the few values of a pattern, so the
part stays about equally stiff in every direction. DirectedDesign varies every tetrahedron, which follows the
motion more closely and leaves the other directions to chance.

Every derivative is exact: the window corners move linearly with the insets, so the solver can be
differentiated right through the perforated mesh.
"""

from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

from fem import Body, one_thread
from patterns import PATTERNS
from perforation import orient, perforate, unique_faces, volumes

PEAK = 8  # exponent of the stress average: higher follows the peak stress more closely

# Stiffness of a perforated bar relative to a solid one, measured by pulling bars of uniform inset.
INSET = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0])
STIFFNESS = np.array([0.0, 0.031, 0.124, 0.271, 0.459, 0.665, 0.858, 1.0])


class Design:
    """A perforated object whose solid tetrahedra stay solid while the other insets vary."""

    def __init__(self, nodes, tets, inset):
        self.inset = np.broadcast_to(np.asarray(inset, float), len(tets)).copy()
        self.mesh = perforate(nodes, tets, self.inset)

    def shape(self, inset):
        """Rest positions for other insets. Every node moves linearly with its face's inset."""
        change = (inset - self.inset)[self.mesh.owners].mean(axis=1)
        return self.mesh.nodes + self.mesh.slope * change[:, None]

    def pull_back(self, gradient):
        """Turn a gradient over rest positions (n, 3) into one over insets."""
        share = (gradient * self.mesh.slope).sum(axis=1) / 2
        return np.bincount(self.mesh.owners.reshape(-1), np.repeat(share, 2), len(self.inset))

    def volume(self, inset):
        return volumes(self.shape(inset), self.mesh.tets).sum()

    def spend(self, inset_at, budget):
        """The level whose insets inset_at(level) use a volume of material, for insets that grow with it."""
        low, high = -1.0, 1.0
        while self.volume(inset_at(low)) > budget and low > -1e6:
            low *= 2
        while self.volume(inset_at(high)) < budget and high < 1e6:
            high *= 2
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if self.volume(inset_at(middle)) < budget else (low, middle)
        return high


# For a load ---------------------------------------------------------------------

def peak_stress(body, x):
    """The von Mises stress averaged with a high power, so that the peaks count most."""
    return (body.volume @ body.von_mises(x) ** PEAK / body.volume.sum()) ** (1 / PEAK)


def stress_gradient(body, x):
    """Derivative of log(peak_stress) with respect to the rest positions, with x staying in equilibrium."""
    U, s, Vt = body.polar(x)
    F = (U * s[:, None]) @ Vt
    stress, total = body.von_mises(x), body.volume.sum()
    peak_sum = body.volume @ stress ** PEAK

    # Its change with each element's deformation gradient and volume.
    uneven = s - s.mean(axis=1, keepdims=True)
    uneven /= np.maximum(np.linalg.norm(uneven, axis=1, keepdims=True), 1e-30)
    by_stress = body.volume * stress ** (PEAK - 1) / peak_sum
    by_F = (by_stress * np.sqrt(6) * body.mu)[:, None, None] * ((U * uneven[:, None]) @ Vt)
    by_volume = (stress ** PEAK / peak_sum - 1 / total) / PEAK

    # Adjoint: how it responds to a residual force at each node.
    by_x = body.scatter(np.einsum("eij,eaj->eai", by_F, body.grad))
    adjoint = body.solve(body.stiffness(x), by_x)
    G = np.einsum("eai,eaj->eij", adjoint[body.tets], body.grad)
    weights, modes = body.modes(x)
    dP = 2 * body.mu * G + np.einsum("ek,ekij,ekab,eab->eij", weights, modes, modes, G, optimize=True)
    P = body.piola(x)

    # Moving a rest node changes F, G and the volume of its elements.
    across = F.transpose(0, 2, 1)
    by_rest = by_volume[:, None, None] * np.eye(3) * body.volume[:, None, None] - across @ by_F
    energy_like = np.einsum("eij,eij->e", P, G)[:, None, None] * np.eye(3)
    by_rest -= body.volume[:, None, None] * (energy_like - across @ dP - G.transpose(0, 2, 1) @ P)
    return body.scatter(np.einsum("eij,eaj->eai", by_rest, body.grad))


def evening(tets, size, free, stress, evenness=1.0):
    """A matrix that blends each free inset with those of its face neighbors, by size. Where the stress is low
    the choice of inset hardly matters, and neighbors would otherwise drift to opposite limits.

    stress      one value per tetrahedron. The blend is full below a quarter of the highest and gone above 0.6 of it
    evenness    how strong the full blend is, from 0 to 1
    """
    one, two = unique_faces(tets)[2].T
    inside = (one != two) & free[one] & free[two]
    one, two, all = one[inside], two[inside], np.arange(len(tets))
    near = sparse.csr_matrix((np.concatenate([size[two], size[one], size]),
                              (np.concatenate([one, two, all]), np.concatenate([two, one, all]))))
    near = sparse.diags(1 / np.asarray(near.sum(axis=1)).ravel()) @ near
    stress = near @ (near @ stress)
    t = np.clip((stress / stress[free].max() - 0.25) / 0.35, 0, 1)
    share = np.where(free, evenness * (1 - t * t * (3 - 2 * t)), 0)
    return (sparse.diags(share) @ near + sparse.diags(1 - share)).tocsr()


def least_stress(nodes, tets, inset, force, clamped, low=0.15, high=0.9, iterations=20, evenness=0.0, saving=0.0,
                 **material):
    """Improve insets for a load, keeping the amount of material or saving a share of it.

    inset     starting insets, one or one per tetrahedron. Those at 1 are solid and stay so.
    force     load on each input node, (n, 3)
    clamped   input nodes that do not move
    evenness  how alike neighboring insets are kept where the stress is low, from 0 to 1
    saving    share of the starting material to leave out, such as 0.1. The optimizer decides where
    material  young, poisson and density, passed to Body
    """
    inset = np.broadcast_to(np.asarray(inset, float), len(tets)).copy()
    free = inset < 1
    inset[free] = np.clip(inset[free], low, high)
    design = Design(nodes, tets, inset)
    budget = design.volume(inset) * (1 - saving)
    if saving and design.volume(np.where(free, low, inset)) > budget:
        raise ValueError("that much material cannot be saved with insets of at least low")
    load = np.zeros_like(design.mesh.nodes)
    load[:len(nodes)] = force

    def solve(inset, near=None):
        body = Body(design.shape(inset), design.mesh.tets, clamped, **material)
        body.factor = near and near[0].factor
        x = body.equilibrium(load, near and near[1] + body.rest - near[0].rest)
        return body, x, peak_stress(body, x)

    body, x, stress = state = solve(inset)
    values, blend = inset, sparse.identity(len(tets), format="csr")  # inset = blend @ values
    if evenness or saving:
        if evenness:
            parent, size = design.mesh.parent, volumes(nodes, orient(nodes, tets))
            each = np.bincount(parent, body.volume * body.von_mises(x)) / np.bincount(parent, body.volume)
            blend = evening(tets, size, free, each, evenness)
        start = lambda level: np.where(free, np.clip(inset + level, low, high), inset)
        values = start(design.spend(lambda level: blend @ start(level), budget))
        body, x, stress = state = solve(blend @ values, state)
    move = 0.1
    for _ in range(iterations):
        gradient = blend.T @ design.pull_back(stress_gradient(body, x))
        cost = blend.T @ design.pull_back(body.scatter(body.volume[:, None, None] * body.grad))
        free &= cost > 0
        gain = np.zeros(len(values))
        gain[free] = -gradient[free] / cost[free]  # improvement per unit of material added
        gain[free] = (gain[free] - np.median(gain[free])) / max(gain[free].std(), 1e-30)

        while True:
            def moved(level):
                change = np.where(free, move * np.clip(gain + level, -1, 1), 0)
                return np.where(free, np.clip(values + change, low, high), values)

            trial = moved(design.spend(lambda level: blend @ moved(level), budget))
            candidate = solve(blend @ trial, state)
            if candidate[2] < stress:
                break
            move /= 2
            if move < 1e-3:
                return blend @ values
        values, state = trial, candidate
        body, x, stress = state
        move = min(move * 1.5, 0.1)
    return blend @ values


# For a motion -------------------------------------------------------------------

class SymmetricDesign:
    def __init__(self, nodes, tets, cells, pattern):
        self.name = pattern
        self.groups = PATTERNS[pattern](nodes, tets, cells)
        self.weights = np.stack(list(self.groups.values()), axis=1)  # inset = weights @ values
        self.penalty = None



class DirectedDesign:
    """smoothing makes neighbors alike. It is the RMS difference between neighbors, in inset, that is
    as bad as missing the target by a hundredth of the object's size."""

    def __init__(self, nodes, tets, smoothing=0.5):
        self.name = "directed"
        self.weights = np.eye(len(tets))
        owners = unique_faces(tets)[2]
        one, two = owners[owners[:, 0] != owners[:, 1]].T
        difference = np.zeros((len(one), len(tets)))
        difference[np.arange(len(one)), one], difference[np.arange(len(one)), two] = 1, -1
        self.penalty = difference / (smoothing * np.sqrt(len(one))) * 0.01 * np.ptp(nodes, axis=0).max()


class Match(NamedTuple):
    miss: float         # RMS distance of the surface from its target
    strain: float       # largest stretch or squash of any piece
    force: float        # size of the total force at the held nodes that moved
    values: np.ndarray  # what the design varied, such as the inset of each group
    inset: np.ndarray   # (m,) inset of each tetrahedron
    nodes: np.ndarray   # (n, 3) perforated object at rest
    posed: np.ndarray   # (n, 3) and in the prescribed pose
    faces: np.ndarray   # (k, 3) its surface


def first_guess(design, nodes, tets, shape, held, surface, average, low=0.1, high=0.9, **material):
    """Values from the PDE: hold the whole target, take F in every tetrahedron, and choose the
    stiffnesses that best balance the forces at all nodes that nothing holds."""
    body = Body(nodes, orient(nodes, tets), np.union1d(held, surface), **material)
    x = body.equilibrium(np.zeros_like(nodes), shape)
    pushes = np.einsum("e,eij,eaj->eai", body.volume, body.piola(x), body.grad)  # nodal forces at stiffness 1
    weights = design.weights
    loose = np.ones(len(nodes), bool)
    loose[held] = False
    balance = np.stack([body.scatter(pushes * w[:, None, None])[loose].reshape(-1) for w in weights.T], axis=1)

    # Scaling every stiffness changes no shape, so the average is set by the material to spend.
    share = body.volume @ weights / body.volume.sum()
    heavy = 100 * np.linalg.norm(balance)
    target = np.append(np.zeros(len(balance)), heavy * np.interp(average, INSET, STIFFNESS))
    limits = np.interp([low, high], INSET, STIFFNESS)
    rows = [balance, heavy * share]
    if design.penalty is not None:  # more unknowns than the balance of forces settles
        rows.append(0.1 * np.linalg.norm(balance, 2) * design.penalty / np.linalg.norm(design.penalty, 2))
        target = np.append(target, np.zeros(len(design.penalty)))
    stiffness = lsq_linear(np.vstack(rows), target, limits).x
    return np.clip(np.interp(stiffness, STIFFNESS, INSET), low, high)


def carry(positions, mesh, nodes, tets, shape):
    """Positions of a perforated mesh when the input nodes move to shape and everything else keeps its
    place inside its input tetrahedron."""
    tet = np.zeros(len(positions), int)
    tet[mesh.tets.reshape(-1)] = np.repeat(mesh.parent, 4)
    corners, moved = nodes[tets[tet]], shape[tets[tet]]
    edges = lambda p: np.moveaxis(p[:, 1:] - p[:, :1], 1, 2)
    local = np.linalg.solve(edges(corners), (positions - corners[:, 0])[:, :, None])
    return moved[:, 0] + (edges(moved) @ local)[:, :, 0]


def motion(body, x, change):
    """How the equilibrium x moves when the rest positions move by change (n, 3)."""
    return -body.solve(body.stiffness(x), (body.rest_coupling(x) @ change.reshape(-1)).reshape(-1, 3))


def surface_motion(body, x, changes, surface):
    """Derivative of the surface nodes of the equilibrium x, one column per column of changes, a sparse
    matrix of changes to the rest coordinates. Solves from whichever side has fewer columns."""
    number = np.cumsum(np.repeat(body.free, 3)) - 1
    rows = number[(3 * surface[:, None] + np.arange(3)).reshape(-1)]
    pushes = (body.rest_coupling(x) @ changes)[np.repeat(body.free, 3)]
    body.factorize(body.stiffness(x))
    if changes.shape[1] <= len(rows):
        return -body.apply_factor(pushes.toarray())[rows]
    picks = np.zeros((len(number[np.repeat(body.free, 3)]), len(rows)))
    picks[rows, np.arange(len(rows))] = 1
    return -(pushes.T @ body.apply_factor(picks)).T


def fit_motion(design, nodes, tets, shape, held, surface, average=0.45, low=0.1, high=0.9, max_strain=0.5,
          iterations=15, values=None, **material):
    """Fit a design to a prescribed shape.

    design      a SymmetricDesign or a DirectedDesign
    shape       target position of every input node, (n, 3). Only the held and surface nodes must
                be meant. The rest are where the solver starts looking
    held        input nodes that are held at their target, such as a clamp and a grip
    surface     input nodes that should reach their target with nothing holding them
    average     the result uses as much material as a uniform inset of this size
    max_strain  largest stretch or squash allowed in any piece
    values      where to start, found by first_guess when left out
    """
    weights, count = design.weights, design.weights.shape[1]
    held, surface = np.asarray(held), np.asarray(surface)
    if values is None:
        values = first_guess(design, nodes, tets, shape, held, surface, average, low, high, **material)
    uniform = Design(nodes, tets, average)
    mesh, budget = uniform.mesh, uniform.volume(uniform.inset)

    # Rest coordinates are linear in the values: how much each one moves per unit of each value.
    owners, slope = mesh.owners, mesh.slope.reshape(-1)
    coordinate = np.arange(len(slope))
    by_inset = sparse.csr_matrix((np.tile(slope / 2, 2), (np.tile(coordinate, 2), np.repeat(owners.T, 3, axis=1).reshape(-1))),
                                 shape=(len(slope), len(tets)))
    changes = sparse.csr_matrix(by_inset @ weights)

    # Besides the target, keep the material, and settle what the surface cannot: alike neighbors, small steps.
    scale = np.sqrt(len(surface))
    penalty = np.zeros((0, count)) if design.penalty is None else scale * design.penalty

    def spend(values):
        """Shift all values together until the material is right."""
        shifted = lambda level: np.clip(values + level, low, high)
        return shifted(uniform.spend(lambda level: weights @ shifted(level), budget))

    def solve(values, near=None):
        body = Body(uniform.shape(weights @ values), mesh.tets, held, **material)
        if near:
            body.factor = near[0].factor
        start = near[1].copy() if near else carry(body.rest, mesh, nodes, tets, shape)
        start[held] = shape[held]
        x = body.equilibrium(np.zeros_like(body.rest), start)
        miss = (x[surface] - shape[surface]).reshape(-1)
        return body, x, (miss @ miss + ((penalty @ values) ** 2).sum())

    def strain(body, x):
        return np.abs(body.polar(x)[1] - 1).max()

    def off(x):
        return np.sqrt(((x[surface] - shape[surface]) ** 2).sum(axis=1).mean())

    with one_thread(1):
        values = spend(values)
        body, x, cost = state = solve(values)
        max_strain = max(max_strain, strain(body, x))
        for _ in range(iterations):
            moves = surface_motion(body, x, changes, surface)
            by_volume = changes.T @ body.scatter(body.volume[:, None, None] * body.grad).reshape(-1)
            heavy = 100 * np.linalg.norm(moves) / np.linalg.norm(by_volume)
            faint = 1e-4 * np.linalg.norm(moves) * np.eye(count)
            left = np.vstack([moves, heavy * by_volume, penalty, faint])
            right = np.concatenate([(shape - x[:len(nodes)])[surface].reshape(-1), [0], -penalty @ values, np.zeros(count)])
            step = lsq_linear(left, right, (low - values - 1e-9, high - values + 1e-9)).x

            size = 1.0
            while size > 1e-2:
                trial = spend(values + size * step)
                ahead = motion(body, x, (changes @ (trial - values)).reshape(-1, 3))
                candidate = solve(trial, (body, x + ahead))
                if candidate[2] < cost * (1 - 2e-3) and strain(*candidate[:2]) <= max_strain:
                    break
                size /= 2
            else:
                break
            values, state = trial, candidate
            body, x, cost = state

    gripped = held[np.linalg.norm(shape[held] - nodes[held], axis=1) > 1e-12]
    force = np.linalg.norm(body.internal(x)[gripped].sum(axis=0))
    return Match(off(x), strain(body, x), force, values, weights @ values, body.rest, x, mesh.faces)


def pose(nodes, turn, twist=lambda t: 0 * t):
    """Where a bar along x goes when its cross sections turn and twist by angles given as functions of
    the distance along it, from 0 to 1. The line through its middle keeps its length."""
    low, size = nodes.min(axis=0), np.ptp(nodes, axis=0)
    t = (nodes[:, 0] - low[0]) / size[0]
    offset = nodes - low - size / 2
    c, s = np.cos(twist(t)), np.sin(twist(t))
    y, z = c * offset[:, 1] - s * offset[:, 2], s * offset[:, 1] + c * offset[:, 2]

    fine = np.linspace(0, 1, 2001)
    middle = turn((fine[1:] + fine[:-1]) / 2)
    line = lambda f: np.interp(t, fine, np.append(0, np.cumsum(f(middle)))) * size[0] / 2000
    angle = turn(t)
    return low + size * [0, 0.5, 0.5] + np.stack(
        [line(np.cos) - y * np.sin(angle), line(np.sin) + y * np.cos(angle), z], axis=1)
