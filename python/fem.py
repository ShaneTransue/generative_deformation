"""Implicit co-rotational finite elements on tetrahedra. Needs numpy and scipy.

Each element is linear elastic in a frame that follows its rotation R, taken from the polar
decomposition F = RS of its deformation gradient. Large rotations therefore cost nothing,
while stress stays linear in the strain S - I:

    energy density   mu |S - I|^2 + lambda/2 tr(S - I)^2
    stress           R (2 mu (S - I) + lambda tr(S - I) I)

Time steps are backward Euler, solved to convergence with Newton's method. The tangent is
exact, including the change of R, which optimize.py relies on.

    body = Body(nodes, tets, fixed=clamped_nodes, young=1e5, poisson=0.3)
    x = body.equilibrium(force)                    # static shape under a load, (n, 3)
    frames = body.simulate(force, 1 / 60, 120)     # positions over time, (120, n, 3)
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu

try:  # SuperLU makes many tiny BLAS calls, which run about 3x faster on one thread
    from threadpoolctl import threadpool_limits as one_thread
except ImportError:
    from contextlib import nullcontext as one_thread

SYMMETRIC = {"diag_pivot_thresh": 0.0, "options": {"SymmetricMode": True}}

TWIST = np.array([[[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [-1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 0]]])


class Body:
    def __init__(self, nodes, tets, fixed=(), young=1e5, poisson=0.3, density=1000.0):
        self.rest = np.asarray(nodes, float)
        self.tets = np.asarray(tets)
        self.mu = young / (2 * (1 + poisson))
        self.lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))

        edges = self.rest[self.tets[:, 1:]] - self.rest[self.tets[:, :1]]
        self.volume = np.linalg.det(edges) / 6
        if not (self.volume > 0).all():
            raise ValueError("every tetrahedron needs a positive volume")
        tail = np.linalg.inv(edges).transpose(0, 2, 1)
        self.grad = np.concatenate([-tail.sum(axis=1, keepdims=True), tail], axis=1)  # shape function gradients
        self.mass = self.scatter(np.broadcast_to(density * self.volume[:, None, None] / 4, (len(self.tets), 4, 1)))

        self.free = np.ones(len(self.rest), bool)
        self.free[list(fixed)] = False
        self.factor = self.last = None
        self._number_matrix()

    # Elasticity

    def polar(self, x):
        """U, s, Vt of every deformation gradient, with U Vt a proper rotation.
        Keeps the last answer, because energy, force and tangent all ask for the same x."""
        if self.last is not None and np.array_equal(self.last[0], x):
            return self.last[1]
        U, s, Vt = np.linalg.svd(np.einsum("eai,eaj->eij", x[self.tets], self.grad))
        mirrored = np.linalg.det(U) * np.linalg.det(Vt) < 0
        U[mirrored, :, 2] *= -1
        s[mirrored, 2] *= -1
        self.last = x.copy(), (U, s, Vt)
        return U, s, Vt

    def energy(self, x):
        strain = self.polar(x)[1] - 1
        return self.volume @ (self.mu * (strain ** 2).sum(axis=1) + self.lam / 2 * strain.sum(axis=1) ** 2)

    def piola(self, x):
        """Stress of each element, first Piola-Kirchhoff."""
        U, s, Vt = self.polar(x)
        return (U * self.principal(s)[:, None]) @ Vt

    def principal(self, s):
        """Principal co-rotated stresses from the principal stretches."""
        return 2 * self.mu * (s - 1) + self.lam * (s - 1).sum(axis=1, keepdims=True)

    def von_mises(self, x):
        a, b, c = self.principal(self.polar(x)[1]).T
        return np.sqrt(((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) / 2)

    def internal(self, x):
        """Gradient of the energy: the force needed at each node to hold the shape x."""
        return self.scatter(np.einsum("e,eij,eaj->eai", self.volume, self.piola(x), self.grad))

    def scatter(self, values):
        """Sum per-element corner values (m, 4, k) onto the nodes."""
        total = np.zeros((len(self.rest), values.shape[2]))
        np.add.at(total, self.tets, values)
        return total

    def modes(self, x, convex=False):
        """The tangent dP/dF is 2 mu I + sum of weight * mode x mode, with four 3x3 modes per element:
        a uniform stretch, and a twist about each principal axis for the change of R."""
        U, s, Vt = self.polar(x)
        pairs = np.stack([s[:, 1] + s[:, 2], s[:, 2] + s[:, 0], s[:, 0] + s[:, 1]], axis=1)
        twist = (self.lam * (s - 1).sum(axis=1, keepdims=True) - 2 * self.mu) / np.maximum(pairs, 1e-6)
        if convex:
            twist = np.maximum(twist, -self.mu)
        weights = np.column_stack([np.full(len(s), self.lam), twist])
        return weights, np.concatenate([(U @ Vt)[:, None], U[:, None] @ TWIST @ Vt[:, None]], axis=1)

    def blocks(self, x, convex=False):
        """Each element's tangent stiffness, (m, 12, 12) over its corners' coordinates."""
        weights, modes = self.modes(x, convex)
        pushed = np.einsum("ekij,eaj->ekai", modes, self.grad).reshape(len(self.tets), 4, 12)
        blocks = np.einsum("ek,eki,ekj->eij", weights, pushed, pushed)
        linear = 2 * self.mu * self.grad @ self.grad.transpose(0, 2, 1)
        for axis in range(3):
            blocks[:, axis::3, axis::3] += linear
        return blocks * self.volume[:, None, None]

    def stiffness(self, x, convex=False):
        """Tangent stiffness over the free coordinates. convex=True drops negative curvature."""
        self.matrix.data = np.bincount(self.slot, self.blocks(x, convex).reshape(-1)[self.kept], self.matrix.nnz)
        return self.matrix

    def rest_coupling(self, x):
        """How the internal forces change with the rest positions while x stays: a sparse matrix
        from all rest coordinates to all force coordinates."""
        U, s, Vt = self.polar(x)
        F = (U * s[:, None]) @ Vt
        push = np.einsum("e,eij,eaj->eai", self.volume, self.piola(x), self.grad)
        blocks = np.einsum("eai,ebk->eaibk", push, self.grad) - np.einsum("ebi,eak->eaibk", push, self.grad)
        blocks -= np.einsum("eaibj,ejk->eaibk", self.blocks(x).reshape(-1, 4, 3, 4, 3), F)
        dofs = (3 * self.tets[:, :, None] + np.arange(3)).reshape(-1, 12)
        rows, cols = np.repeat(dofs, 12, axis=1).reshape(-1), np.tile(dofs, 12).reshape(-1)
        return sparse.csr_matrix((blocks.reshape(-1), (rows, cols)), shape=(self.rest.size, self.rest.size))

    def _number_matrix(self):
        """Find the sparsity pattern once, where each element's entries go in it, and an
        elimination order that keeps its factorization sparse."""
        number = np.where(np.repeat(self.free, 3), np.cumsum(np.repeat(self.free, 3)) - 1, -1)
        dofs = number[(3 * self.tets[:, :, None] + np.arange(3)).reshape(len(self.tets), 12)]
        dofs = dofs.astype(np.int64)  # products of these pass 32 bits beyond about 15,000 nodes
        rows, cols = np.repeat(dofs, 12, axis=1).reshape(-1), np.tile(dofs, 12).reshape(-1)
        self.kept = np.flatnonzero((rows >= 0) & (cols >= 0))
        size = 3 * int(self.free.sum())
        keys, self.slot = np.unique(cols[self.kept] * size + rows[self.kept], return_inverse=True)
        starts = np.searchsorted(keys, np.arange(size + 1, dtype=np.int64) * size)
        self.matrix = sparse.csc_matrix((np.zeros(len(keys)), keys % size, starts), shape=(size, size))

        # SuperLU's minimum degree ordering, found on the node graph where it is cheap.
        graph = sparse.csc_matrix((np.ones(len(keys)), keys % size, starts), shape=(size, size))[::3, ::3]
        graph = graph + sparse.diags(np.asarray(graph.sum(axis=0)).reshape(-1))
        with one_thread(1):
            order = np.argsort(splu(graph.tocsc(), permc_spec="MMD_AT_PLUS_A", **SYMMETRIC).perm_c)
        self.order = (3 * order[:, None] + np.arange(3)).reshape(-1)

    # Solvers

    def solve(self, matrix, right):
        """Solve for the free nodes. The fixed ones get zero.

        Tangents change little from one solve to the next, so the last factorization is kept as a
        preconditioner for conjugate gradients and only replaced when that stops working well."""
        right = right[self.free].reshape(-1)
        answer = np.zeros_like(self.rest)
        if self.factor is not None:
            nearby = LinearOperator(matrix.shape, self.apply_factor)
            found, failed = cg(matrix, right, rtol=1e-10, maxiter=25, M=nearby)
            if not failed and np.linalg.norm(matrix @ found - right) <= 1e-8 * np.linalg.norm(right):
                answer[self.free] = found.reshape(-1, 3)
                return answer
        self.factorize(matrix)
        answer[self.free] = self.apply_factor(right).reshape(-1, 3)
        return answer

    def factorize(self, matrix):
        ordered = matrix.tocsc()[self.order][:, self.order]
        self.factor = splu(ordered, permc_spec="NATURAL", **SYMMETRIC)

    def apply_factor(self, right):
        """Solve with the last factorization, for one or several columns over the free coordinates."""
        answer = np.empty_like(right)
        answer[self.order] = self.factor.solve(right[self.order])
        return answer

    def minimize(self, x, force, inertia=0.0, toward=0.0, tolerance=1e-9, iterations=100):
        """Newton's method on energy(x) - force.x + sum of inertia/2 |x - toward|^2."""
        def total(x):
            return self.energy(x) + (inertia * (x - toward) ** 2).sum() / 2 - (force * (x - self.rest)).sum()

        size = np.ptp(self.rest, axis=0).max()
        pull = sparse.diags(np.repeat(np.broadcast_to(inertia, (len(x), 1))[self.free], 3))
        value = total(x)
        for _ in range(iterations):
            downhill = (force - self.internal(x) - inertia * (x - toward)) * self.free[:, None]
            step = self.solve(self.stiffness(x) + pull, downhill)
            if (step * downhill).sum() <= 0:  # negative curvature, as when a strut buckles
                step = self.solve(self.stiffness(x, convex=True) + pull, downhill)
            if np.abs(step).max() < tolerance * size:
                return x + step
            slope, scale = (step * downhill).sum(), 1.0
            while (trial := total(x + scale * step)) > value - 1e-4 * scale * slope + 1e-13 * abs(value):
                scale /= 2
                if scale < 1e-10:
                    raise RuntimeError("the line search failed")
            x, value = x + scale * step, trial
        raise RuntimeError("Newton's method did not converge")

    def equilibrium(self, force, x=None):
        """Static shape under nodal forces (n, 3), searched for from x or the rest shape."""
        with one_thread(1):
            return self.minimize(self.rest if x is None else x, force)

    def step(self, x, v, force, h):
        """One backward Euler step of length h. Returns the new positions and velocities."""
        new = self.minimize(x, force, self.mass / h ** 2, x + h * v)
        return new, (new - x) / h

    def simulate(self, force, h, steps):
        """Positions after each of a number of steps, starting at rest."""
        x, v, frames = self.rest, np.zeros_like(self.rest), []
        with one_thread(1):
            for _ in range(steps):
                x, v = self.step(x, v, force, h)
                frames.append(x)
        return np.array(frames)
