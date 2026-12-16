"""Prescribes how a bar should move, and finds the perforation that makes it do so, with both classes of design.

One end is clamped, the other is gripped and turned by 30 degrees, and all of the bending should happen in the
middle. Takes a minute or two.
"""

import numpy as np

from optimize import DirectedDesign, SymmetricDesign, fit_motion, pose
from perforation import box, save_obj

length, width, cells = 0.045, 0.02, (8, 4, 4)
nodes, tets = box((length, width, width), cells)
middle = lambda t: np.clip(3 * t - 1, 0, 1) ** 2 * (3 - 2 * np.clip(3 * t - 1, 0, 1))
shape = pose(nodes, turn=lambda t: np.radians(30) * middle(t))

ends = np.isclose(nodes[:, 0], 0) | np.isclose(nodes[:, 0], length)
sides = (np.isclose(nodes[:, 1:], 0) | np.isclose(nodes[:, 1:], width)).any(axis=1) & ~ends
for name, design in (("symmetric", SymmetricDesign(nodes, tets, cells, "figure 7 B")), ("directed", DirectedDesign(nodes, tets))):
    best = fit_motion(design, nodes, tets, shape, np.flatnonzero(ends), np.flatnonzero(sides), young=3e6, poisson=0.4)
    save_obj(f"motion_{name}.obj", best.nodes, best.faces)
    print(f"{name}: the surface is off by {best.miss * 1000:.2f} mm, largest strain {best.strain:.0%}")
