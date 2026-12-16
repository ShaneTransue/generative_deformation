"""Perforates a bar, dense at its clamped end and open at the other, and lets the optimizer do better.

Writes bar.obj and bar_optimized.obj for printing. The same bar as cpp/example/bar.cpp.
"""

import numpy as np

from fem import Body
from optimize import least_stress
from perforation import box, perforate, save_obj, volumes

size, rubber = (0.045, 0.02, 0.02), dict(young=3e6, poisson=0.4)  # meters, pascals
nodes, tets = box(size, (8, 4, 4))
clamped, tip = np.flatnonzero(nodes[:, 0] < 1e-9), np.flatnonzero(nodes[:, 0] > size[0] - 1e-9)
force = np.zeros_like(nodes)
force[tip, 1] = -0.2 * 9.81 / len(tip)  # 200 grams


def show(name, inset):
    part = perforate(nodes, tets, inset)
    body = Body(part.nodes, part.tets, clamped, **rubber)
    load = np.zeros_like(part.nodes)
    load[:len(nodes)] = force  # the input nodes come first
    x = body.equilibrium(load)
    save_obj(f"{name}.obj", part.nodes, part.faces)
    print(f"{name}: {len(part.tets)} pieces, {volumes(part.nodes, part.tets).sum() / np.prod(size):.0%} of the volume kept, "
          f"bends {(part.nodes - x)[tip, 1].mean() * 1000:.3f} mm, peak stress {body.von_mises(x).max() / 1e6:.4f} MPa")


graded = 0.8 - 0.5 * nodes[tets].mean(axis=1)[:, 0] / size[0]
show("bar", graded)
show("bar_optimized", least_stress(nodes, tets, graded, force, clamped, **rubber))
