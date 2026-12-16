# Perforation

Procedural generation of elastic structures provides the fundamental basis for controlling and designing 3D printed
deformable object behaviors. The automation through generative algorithms provides flexibility in how design and
functionality can be seamlessly integrated into a cohesive process that generates 3D prints with variable elasticity.
Generative deformation introduces an automated method for perforating existing volumetric structures, promoting
simulated deformations, and integrating stress analysis into a cohesive pipeline model that can be used with existing
consumer-level 3D printers with elastic material capabilities. In this work, we present a consolidated implementation of
the design, simulate, refine, and 3D print procedure based on the automated generation of heterogeneous lattice
structures. We utilize Finite Element Analysis (FEA) metrics to generate perforated deformation models that adhere to
deformation behaviors created within our design environment. We present the core algorithms, automated pipeline, and 3D
printed deformations of various objects. Quantitative results illustrate how the heterogeneous geometric structure can
influence elastic material behaviors towards design objectives. Our method provides an automated open-source tool for the
rapid-prototyping of elastic 3D prints.

![Three perforated bars twisted a quarter turn each way, colored by von Mises stress](media/rotation_three.webp)

This is a small implementation of the method in *Generative Deformation: Procedural Perforation for Elastic Structures*.

| | Needs | What it has |
|---|---|---|
| [`python/`](python) | numpy, scipy | perforation, solver, patterns, optimization |
| [`cpp/`](cpp) | a C++17 compiler | perforation and solver, header only |

## Python

```python
import numpy as np
from perforation import box, perforate, save_obj
from fem import Body

nodes, tets = box((0.045, 0.02, 0.02), (8, 4, 4))        # or load_tets("part") for part.node + part.ele
part = perforate(nodes, tets, 0.4)                       # one inset, or one per tetrahedron
save_obj("part.obj", part.nodes, part.faces)

clamped = np.flatnonzero(part.nodes[:, 0] < 1e-9)
force = np.zeros_like(part.nodes)
force[np.flatnonzero(nodes[:, 0] > 0.045 - 1e-9), 1] = -0.02          # the input nodes come first
body = Body(part.nodes, part.tets, clamped, young=3e6, poisson=0.4)
shape = body.equilibrium(force)
stress = body.von_mises(shape)                           # one per piece
```

```
cd python
pip install -r requirements.txt
python example_bar.py         # a bar under a weight, before and after optimizing
python example_motion.py      # a bar that should bend only in its middle
pytest
```

## C++

Add `cpp/include` to the include path.

```cpp
#include <perforation/perforation.h>
using namespace perforation;

TetrahedralMesh bar;
BoxMesh::make({0.045, 0.02, 0.02}, {8, 4, 4}, bar);      // or MeshFile::read("part", bar)

PerforatedMesh part;
Perforator::perforate(bar, RealArray(bar.tetrahedra.size(), 0.4), part);
MeshFile::writeObj("part.obj", part.nodes, part.surface);
```

[`cpp/example/bar.cpp`](cpp/example/bar.cpp) goes on to load the bar and read its stresses.

```
cmake -S cpp -B build
cmake --build build --config Release
ctest --test-dir build -C Release
```

## How it works

**Windows.** Each face is inset towards its incenter by a fraction: near 0 leaves thin struts, and 1 closes the face.
The material around the four windows of a tetrahedron is always the same 22 smaller tetrahedra, 4 at the corners and 18
along the edges. Two neighbors share one window, sized by the mean of their insets, so the pieces always fit together.

**Solver.** Co-rotational finite elements: each piece is linear elastic in a frame that turns with it. `equilibrium`
finds the shape at rest under a load, and `step` moves the body forward in time with implicit (backward Euler) steps.

![One bar twisted a quarter turn each way](media/rotation_one.webp)

**Choosing the insets for a load.** `least_stress` keeps the amount of material and moves it to where it lowers the peak
stress. The window corners move linearly with the insets, so the derivative goes through the whole solve exactly.

**Choosing the insets for a motion.** Say where the clamp, the grip and the surface between them should go. With the
deformation gradient F known, the balance of forces Div(k P(F)) = 0 becomes a linear equation for the stiffness k, and so
for the insets. `fit_motion` starts from its solution and refines it on the perforated part. There are two kinds of design:

- `SymmetricDesign` varies the few values of a pattern, so the part stays about equally stiff in every direction.
- `DirectedDesign` varies every tetrahedron. It follows the motion more closely, and leaves other directions to chance.

## A drone arm

The arm carries 20 N of thrust while its guard is knocked from the side with 30 N. On the left its insets were graded by
hand. On the right `least_stress`'s method chose them, at 2 GPa plastic and the same color scale.

![The drone arm before and after](media/drone_before_after.jpg)

| Arm | Material | 99% of the stress is below | Largest movement |
|---|---|---|---|
| Graded by hand (left) | 245 cm³ | 5.65 MPa | 6.2 mm |
| The same inset everywhere | 170 cm³ | 4.06 MPa | 5.8 mm |
| Optimized (right) | 170 cm³ | 2.10 MPa | 3.9 mm |

The hand-graded arm was shaped to look good, so the even arm is the fairer comparison: half the stress with the same
material.

## More parts

The stresses are solved on the full perforated meshes. Except for the drone arm, the insets were graded by hand. Click
for the video.

| | |
|---|---|
| [![Rover wheel](media/rover.webp)](media/rover.mp4) | [![Robot gripper](media/robot_arm.webp)](media/robot_arm.mp4) |
| [![Drone arm](media/drone_optimized.webp)](media/drone_optimized.mp4) | [![Front wing](media/f1.webp)](media/f1.mp4) |

![Rover wheel on a rock](media/rover.jpg)

## Limits

- This is the compressed, released version of the original code, intended for a minimal setup. The original's interactive
  design application is not included.
- **Struts are one piece thick, which makes them too stiff.** With pieces half the size, the bar in `example_bar.py`
  bends 27% more and 99% of its stress is below a value 35% higher. Comparisons hold up better: optimizing lowers that
  stress by 29% with the normal pieces and by 27% with the smaller ones. Use the numbers to compare designs, and test a
  real part.
- The optimizer serves the one load or motion it is given.
- The material is linear elastic. There is no plasticity, failure or contact.
- The wheel's contact with the rock was solved by a separate script and had not fully settled, so its picture is
  approximate.
- The C++ version perforates and solves. Optimization is only in Python.
- Very thin insets can be below what a printer can make. `perforate(..., absolute=True)` takes the strut width instead.

## License

[MIT](LICENSE)
