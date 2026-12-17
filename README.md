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

*Homogeneous insets (left) and two heterogeneous inset patterns (center, right), with one end of each bar rotated a
quarter turn in both directions. Elements are colored by von Mises stress, and the value below each bar is its 99th
percentile.*

This small library provides a lightweight implementation of the method in *Generative Deformation: Procedural Perforation
for Elastic Structures* for automated tetrahedral mesh perforation. The included Python version includes the optimization
code for distributing heterogeneous inset values for prescribed deformation behaviors.

| | Needs | What it has |
|---|---|---|
| [`python/`](python) | numpy, scipy | perforation, solver, patterns, optimization |
| [`cpp/`](cpp) | a C++17 compiler | perforation and solver, header only |

## Python

The Python implementation provides the complete process: a volumetric mesh is perforated, simulated using FEA, and
exported as a 3D printable surface mesh. Inset values are provided as a single value for a homogeneous structure, or as
one value per tetrahedron for a heterogeneous structure.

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

Two examples are included. The first reduces the stress within a bar that supports a weight at its free end, and the
second generates a bar that adheres to a prescribed bend within its middle section. Both export the resulting surface
meshes for printing.

```
cd python
pip install -r requirements.txt
python example_bar.py         # a bar under a weight, before and after optimizing
python example_motion.py      # a bar that should bend only in its middle
pytest
```

## C++

The C++ implementation provides the perforation algorithm and the FEA simulation as a header-only library with no
external dependencies. It is integrated into an existing project by adding `cpp/include` to the include path.

```cpp
#include <perforation/perforation.h>
using namespace perforation;

TetrahedralMesh bar;
BoxMesh::make({0.045, 0.02, 0.02}, {8, 4, 4}, bar);      // or MeshFile::read("part", bar)

PerforatedMesh part;
Perforator::perforate(bar, RealArray(bar.tetrahedra.size(), 0.4), part);
MeshFile::writeObj("part.obj", part.nodes, part.surface);
```

The complete example in [`cpp/example/bar.cpp`](cpp/example/bar.cpp) extends this process to simulate the perforated bar
under an applied load and evaluate the resulting von Mises stress. The example and the tests are built using CMake.

```
cmake -S cpp -B build
cmake --build build --config Release
ctest --test-dir build -C Release
```

## Method

### Volumetric Perforation

The perforation of a volumetric mesh is derived from a simple inset operation that is applied to each triangular face of
every tetrahedron. Each face is inset towards its incenter by a value within [0, 1], where values near 0 generate thin
members and a value of 1 results in a solid face. The remaining material of each perforated tetrahedron is then
decomposed into 22 micro-tetrahedra: 4 corner elements, and 6 edge elements composed of 3 micro-tetrahedra each.

Where neighboring tetrahedra have different inset values, the interface between them uses the mean of both values. This
ensures that the elements on both sides of the interface align, and that the result forms a cohesive mesh. The same set
of nodes therefore defines both the simulation mesh and the closed surface mesh that is used for 3D printing.

### Finite Element Analysis

Elastic deformations are simulated using a co-rotational finite element formulation, in which each element is linear
elastic within a local frame that follows its rotation. This allows for large rotations without introducing artificial
stress. The `equilibrium` function obtains the static deformation of a structure under an applied load, and the `step`
function provides dynamic simulation through implicit (backward Euler) integration. The von Mises stress of each element
is then used to evaluate the structure.

![One bar twisted a quarter turn each way](media/rotation_one.webp)

### Stress-Based Optimization

Given an applied load, `least_stress` redistributes a fixed amount of material to reduce the peak stress within the
structure. The inset values of all elements are adjusted using the gradient of the stress with respect to each inset.
Since the nodes generated by the perforation move linearly with the inset values, this gradient is evaluated exactly
through the complete simulation of the perforated mesh.

Two optional parameters control the resulting distribution:

- `evenness` promotes similar inset values between neighboring elements, from 0 (default) to 1. It is applied where the
  stress is low, and fades out towards the elements with the highest stress, which remain free to vary.
- `saving` reduces the total amount of material by the given fraction, such as 0.1. The optimization determines where
  the material is removed.

```python
from optimize import least_stress

inset = least_stress(nodes, tets, 0.5, force, clamped, evenness=1, saving=0.1, young=3e6, poisson=0.4)
```

Here, `force` contains the applied load of each input node, and `clamped` the indices of the input nodes that are fixed.

### Prescribed Deformation Behaviors

Given a prescribed deformation, `fit_motion` generates the inset values that promote this behavior. The objective is
defined by the displacement of the constrained ends of the structure and of the surface between them. Since the
deformation gradient F is known, the equilibrium condition Div(k P(F)) = 0 is reduced to a linear partial differential
equation for the stiffness distribution k, which provides the initial inset values. These are then refined through
simulation of the perforated mesh. Two classes of design are provided:

- `SymmetricDesign` controls a small set of values within a symmetric pattern. This maintains a similar stiffness in all
  directions.
- `DirectedDesign` controls the inset value of every tetrahedron. This adheres more closely to the prescribed
  deformation, but does not control how the structure behaves in other directions.

## Drone Arm

To illustrate how the distribution of inset values influences the stress within a functional part, the method is applied
to the arm of a drone. The arm is fixed to the body, and its motor mount is subject to 25 N of thrust and the 0.3 N·m
reaction torque of the propeller (yellow arrows), using a plastic material with a stiffness of 2 GPa. The homogeneous
arm uses an inset value of 0.5 for every element (left). The stress-based optimization starts from this arm, and generates
heterogeneous inset values (right) using an `evenness` of 1 and a `saving` of 0.1. Both results use the same color scale, and the figure links to an animation of
the optimized arm under varying thrust, where the deformation is shown 5 times larger.

[![The drone arm before and after](media/drone_before_after.jpg)](media/drone_optimized.mp4)

The following table compares both results under the same load. Stress is reported as the 99th percentile of the von Mises
stress over all elements. The optimized arm uses 10% less material than the homogeneous arm,
and reduces this stress by 57%. Since the guard supports little of this load, its inset values are reduced the most; an
impact on the guard is not considered. Compared to a solid arm, the optimized arm uses 66% less material, while its stress
is approximately 20 to 25% higher when both are simulated using refined elements.

| Arm | Material | 99% of the stress is below | Largest movement |
|---|---|---|---|
| Homogeneous (left) | 170 cm³ | 3.99 MPa | 7.6 mm |
| Optimized (right) | 153 cm³ | 1.73 MPa | 3.9 mm |

## Limitations

- This is the compressed, released version of the original code, intended for a minimal setup. The interactive design
  application of the original is not included.
- **The simulation overestimates stiffness.** Each member of the perforated structure is only one element thick. When the
  elements of the bar in `example_bar.py` are refined to half of their size, its deflection increases by 27% and its 99th
  percentile stress by 35%. Relative comparisons between designs are more reliable: the optimization reduces this stress
  by 29% using the original elements, and by 27% using the refined elements. Final designs should be verified through
  physical testing.
- The optimization considers a single applied load or a single prescribed deformation.
- The material model is linear elastic, and does not include plasticity, failure, or contact.
- The C++ implementation provides perforation and simulation. The optimization is only available in Python.
- Small inset values can generate members that are thinner than the resolution of a consumer-level printer. The thickness
  can instead be specified in the units of the mesh using `perforate(..., absolute=True)`.

## License

[MIT](LICENSE)
