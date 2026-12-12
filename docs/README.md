# AWKT Toolbox Documentation

**AWKT (Aguacate Finite-Element Multiphysics Toolbox)** is a modular, Numba-accelerated multiphysics finite element solver written in Python. This top-level folder provides a **primer on AWKT's architecture and physics capabilities**, while step-by-step worked examples live under [`docs/examples/`](./examples/README.md).

## Toolbox Primer & Capabilities

1. [01 — Core Architecture, Meshes, Materials & Solvers](./01_toolbox_architecture.md)
2. [02 — Fluid Dynamics (Euler, Navier–Stokes, MRF, Non-Newtonian & Tensor Transport)](./02_fluid_dynamics.md)
3. [03 — Heat Transfer, Two-Phase Boiling (`CoolProp`) & Thermal Radiation](./03_thermal_boiling_and_radiation.md)
4. [04 — Solid Mechanics, Hyperelasticity, Stress Recovery, Beams, Pipes & Shells](./04_solid_mechanics_and_structures.md)
5. [05 — Electromagnetics, 3D H(curl) Coils & RF Microwaves](./05_electromagnetics_and_microwaves.md)
6. [Global Literature References (DOIs, ISBNs & Sources)](./references.md)

## Worked Examples

- [Examples Guide (`docs/examples/README.md`)](./examples/README.md)
  - [01 — Running AWKT (Gmsh to ParaView)](./examples/01_running_awkt.md)
  - [02 — Coupled Thermo-Elastic Plate](./examples/02_example_thermoelastic_plate.md)
  - [03 — Heated 2D Pipe: Convection–Diffusion to CoolProp Boiling](./examples/03_heated_pipe_convection_and_boiling.md)
  - [04 — Steady & Transient Incompressible Navier–Stokes (including 6-Blade MRF Pump)](./examples/04_navier_stokes_examples.md)
  - [05 — Hydrodynamic Linear Stability Analysis (Cylinder Hopf & 3D Taylor–Couette)](./examples/05_linear_stability_examples.md)
  - [06 — Solid Mechanics Stress Analysis, Beams, Pipes & Shells](./examples/06_solids_and_structures_examples.md)
  - [07 — Non-Newtonian Flows, Radiation, Magnetostatics & 3D Microwaves](./examples/07_non_newtonian_radiation_em_microwaves.md)
  - [08 — Turbulence Modeling (3D WALE LES & High-Re RANS Backward-Facing Step)](./examples/08_turbulence_examples.md)

## Script Templates

- [Starter Script Templates (`templates/README.md`)](../templates/README.md) — ready-to-copy skeletons for linear static, steady nonlinear, transient, and 3D `PETScBackend` simulations.

---

## Visualization & Postprocessing (ParaView)

AWKT does not ship a built-in GUI viewer; scripts export field results to **VTK UnstructuredGrid (`.vtu`)** and **ParaView Data time-series (`.pvd`)** files via `write_vtu` and `write_pvd` (`awkt.io`):

- **[ParaView](https://www.paraview.org/) (recommended, open-source)**: Must be installed separately on your workstation to interactively view meshes, scalar/vector/tensor fields, contours, streamlines, and transient `.pvd` animations (or export renders to `ParaView` from any `examples/results/<case>/` directory).
- **Other OSS `.vtu` viewers**: **[PyVista](https://pyvista.org/)** (Python/Jupyter scripted plotting), **[VisIt](https://visit-dav.github.io/visit-website/)**, and **[ParaView Glance](https://kitware.github.io/paraview-glance/)** (browser-based viewer) all read AWKT's `.vtu` files natively with no format changes.
