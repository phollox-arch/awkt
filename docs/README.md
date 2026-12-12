# AWKT Toolbox Documentation

**AWKT (Aguacate Finite-Element Multiphysics Toolbox)** is a modular, Numba-accelerated multiphysics finite element solver written in Python. This top-level folder provides a **primer on AWKT's architecture and physics capabilities**, while step-by-step worked examples live under [`docs/examples/`](./examples/README.md).

## Toolbox Primer & Capabilities

1. [01 — Core Architecture, Meshes, Materials & Solvers](./01_toolbox_architecture.md)
2. [02 — Fluid Dynamics (Euler, Navier–Stokes, MRF, Non-Newtonian & Tensor Transport)](./02_fluid_dynamics.md)
3. [03 — Heat Transfer, Two-Phase Boiling (`CoolProp`) & Thermal Radiation](./03_thermal_boiling_and_radiation.md)
4. [04 — Solid Mechanics, Hyperelasticity, Stress Recovery, Beams, Pipes & Shells](./04_solid_mechanics_and_structures.md)
5. [05 — Electromagnetics, 3D H(curl) Coils & RF Microwaves](./05_electromagnetics_and_microwaves.md)

## Worked Examples

- [Examples Guide (`docs/examples/README.md`)](./examples/README.md)
  - [01 — Running AWKT (Gmsh to ParaView)](./examples/01_running_awkt.md)
  - [02 — Coupled Thermo-Elastic Plate](./examples/02_example_thermoelastic_plate.md)
  - [03 — Heated 2D Pipe: Convection–Diffusion to CoolProp Boiling](./examples/03_heated_pipe_convection_and_boiling.md)
  - [04 — Steady & Transient Incompressible Navier–Stokes (including 6-Blade MRF Pump)](./examples/04_navier_stokes_examples.md)
  - [05 — Solid Mechanics Stress Analysis, Structural Pipes & Shells](./examples/05_solids_and_structures_examples.md)
  - [06 — Non-Newtonian Flows, Radiation, Magnetostatics & 3D Microwaves](./examples/06_non_newtonian_radiation_em_microwaves.md)
