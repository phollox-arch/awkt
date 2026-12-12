# Examples: Non-Newtonian Flows, Radiation, Magnetostatics & Microwaves

1. [`non_newtonian_channel.py`](../../examples/non_newtonian_channel.py) — low-Re Bingham–Papanastasiou yield-stress channel flow
2. [`radiation_cooled_block.py`](../../examples/radiation_cooled_block.py) — coupled conduction, P1 participating radiation, and Stefan–Boltzmann boundary cooling
3. [`coil_magnetostatics_2d.py`](../../examples/coil_magnetostatics_2d.py) — 2D dual-coil magnetostatics with nonlinear saturating iron core
4. [`microwave_heating_3d.py`](../../examples/microwave_heating_3d.py) — 3D H(curl) `2.45 GHz` WR-340 waveguide heating of a lossy dielectric sample

---

## 1. Non-Newtonian Yield-Stress Channel (`non_newtonian_channel.py`)

- **Domain**: `[0, 2.0] x [0, 0.2]` m (`30 x 16` `quad4` mesh).
- **Physics**: `NonNewtonianNavierStokesForm(..., model="bingham", yield_stress=1.2, plastic_viscosity=0.1, papanastasiou_m=30.0)` ([*Papanastasiou, 1987*](../references.md#papanastasiou-1987)) with exact shear-rate derivatives in `K_vv`.
- **Output**: Converges in 19 Newton iterations (`||R|| = 4.246e-09`) with plug-like centerline flattening (`Bingham plug peak v_x: 0.2250 m/s`, `Pressure drop: 40.434 Pa`), exporting `examples/results/non_newtonian_channel/non_newtonian_channel.vtu`.

---

## 2. Coupled Conduction & P1 Thermal Radiation (`radiation_cooled_block.py`)

- **Domain**: `[0, 1.0] x [0, 0.25]` m participating ceramic slab (`k = 4.0 W/(m·K)`, `kappa = 3.5 m⁻¹`, `sigma_s = 1.0 m⁻¹`).
- **Physics**: Combines `DiffusionForm("T")` + `P1RadiationForm("G", "T")` ([*Jeans, 1917*](../references.md#jeans-1917); [*Modest, 2013*](../references.md#modest-2013)) + `ThermalRadiationBCForm("T", t_inf=300.0)` on the right face + `MarshakRadiationBCForm("G", "T")` ([*Marshak, 1947*](../references.md#marshak-1947)) on enclosure boundaries, with `hot_left` fixed at `T = 1200 K`.
- **Output**: Converges in 5 Newton iterations (`||R|| = 1.839e-08`), yielding `T ∈ [671.83, 1200.00] K` and `G ∈ [7.61e4, 4.25e5] W/m²`, written to `examples/results/radiation_cooled_block/radiation_cooled_block.vtu`.

---

## 3. 2D Coils & Nonlinear Iron Core (`coil_magnetostatics_2d.py`)

- **Domain**: `[-0.1, 0.1]²` m (`32 x 32` `quad4` mesh) partitioned into `air`, `iron_core`, `coil_plus` (`+5e6 A/m²`), and `coil_minus` (`-5e6 A/m²`).
- **Physics**: `Magnetostatics2DForm("Az")` with nonlinear `B–H` reluctivity function on `iron_core` and `compute_magnetic_field_2d` flux recovery.
- **Output**: Converges in 3 Newton iterations (`||R|| = 6.790e-09`), reporting `Max |A_z|: 4.2936e-03 Wb/m` and `Peak |B|: 0.175 T`, written to `examples/results/coil_magnetostatics_2d/coil_magnetostatics_2d.vtu`.

---

## 4. 3D H(curl) Microwave Heating (`microwave_heating_3d.py`)

- **Domain**: `0.086 x 0.043 x 0.18` m 3D `tet4` WR-340 rectangular waveguide (`air` + lossy dielectric `sample` with `eps_r = 3.2`, `eps_imag = 0.35`).
- **Physics**: Allocates Nédélec edge fields `Field.edge("E_re")` and `Field.edge("E_im")` ([*Nédélec, 1980*](../references.md#nédélec-1980)), solves `MicrowaveFrequencyForm` (`2.45 GHz`) with `TE10` excitation + absorbing `MicrowavePortBCForm` ports ([*Jin, 2014*](../references.md#jin-2014)) and PEC walls, extracts `Q_microwave` via `compute_microwave_heating`, and solves steady heat conduction (`DiffusionForm`).
- **Output**: `Peak |E|: 1894.3 V/m`, `Peak Q_mw: 26.57 kW/m³`, `T ∈ [295.00, 297.31] K`, written to `examples/results/microwave_heating_3d/microwave_heating_3d.vtu`.

---

| [← Previous: 06 — Solids, Beams, Pipes & Shells](./06_solids_and_structures_examples.md) | [↑ Examples Index](./README.md) | [Next: 08 — Turbulence Modeling (LES & RANS) →](./08_turbulence_examples.md) |
| --- | --- | --- |
