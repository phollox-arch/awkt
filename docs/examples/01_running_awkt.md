# How to Run AWKT (From Gmsh to ParaView)

Right now, **AWKT is a Python library** (similar to FEniCS), not a standalone GUI or YAML/config CLI application. It is **cross-platform** (Windows, Linux, macOS) and **command-line oriented**: you write a `.py` simulation script using any syntax-highlighted editor (**VS Code** with its built-in terminal, **Spyder**, or **Notepad++** paired with Command Prompt / PowerShell / Terminal), execute it from the terminal, and inspect results externally—just like [`examples/thermoelastic_plate.py`](../../examples/thermoelastic_plate.py).

---

## Step 1: Get AWKT and set up Python

Clone with Git (`git clone https://github.com/phollox-arch/awkt.git`) or download and extract the **ZIP archive** from GitHub, then open a terminal inside the repository folder and install AWKT in editable mode:

- **Windows (PowerShell / Command Prompt)**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  pip install -e .
  ```
- **Linux / macOS** (or run `./scripts/setup_venv.sh` after `chmod +x scripts/setup_venv.sh`):
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -e .
  ```

---

## Step 2: Build and name your mesh in Gmsh (`case.msh`)

In Gmsh, build your geometry, generate the mesh, and assign **Physical Group names** to every region you will reference:

- The volume/surface domain itself (for example, `"fluid"` or `"steel"`), and
- Each boundary where you will apply a boundary condition (for example, `"inlet"`, `"outlet"`, `"walls"`).

Save the mesh as `case.msh`. (For 2D meshes where Gmsh writes a zero Z coordinate, `read_gmsh` drops Z automatically unless `spatial_dim=3` is requested.)

---

## Step 3: Write a Python simulation script (`run_case.py`)

Every AWKT simulation follows the same 6-step pipeline:

```python
from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    read_gmsh,
    write_vtu,
)

# 1. Load the Gmsh mesh (with your Physical Group names)
geom = read_gmsh("case.msh")

# 2. Load materials (built-in presets, CoolProp, or custom numbers/callables)
mdb = MaterialDB.with_defaults(["water"])

# 3. Pick the physics (WeakForm) and assign a material to each domain
flow = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
mdb.assign("fluid", flow, "water")

# 4. Declare unknown fields on the mesh and build the Assembler
dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
asm = Assembler(geom, dof_mgr, mdb, [flow])

# 5. Set boundary conditions and solve (prints residuals per iteration by default)
bcs = [
    DirichletBC("v", boundaries=("inlet",), value=[0.1, 0.0]),
    DirichletBC("v", boundaries=("walls",), value=[0.0, 0.0]),
    DirichletBC("p", boundaries=("outlet",), value=0.0),
]
sol = NewtonRaphsonSolver(asm, line_search=True).solve(bcs=bcs)

# 6. Extract solution fields and export for ParaView
v = dof_mgr.extract_field(sol, "v")
p = dof_mgr.extract_field(sol, "p")
write_vtu("result.vtu", geom, point_data={"velocity": v, "pressure": p})
```

---

## Step 4: Run it and open ParaView

```bash
python run_case.py
```

Open `result.vtu` in **ParaView** (or export transient snapshots using `write_pvd` to animate time series).

---

## Note on future config-driven workflows

AWKT currently does not include a YAML parser or `awkt run case.yaml` CLI—everything is driven from Python scripts. If an OpenFOAM/MOOSE-style directory + config workflow is added later, it would simply wrap these same 6 steps.

---

| [← Examples Index](./README.md) | [↑ Toolbox Docs](../README.md) | [Next: 02 — Coupled Thermo-Elastic Plate →](./02_example_thermoelastic_plate.md) |
| --- | --- | --- |
