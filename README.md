# Phase-Field Modeling of Fatigue Crack Growth Coupled with Elastoplasticity (Julia / Gridap)

Open-source Julia / [Gridap.jl](https://github.com/gridap/Gridap.jl) finite-element implementation for 2D plane-strain phase-field fatigue crack growth coupled with $J_2$ elastoplasticity.

Based on:

> P. Zhang, K. Tang, S.-T. Tu, *Phase-field modeling of fatigue crack growth coupled with elastoplasticity: An open-source Julia implementation*, **Theoretical and Applied Fracture Mechanics**, 145 (2026) 105683.  
> DOI: [10.1016/j.tafmec.2026.105683](https://doi.org/10.1016/j.tafmec.2026.105683)

---

## Features

- **Effective-stress $J_2$ elastoplasticity** (`src/plasticity.jl`, `src/materials.jl`):
  - Full 3D plane-strain stress/strain tracking ($\varepsilon^e_{33} = -\varepsilon^p_{33}$, $\tilde{\sigma}_{33} \ne 0$) with yield evaluated in the undamaged effective stress space.
  - Classical von Mises yield criterion $F = \tilde{\sigma}_{\mathrm{eq}} - \kappa(\alpha_p) \le 0$ with exact closed-form return mapping for linear isotropic hardening and safeguarded Newton–bisection return mapping for power-law isotropic hardening.
- **AT2 phase-field fatigue model** (`src/energy.jl`, `src/phasefield.jl`):
  - 3D plane-strain Amor volumetric–deviatoric energy split ($\psi^{e+} = \frac{K}{2}\langle\mathrm{tr}\,\boldsymbol{\varepsilon}^e\rangle_+^2 + G\|\mathrm{dev}\,\boldsymbol{\varepsilon}^e\|^2$, $K = \lambda + \frac{2}{3}G$).
  - Crack-driving history $\mathcal{H} = \max_{\tau \le t}[\psi^{e+} + \beta\psi^p]$ and threshold-based fatigue degradation $f(\bar{\alpha})$.
  - Coupled staggered $(u, d)$ loop with full step-start state rollback (`plastic_states`, $\mathcal{H}$, $d_{\min}$).
- **Accelerated & strictly convergent solver** (`src/solver.jl`, `src/phasefield.jl`):
  - Symmetric positive-definite sparse Cholesky (`CHOLMOD`) with symbolic factorization reuse (`cholesky!`), single-threaded BLAS (`BLAS.set_num_threads(1)`), and exact dependency caching for unchanged $d$ and $(H, f)$.
  - Safeguarded Anderson Acceleration (`AA(5)`) with discrete equilibrium residual checks ($\|Au - b\|/\max(\|b\|,\|Au\|) < \mathrm{tol}$) and automatic load-substep bisection on non-convergence.
  - Exact cycle-jump truncation to hit target snapshot cycles without overshoot.
- **Post-processing** (`src/visualization.jl`):
  - 6-field VTK/VTU export (`d`, `u`, `epspeq`, `psip`, `sigmaeq`, `alpha_bar`) for ParaView.
  - Fast color-binned PNG contour export and crack-tip tracking (`data.csv`, `crack_growth.png`).

---

## Repository Structure

```text
.
├── Project.toml                   # Julia environment specification
├── Manifest.toml                  # Locked dependency versions
├── src/
│   ├── ElastoPlasticFatiguePF.jl  # Module entry point & exports
│   ├── materials.jl               # MaterialData, power-law & linear hardening, ψ_p
│   ├── plasticity.jl              # Plane-strain 3D J2 radial return mapping
│   ├── energy.jl                  # Amor strain-energy decomposition
│   ├── phasefield.jl              # AT2 phase-field solver, PhaseFieldCache, f(ᾱ)
│   ├── solver.jl                  # CHOLMOD + AA(5) equilibrium solver, caches & QP helpers
│   └── visualization.jl           # Batched PNG contours, VTK export, crack-tip tracking
├── test/
│   └── runtests.jl                # Unit tests (constitutive, solver, caches) & SENT smoke test
└── examples/
    ├── SENT.jl                    # Single-edge notched tension (Section 4.2)
    ├── compact_tension.jl         # Compact tension specimen (Section 4.3)
    ├── three_point_bending.jl     # Single-edge notched bending / 3PB (Section 4.4)
    └── hole_plate.jl              # Perforated plate, force & disp control (Section 4.1)
```

---

## Installation

Requires **Julia 1.10+** (required by `Gridap 0.20`; tested on Julia 1.12 / 1.13).

```bash
git clone https://github.com/1Morii1/Phase-Field-Fatigue-Elastoplasticity-Julia.git
cd Phase-Field-Fatigue-Elastoplasticity-Julia
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Running Tests

Run the unit test suite (constitutive return mapping, Amor energy split, solver caching/rollback, phase-field irreversibility, and a coarse-mesh SENT smoke test):

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

---

## Running the Benchmarks

All four benchmark scripts use P1 triangular meshes generated automatically via `Gmsh.jl` (with both 1D boundary curves and 0D endpoint vertices tagged for `GridapGmsh`) and support environment variables for quick coarse-mesh checks or custom runs.

### 1. SENT (Single-Edge Notched Tension)

```bash
julia --project=. examples/SENT.jl
```

Optional overrides: `SENT_CYCLES` (default `800`), `SENT_HFINE` (default `0.005`), `SENT_OUT` (default `results_SENT`), `SENT_SNAP` (default `200,450,650`).

### 2. CT (Compact Tension, GH4169 @ 550 °C)

```bash
julia --project=. examples/compact_tension.jl
```

Optional overrides: `CT_CYCLES` (default `20000`), `CT_HFINE` (default `0.1`), `CT_HHOLE` (default `0.4`), `CT_BAND` (default `1.0`), `CT_VTIP` (default `14.0`), `CT_AT` (default `5000.0`), `CT_OUT` (default `results_CT`), `CT_SNAP` (default `4000,8000,12000,16000`).

### 3. SENB (Three-Point Bending)

```bash
julia --project=. examples/three_point_bending.jl
```

Optional overrides: `TPB_CYCLES` (default `350`), `TPB_HFINE` (default `0.08`), `TPB_HSUP` (default `0.25`), `TPB_OUT` (default `results_3PB`), `TPB_SNAP` (default `50,150,250,350`).

### 4. Perforated Plate (Force- and Displacement-Controlled)

```bash
julia --project=. examples/hole_plate.jl
```

Optional overrides: `HP_CASE` (`force`, `disp`, or `both`, default `both`), `HP_TARGET` (default `140` force / `400` disp), `HP_JUMP` (cycle-jump size after ramp cycles, default `1` for cycle-by-cycle), `HP_HFINE` (default `0.08`), `HP_AT` (default `100.0`), `HP_SNAP` (comma-separated snapshot cycles), `HP_MAX_PICARD` (default `60`, iterations before consistent-tangent Newton-Raphson fallback), `HP_MAX_NEWTON` (default `30`), `HP_AA_DEPTH` (default `5`), `HP_OUT` (default `results_hole_plate`).

### Quick Coarse-Mesh Smoke Run Example (PowerShell)

```powershell
$env:SENT_CYCLES="5"; $env:SENT_HFINE="0.03"; $env:SENT_SNAP="5"
julia --project=. examples/SENT.jl
```

---

## Outputs

Each benchmark writes to its `OUTPUT_DIR`:

- `data.csv`: Cycle count `N`, total crack length `a` [mm], and crack extension `Δa` [mm].
- `crack_growth.png`: Crack growth curve.
- `damage_N*.png` (and `drive_N*.png` for `hole_plate.jl`): Phase-field damage and crack-driving energy contours.
- `result_N*.vtu`: ParaView files containing `d`, `u`, `epspeq`, `psip`, `sigmaeq`, and `alpha_bar`.

---

## Implementation Notes

- **Element order & linear solver**: All four examples currently use first-order P1 Lagrangian triangles (`ReferenceFE(..., 1)`) and CHOLMOD sparse Cholesky (`cholesky!`), rather than the paper's Section 3.4 description of P2 triangles with MUMPS. Constant strain per cell is used in `src/solver.jl`, while exact 6-point Gauss quadrature is preserved for fatigue accumulation in `hole_plate.jl`. In `hole_plate.jl`, equilibrium uses cached Picard + safeguarded Anderson acceleration `AA(m)` with an automatic fallback to exact 2D plane-strain $J_2$ consistent-tangent Newton-Raphson (backtracking line search) for low-hardening force-controlled yielding.
- **Plasticity normalization & energy split**: The code implements the physically consistent classical $J_2$ yield criterion ($F = \tilde{\sigma}_{\mathrm{eq}} - \kappa(\alpha_p)$, $\Delta\alpha_p = \Delta\gamma$) and 3D plane-strain Amor split ($K = \lambda + \frac{2}{3}G$ with $\varepsilon^e_{33} = -\varepsilon^p_{33}$), resolving the $\sqrt{2/3}$ / 2D-$K_d$ convention mismatch in the manuscript text.
- **Cycle-jump & validation status**: `compact_tension.jl` (default `CT_CYCLES=20000`; paper Section 4.3 runs up to `60000`, configurable via `CT_CYCLES`) uses fixed cycle-jump after 5 warm-up cycles (Algorithm 1 style, truncated to land on snapshot and target cycles), rather than the paper's adaptive third-order Algorithm 2. `SENT.jl`, `three_point_bending.jl`, and `hole_plate.jl` (default `HP_JUMP=1`, configurable via `HP_JUMP`) resolve every cycle explicitly so low-cycle cyclic plastic energy $\psi^p$ is not skipped. Both equilibrium and staggered non-convergence trigger transactional load-substep bisection. Full-mesh cluster validation matches the paper closely on SENB (`a = 6.881 mm` vs `~6.5 mm` at `N = 350`, Fig. 14) and perforated plate (`disp`: `Δa = 1.40 / 3.11 mm` at `N = 210 / 400`; `force`: `Δa = 0.49 / 1.20 mm` at `N = 80 / 112` before unstable ligament fracture at `N = 113`, Fig. 7).

---

## Citation

If you use this code or the underlying formulation in academic work, please cite the original paper:

```bibtex
@article{zhang2026phasefield,
  title   = {Phase-field modeling of fatigue crack growth coupled with elastoplasticity: An open-source Julia implementation},
  author  = {Zhang, Peng and Tang, Keke and Tu, Shan-Tung},
  journal = {Theoretical and Applied Fracture Mechanics},
  volume  = {145},
  pages   = {105683},
  year    = {2026},
  doi     = {10.1016/j.tafmec.2026.105683}
}
```

---

## Copyright & Open-Source License

- **Upstream Repository**: Adapted and modified from [FCMzp05/Phase-Field-Modeling-of-Fatigue-Crack-Growth-Coupled-with-Elastoplasticity](https://github.com/FCMzp05/Phase-Field-Modeling-of-Fatigue-Crack-Growth-Coupled-with-Elastoplasticity) (originally released under the MIT License).
- **Original Copyright**: Copyright © 2025 Peng Zhang, Keke Tang.
- **Modifications Copyright**: Copyright © 2026 1Morii1 (solver convergence fixes, Gmsh boundary endpoint tagging, staggered rollback, CHOLMOD/Anderson acceleration, and benchmark cleanup).
- **License**: This repository is distributed under the **MIT License**. See [LICENSE](LICENSE) for the full license text.
- **Paper Copyright Notice**: The published journal article PDF is copyrighted by Elsevier Ltd. and is intentionally excluded from this public repository; please access it via the official DOI link above.
- **Third-Party Packages**: Built on open-source Julia packages including [Gridap.jl](https://github.com/gridap/Gridap.jl), [GridapGmsh.jl](https://github.com/gridap/GridapGmsh.jl), [Gmsh.jl](https://github.com/JuliaFEM/Gmsh.jl), [Plots.jl](https://github.com/JuliaPlots/Plots.jl), and [WriteVTK.jl](https://github.com/JuliaIO/WriteVTK.jl), each governed by its respective license.
