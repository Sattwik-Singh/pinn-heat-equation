# PINNs vs. Finite Differences for the 1D Heat Equation

How accurately, and at what cost, can a physics-informed neural network (PINN)
solve the heat equation compared with classical finite-difference schemes? And
how much does the way boundary conditions are enforced change the answer?

The study solves

$$u_t = \alpha\,u_{xx}, \qquad x \in [0, 1],\ t \in [0, 1],\ \alpha = 0.1$$

with Dirichlet, Neumann and mixed boundary conditions. Every test problem has an
exact series solution, so all errors are measured against the true answer.

## Experiments

| Study | Question | Design |
|---|---|---|
| Boundary enforcement | Does soft or hard enforcement give better accuracy? | 3 boundary types, soft weights 1/10/100 and hard, 5 seeds |
| Numerical comparison | How do error and runtime compare with FTCS and Crank-Nicolson? | Grid refinement from 10 to 640 cells |
| Frequency | How does accuracy change for higher modes? | Modes 1, 2, 4, 8 (hard); 4, 8 (soft), 3 seeds |
| Collocation | How many residual points are needed? | 50 to 4000 points, 3 seeds |
| Inverse problem | Can alpha be recovered from noisy sensors? | PINN vs. Crank-Nicolson fit, 0/1/5% noise, 5 seeds |

## Key results

Full details are in the [paper](paper/main.pdf). Errors are relative L2.

- **Hard enforcement wins on smooth problems:** median error was 0.003-0.005%, which is 2.2 to 4.4 times lower than the best soft weight.
- **Heavier penalties hurt:** `w=100` gave the smallest boundary violation of the soft runs but the worst overall error.
- **The advantage is conditional:** on the fast-decaying mode 8, hard enforcement failed (19-1154%) and soft enforcement was unreliable (5.7-60%).
- **Classical solvers win here:** Crank-Nicolson with 160 grid cells reached 0.00185% in about 2 ms on the Dirichlet problem (median of 5 runs, `results/finite_difference.jsonl`), against 0.0046% after about 108 s for the hard PINN.
- **Inverse problem:** with noisy sensors, a Crank-Nicolson fit recovered alpha about twice as accurately as the PINN, in about 23 ms against about 107 s.

![Boundary enforcement results](figures/boundary_enforcement.png)

## Method

- **Network:** tanh MLP with 4 hidden layers of 50 units, in double precision.
- **Training:** 3000 Adam steps with cosine decay, then up to 1000 L-BFGS iterations.
- **Soft enforcement:** minimises `L_pde + w * (L_bc + L_ic)`.
- **Hard enforcement:** builds the conditions into the output, so only `L_pde` is minimised:

$$\hat u(x, t) = u_0(x) + \frac{t}{T}\, g(x)\, N_\theta(\phi(x), t)$$

| Boundary | `g(x)` | Input feature `phi(x)` |
|---|---|---|
| Dirichlet | `4x(1 - x)` | `2x - 1` |
| Neumann | `1` | `cos(pi x)` |
| Mixed | `sin(pi x / 2)` | `2 sin(pi x / 2) - 1` |

The hard form only handles the homogeneous conditions defined in `src/heatpinn/problems.py`: zero value where a Dirichlet condition applies and zero slope where a Neumann condition applies (the mixed case has one of each). `_boundary_transform` in `src/heatpinn/pinn.py` uses factors that vanish at the ends or have zero slope there, so it cannot impose a non-zero boundary value. The initial profile must also already fit these conditions.

Both forms take the initial profile from the exact series solution, through `exact_torch` in `src/heatpinn/pinn.py`. The hard form adds it in `HeatPINN.forward`; the soft form fits it through the penalty in `train()`. The initial profile is therefore not a separate input.

## Reproduce

```bash
pip install -e ".[dev]"
pytest
PYTHONPATH=src python experiments/run_all.py --workers 2
python experiments/make_figures.py
```

The full study runs 105 training jobs and takes about 1.5 to 2 hours on 2 CPU
cores. Runs are seeded, and finished jobs are skipped if a run is restarted.

## Layout

```text
src/heatpinn/problems.py   Test problems and exact solutions
src/heatpinn/numerics.py   FTCS and Crank-Nicolson solvers
src/heatpinn/pinn.py       PINN models, training and evaluation
experiments/run_all.py     Full experiment runner
experiments/make_figures.py  Figures and results/summary.json
paper/                     LaTeX source and PDF
figures/                   Generated figures
results/                   Raw results as JSON lines
tests/                     Unit tests
```
