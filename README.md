# Nature-Inspired Computing Optimization Simulator

A local Streamlit lab for exploring two minimizers on the same two-dimensional objective. Use a short run to explain an individual movement, then use paired trials to investigate how the results vary with initialization and stochastic decisions.

## Launch locally on macOS

Open this project folder in VS Code. In its terminal, use Python 3.11 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit, normally http://localhost:8501. Stop the server with Control-C. After installation the application runs locally. Session data stays in memory. Save CSVs before closing or refreshing the browser session.

Run the tests from the same terminal with `python -m pytest -q`. The suite exercises benchmark functions, parser restrictions, bounds, reproducibility, movement reconstruction, personal/global records, visualization coordinates, paired trial statistics and evaluation counts.

## Classroom walkthrough

1. The app opens with a computed comparison on Sphere. Select **Both**, choose 5 agents and 3 iterations, and select **Run Simulation**.
2. At iteration 0, compare the two population tables. Coordinates and fitness match. PSO also has initial velocities and personal records.
3. Select **Next**. In **Iteration Details**, inspect one PSO particle's velocity and displacement. Expand **Pairwise movement events** and follow the before/after coordinates of one firefly across its attractions.
4. Switch between the contour and surface projections. The diamond marks the best recorded location. Use the iteration slider to inspect an earlier step, or play at half, normal or double speed. Rewind returns to initialization. Reset Simulation clears session results.
5. Open **Results & exports** for the convergence curves, final statistics and downloadable tables. In **Repeated trials**, run multiple paired seeds and compare the spread of final fitness and the number of evaluations.

## Objectives and controls

| Objective | Formula | Default x and y ranges |
| --- | --- | --- |
| Sphere | x² + y² | [−5, 5] |
| Rastrigin | 20 + x² + y² − 10 cos(2πx) − 10 cos(2πy) | [−5.12, 5.12] |
| Custom | For example, `(x-2)**2 + (y+1)**2` | [−5, 5] |

Sphere has one minimum at the origin. Rastrigin has numerous local minima and a global minimum at the origin. The parser accepts finite numeric literals, x, y, pi, parentheses, unary signs, +, -, *, /, **, and one-argument sin, cos, exp, log, sqrt and abs. It interprets an allowlisted Python syntax tree with NumPy operations. Calls to arbitrary Python objects, attributes and indexing are rejected.

Change either axis independently. Choose 2–40 agents, 1–100 completed iterations, and a non-negative seed. Defaults are 20, 30 and 42. Parameter panels expose all six algorithm coefficients. Sidebar edits take effect when you select Run Simulation. Playback uses the saved histories for the active configuration.

## Particle swarm optimization

Each particle keeps its position **x**, velocity **v**, and best previously visited position **p**. The swarm shares the best position **g**. At each iteration, all particles use the preceding swarm record:

```text
v_new = w*v + c1*r1*(p-x) + c2*r2*(g-x)
x_new = x + v_new
```

The random vectors r1 and r2 have independent uniform [0,1) components for each agent and dimension. Inertia w defaults to 0.72. The cognitive and social coefficients c1 and c2 both default to 1.49. Initial velocity components are uniform within ±10% of the corresponding domain width. Positions that cross a boundary are clipped and their outward velocity components are zeroed. Each updated position is scored once. Strict improvements update personal and swarm records. Ties preserve the earliest record.

## Firefly algorithm

Lower fitness means a brighter firefly. Visit agents i in ascending ID order and scan targets j in ascending ID order. Compare their **current** fitness. For each strictly brighter target:

```text
r² = sum((x_j - x_i)²)
beta = beta0 * exp(-gamma*r²)
noise = alpha * (upper-lower) * epsilon
x_i = clip(x_i + beta*(x_j-x_i) + noise, lower, upper)
```

Distances use decision-variable units. Each component of epsilon is independent uniform [−0.5, 0.5). Default beta0 is 1, gamma is 0.15 and alpha is 0.12. The new position is scored immediately, and later comparisons see the update. A firefly without a brighter target stays in place. Historical best tracks every evaluated movement, including intermediate positions.

## Reading the results

- NumPy SeedSequence creates separate streams for initialization, PSO and Firefly. Both algorithms receive copies of the same initial population. Running one alone reproduces its comparison trajectory with the same settings.
- Iteration 0 contains the initialized population. Snapshot k contains every agent after k complete updates. PSO's best_x, best_y and best_fitness columns are the historical global record shared by the swarm. The personal columns are agent-specific. dx/dy and dvx/dvy are changes since the preceding snapshot, zero at initialization.
- Firefly's moves column counts individual attractions. The separate events table records their execution order, IDs, current target, distance, beta, noise, before/after position and scores. Agent and target IDs start at 1.
- The contour lines connect equal fitness values. The surface height is the objective value. The same 101 × 101 grid, bounds and camera scale are used across paired plots. Hover over agents for exact coordinates and fitness. Rotate a surface by dragging. Grid interpolation can make a point appear slightly off the displayed surface.
- Convergence tracks the best-so-far fitness from initialization. Improvement is initial best minus final best. Final mean is the mean **current** population fitness. First-best iteration records the earliest discovery of the final record.
- PSO uses population × (iterations + 1) objective evaluations. Firefly uses population + number of attractions. These totals exclude landscape generation and validation. Single-run timings include updates and snapshot construction, excluding final DataFrame assembly, plotting and CSV creation.
- Repeated trials derive a new seed per pair from the active seed. The per-trial CSV includes each seed, allowing a pair to be reproduced in the sidebar. Both algorithms run even when the active animation shows only one. Box plots include every observation. The table reports mean, sample standard deviation, median, minimum, maximum, mean seconds and mean evaluation count. Trial timings omit history collection. Interpret timing in the context of local hardware and workload.

## Project structure

```text
app.py                     Streamlit configuration, playback, inspection and exports
.streamlit/config.toml     Light theme
requirements.txt           Runtime and test dependencies
src/
  __init__.py
  algorithms.py            NumPy PSO and sequential Firefly, snapshots and events
  fitness.py               Restricted expression interpreter and landscape generation
  domain.py                Interval-based custom-domain checks
  simulation.py            Configuration, seed streams, comparisons and paired trials
  visualization.py         Plotly contour, surface and convergence figures
tests/
  test_fitness.py
  test_simulation.py
README.md
```

## Limitations

- Optimization is stochastic. A single outcome or small batch of seeds cannot establish universal superiority or certify a global minimum. Equal iteration budgets can involve very different amounts of work.
- The simulator is restricted to two variables. The custom-domain validator combines grid checks with conservative interval estimates and subdivision. It may reject a valid expression when it cannot establish a bounded, real range. Every actual fitness evaluation also checks for numerical errors. Domain endpoints are limited to ±1,000,000 and fitness magnitudes to 1e140.
- Firefly scans the population pairwise and can generate many movement records. Batch runs are limited to 2–20 trials and 800,000 potential pair checks. Plot resolution and playback rate favor local interactivity. 3D rendering requires a WebGL-capable browser and may play more slowly on older graphics hardware.

