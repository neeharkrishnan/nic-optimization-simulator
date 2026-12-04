from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .algorithms import Result, firefly, pso
from .domain import validate_domain
from .fitness import FORMULAS, compile_expression, landscape


@dataclass(frozen=True)
class Config:
    mode: str = "Both"
    function: str = "Sphere"
    expression: str = "x**2 + y**2"
    bounds: tuple = ((-5., 5.), (-5., 5.))
    population: int = 20
    iterations: int = 30
    seed: int = 42
    pso_params: tuple = (0.72, 1.49, 1.49)
    fa_params: tuple = (1., 0.15, 0.12)


@dataclass
class Run:
    config: Config
    grid: tuple
    results: dict[str, Result]

    def comparison(self) -> pd.DataFrame:
        return pd.DataFrame([r.summary for r in self.results.values()])


def prepare(config: Config):
    if config.mode not in ("Both", "PSO", "Firefly") or config.function not in (*FORMULAS, "Custom"):
        raise ValueError("Unknown algorithm or function.")
    for value, lo, hi, label in [(config.population, 2, 40, "Population"),
                                 (config.iterations, 1, 100, "Iterations"),
                                 (config.seed, 0, 2**63-1, "Seed")]:
        if not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
            raise ValueError(f"{label} must be an integer in [{lo}, {hi}].")
    for params, limits in [(config.pso_params, (1.5, 4, 4)), (config.fa_params, (2, 5, 1))]:
        if len(params) != 3 or not all(0 <= v <= limit for v, limit in zip(params, limits)):
            raise ValueError("Hyperparameters exceed the supported range.")
    objective = compile_expression(FORMULAS.get(config.function, config.expression))
    grid = landscape(objective, config.bounds)
    if config.function == "Custom":
        validate_domain(config.expression, config.bounds)
    return objective, grid


def execute(config, objective, record):
    init_rng, pso_rng, fa_rng = map(np.random.default_rng,
                                   np.random.SeedSequence(config.seed).spawn(3))
    bounds = np.asarray(config.bounds)
    initial = init_rng.uniform(*bounds.T, size=(config.population, 2))
    results = {}
    for name, solver, rng, params in [("PSO", pso, pso_rng, config.pso_params),
                                      ("Firefly", firefly, fa_rng, config.fa_params)]:
        if config.mode in ("Both", name):
            results[name] = solver(initial, bounds, objective, config.iterations, rng, params, record)
    return results


def simulate(config: Config) -> Run:
    objective, grid = prepare(config)
    return Run(config, grid, execute(config, objective, True))


def repeated_trials(config: Config, count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 2 <= count <= 20:
        raise ValueError("Choose 2–20 paired trials.")
    if count*config.population**2*config.iterations > 800_000:
        raise ValueError("Reduce trials, population or iterations to stay under 800,000 pair checks.")
    objective, _ = prepare(config)
    rows = []
    for trial, child in enumerate(np.random.SeedSequence(config.seed).spawn(count), 1):
        seed = int(child.generate_state(1)[0])
        for result in execute(replace(config, mode="Both", seed=seed), objective, False).values():
            rows.append(dict(trial=trial, seed=seed, **result.summary))
    data = pd.DataFrame(rows)
    stats = data.groupby("algorithm", sort=False).agg(
        mean=("final_best", "mean"), sample_sd=("final_best", "std"),
        median=("final_best", "median"), best=("final_best", "min"), worst=("final_best", "max"),
        mean_seconds=("seconds", "mean"), mean_evaluations=("evaluations", "mean")).reset_index()
    return data, stats

