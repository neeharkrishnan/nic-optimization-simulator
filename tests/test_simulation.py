from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.simulation import Config, repeated_trials, simulate
from src.visualization import population_plot, convergence


@pytest.mark.parametrize("steps,size", [(1, 2), (2, 5), (3, 7)])
def test_histories(steps, size):
    cfg = Config(iterations=steps, population=size, bounds=((-2., 3.), (1., 4.)))
    run = simulate(cfg)
    p, f = run.results.values()
    pd.testing.assert_frame_equal(p.history.iloc[:size][["x","y","fitness"]],
                                  f.history.iloc[:size][["x","y","fitness"]])
    for name, result in run.results.items():
        df = result.history
        assert df.groupby("iteration").agent.nunique().tolist() == [size]*(steps+1)
        assert df.x.between(-2, 3).all() and df.y.between(1, 4).all()
        np.testing.assert_allclose(df.x**2+df.y**2, df.fitness)
        np.testing.assert_allclose(df.best_x**2+df.best_y**2, df.best_fitness)
        np.testing.assert_allclose(df.groupby("iteration").fitness.transform("mean"), df.mean_fitness)
        assert (np.diff(df.best_fitness) <= 0).all()
        assert (df.best_fitness <= df.fitness+1e-14).all()
        np.testing.assert_allclose(df.dx, df.groupby("agent").x.diff().fillna(0))
        assert result.summary["first_best_iteration"] == df.loc[df.best_fitness == df.best_fitness.min(), "iteration"].min()
        solo = simulate(replace(cfg, mode=name)).results[name]
        pd.testing.assert_frame_equal(df, solo.history)
        pd.testing.assert_frame_equal(result.events, solo.events)
    np.testing.assert_allclose(p.history.groupby("agent").fitness.cummin(), p.history.personal_fitness)
    np.testing.assert_allclose(p.history.personal_x**2+p.history.personal_y**2, p.history.personal_fitness)
    np.testing.assert_allclose(p.history.fitness.cummin().groupby(p.history.iteration).transform("min"),
                               p.history.best_fitness)
    assert p.summary["evaluations"] == size*(steps+1)
    assert f.summary["evaluations"] == size+len(f.events)
    assert len(f.events) == f.history.moves.sum()


def test_firefly_event_replay():
    cfg = Config(population=8, iterations=3, fa_params=(0.9, .12, .4))
    result = simulate(cfg).results["Firefly"]
    pos = result.history.query("iteration == 0")[["x","y"]].to_numpy().copy()
    best = np.sum(pos*pos, axis=1).min()
    for step in range(1, 4):
        for e in result.events.query("iteration == @step").itertuples():
            i, j = e.agent-1, e.target-1
            before, target = pos[i].copy(), pos[j].copy()
            np.testing.assert_allclose([e.before_x, e.before_y], before)
            np.testing.assert_allclose([e.target_x, e.target_y], target)
            assert e.target_fitness == pytest.approx(target @ target)
            assert e.target_fitness < e.before_fitness
            assert e.distance == pytest.approx(np.linalg.norm(target-before))
            assert e.beta == pytest.approx(.9*np.exp(-.12*e.distance**2))
            pos[i] = np.clip(before+e.beta*(target-before)+[e.noise_x, e.noise_y], -5, 5)
            np.testing.assert_allclose(pos[i], [e.after_x, e.after_y])
            assert e.after_fitness == pytest.approx(pos[i] @ pos[i])
            best = min(best, e.after_fitness)
        frame = result.history.query("iteration == @step")
        np.testing.assert_allclose(frame[["x","y"]], pos)
        np.testing.assert_allclose(frame.best_fitness, best)


def test_trial_statistics_and_counts():
    cfg = Config(population=6, iterations=2)
    data, stats = repeated_trials(cfg, 4)
    assert len(data) == 8 and data.seed.nunique() == 4
    for trial in data.itertuples():
        run = simulate(replace(cfg, seed=trial.seed)).results[trial.algorithm]
        assert trial.final_best == run.summary["final_best"]
        assert trial.evaluations == run.summary["evaluations"]
    for row in stats.itertuples():
        values = data[data.algorithm == row.algorithm].final_best
        np.testing.assert_allclose([row.mean, row.sample_sd, row.median, row.best, row.worst],
                                   [values.mean(), values.std(), values.median(), values.min(), values.max()])


def test_plot_coordinates_come_from_history():
    run = simulate(Config(population=3, iterations=2, function="Custom", expression="-2"))
    for name, result in run.results.items():
        frame = result.history.query("iteration == 2")
        for surface in (False, True):
            population = population_plot(run, name, 2, surface).data[1]
            np.testing.assert_allclose(population.x, frame.x)
            np.testing.assert_allclose(population.y, frame.y)
            if surface:
                np.testing.assert_allclose(population.z, frame.fitness)
    assert list(convergence(run).data[0].x) == [0, 1, 2]




def test_pso_equation_and_boundary_response():
    from src.algorithms import pso
    from src.fitness import compile_expression

    initial = np.array([[.99, .01], [.1, .15], [.75, .88]])
    bounds = np.array([[0., 1.], [0., 1.]])
    seed = 17
    rng = np.random.default_rng(seed)
    old_v = rng.uniform(-.1, .1, initial.shape)
    rng.random(initial.shape)  # First cognitive draw multiplies zero at initialization.
    expected_v = .8*old_v + 3.5*rng.random(initial.shape)*(initial[1]-initial)
    proposed = initial + expected_v
    clipped = np.clip(proposed, 0, 1)
    assert np.any(clipped != proposed)
    expected_v[clipped != proposed] = 0
    result = pso(initial, bounds, compile_expression("x**2+y**2"), 1,
                 np.random.default_rng(seed), (.8, 1.3, 3.5))
    frame = result.history.query("iteration == 1")
    np.testing.assert_allclose(frame[["x", "y"]], clipped)
    np.testing.assert_allclose(frame[["vx", "vy"]], expected_v)
    np.testing.assert_allclose(frame[["dvx", "dvy"]], expected_v-old_v)

