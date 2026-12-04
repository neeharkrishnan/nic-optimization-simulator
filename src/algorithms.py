"""Two-dimensional minimizers. Every stored snapshot describes a completed step."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from .fitness import Objective


@dataclass
class Result:
    history: pd.DataFrame
    events: pd.DataFrame
    summary: dict


EVENT_COLUMNS = ["iteration", "agent", "target", "distance", "beta", "noise_x", "noise_y",
                 "before_x", "before_y", "target_x", "target_y", "target_fitness",
                 "after_x", "after_y", "before_fitness", "after_fitness"]


def snapshot(step, pos, previous, fitness, best, score, **extra):
    return pd.DataFrame(dict(iteration=step, agent=np.arange(1, len(pos) + 1),
                             x=pos[:, 0], y=pos[:, 1], fitness=fitness,
                             dx=pos[:, 0]-previous[:, 0], dy=pos[:, 1]-previous[:, 1],
                             best_x=best[0], best_y=best[1], best_fitness=score,
                             mean_fitness=float(np.mean(fitness)), **extra))


def finish(name, frames, events, initial, f, best, score, discovery, evaluations, elapsed):
    return Result(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
                  pd.DataFrame(events, columns=EVENT_COLUMNS),
                  dict(algorithm=name, initial_best=initial, final_best=score,
                       best_x=best[0], best_y=best[1], final_mean=np.mean(f),
                       improvement=initial-score, first_best_iteration=discovery,
                       evaluations=evaluations, seconds=elapsed))


def pso(initial: np.ndarray, bounds: np.ndarray, objective: Objective, iterations: int,
        rng: np.random.Generator, params: tuple, record: bool = True) -> Result:
    w, c1, c2 = params
    start = perf_counter()
    x = initial.copy()
    low, high = bounds.T
    v = rng.uniform(-0.1, 0.1, x.shape) * (high-low)
    f = objective(*x.T)
    personal, scores = x.copy(), f.copy()
    index = scores.argmin()
    best, score = personal[index].copy(), scores[index]
    initial_best, discovery = score, 0
    frames = []
    for step in range(iterations+1):
        old_x, old_v = x, v
        if step:
            v = (w*v + c1*rng.random(x.shape)*(personal-x)
                 + c2*rng.random(x.shape)*(best-x))
            proposed = x + v
            x = np.clip(proposed, low, high)
            v[proposed != x] = 0
            f = objective(*x.T)
            improved = f < scores
            personal[improved], scores[improved] = x[improved], f[improved]
            index = scores.argmin()
            if scores[index] < score:
                best, score, discovery = personal[index].copy(), scores[index], step
        if record:
            frames.append(snapshot(step, x, old_x, f, best, score, vx=v[:, 0], vy=v[:, 1],
                                   dvx=v[:, 0]-old_v[:, 0], dvy=v[:, 1]-old_v[:, 1],
                                   personal_x=personal[:, 0], personal_y=personal[:, 1],
                                   personal_fitness=scores))
    return finish("PSO", frames, [], initial_best, f, best, score, discovery,
                  len(x)*(iterations+1), perf_counter()-start)


def firefly(initial: np.ndarray, bounds: np.ndarray, objective: Objective, iterations: int,
            rng: np.random.Generator, params: tuple, record: bool = True) -> Result:
    beta0, gamma, alpha = params
    start = perf_counter()
    x = initial.copy()
    low, high = bounds.T
    width = high-low
    f = objective(*x.T).copy()
    best, score = x[f.argmin()].copy(), f.min()
    initial_best, discovery, evaluations = score, 0, len(x)
    frames, events = [], []
    for step in range(iterations+1):
        previous = x.copy()
        moves = np.zeros(len(x), dtype=int)
        if step:
            for i in range(len(x)):
                for j in range(len(x)):
                    if f[j] >= f[i]:
                        continue
                    before, old_score = x[i].copy(), f[i]
                    delta = x[j]-before
                    distance_sq = float(delta @ delta)
                    beta = beta0*np.exp(-gamma*distance_sq)
                    noise = alpha*width*rng.uniform(-0.5, 0.5, 2)
                    x[i] = np.clip(before + beta*delta + noise, low, high)
                    f[i] = objective(*x[i]).item()
                    moves[i] += 1
                    evaluations += 1
                    if record:
                        events.append((step, i+1, j+1, np.sqrt(distance_sq), beta, *noise,
                                       *before, *x[j], f[j], *x[i], old_score, f[i]))
                    if f[i] < score:
                        best, score, discovery = x[i].copy(), f[i], step
        if record:
            frames.append(snapshot(step, x, previous, f, best, score, moves=moves))
    return finish("Firefly", frames, events, initial_best, f, best, score, discovery,
                  evaluations, perf_counter()-start)

