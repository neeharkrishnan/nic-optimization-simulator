import numpy as np
import plotly.graph_objects as go

from .simulation import Run

COLORS = {"PSO": "#007d78", "Firefly": "#bd5927"}
TINTS = [[0, "#fcfcf6"], [0.25, "#e9efe1"], [0.55, "#c4d9cc"],
         [0.8, "#94b8ab"], [1, "#628f86"]]


def population_plot(run: Run, name: str, step: int, surface: bool) -> go.Figure:
    grid_x, grid_y, z = run.grid
    data = run.results[name].history
    frame = data[data.iteration == step]
    first = frame.iloc[0]
    figure = go.Figure()
    if surface:
        zmin = min(z.min(), *(r.summary["final_best"] for r in run.results.values()))
        zmax = max(z.max(), *(r.history.fitness.max() for r in run.results.values()))
        pad = max((zmax-zmin)*0.025, np.spacing(max(abs(zmin), abs(zmax)))*10, 1e-12)
        figure.add_surface(x=grid_x, y=grid_y, z=z, colorscale=TINTS, opacity=0.78,
                           showscale=False, hoverinfo="skip")
        figure.update_layout(scene=dict(xaxis=dict(title="x", range=run.config.bounds[0]),
                                        yaxis=dict(title="y", range=run.config.bounds[1]),
                                        zaxis=dict(title="Fitness", range=[zmin-pad, zmax+pad]),
                                        aspectmode="cube"))
    else:
        figure.add_contour(x=grid_x, y=grid_y, z=z, colorscale=TINTS, showscale=False,
                           ncontours=15, line=dict(color="#98afa4", width=0.7), hoverinfo="skip")
        figure.update_xaxes(title="x", range=run.config.bounds[0], constrain="domain")
        figure.update_yaxes(title="y", range=run.config.bounds[1], scaleanchor="x",
                            scaleratio=1, constrain="domain")
    add = figure.add_scatter3d if surface else figure.add_scatter
    add(x=frame.x, y=frame.y, **({"z": frame.fitness} if surface else {}), mode="markers",
        name="Population", customdata=frame[["agent", "fitness"]],
        marker=dict(size=5 if surface else 9, color=COLORS[name], line=dict(color="white", width=1)),
        hovertemplate="Agent %{customdata[0]}<br>x %{x:.5g} · y %{y:.5g}<br>Fitness %{customdata[1]:.6g}<extra></extra>")
    add(x=[first.best_x], y=[first.best_y], **({"z": [first.best_fitness]} if surface else {}),
        name="Best so far", mode="markers", customdata=[first.best_fitness],
        marker=dict(symbol="diamond", size=7 if surface else 14, color="#233835",
                    line=dict(color="white", width=2)),
        hovertemplate="Best so far<br>x %{x:.5g} · y %{y:.5g}<br>Fitness %{customdata:.6g}<extra></extra>")
    figure.update_layout(template="plotly_white", height=375, margin=dict(l=8, r=8, t=8, b=8),
                         legend=dict(orientation="h", x=0, y=-0.17), uirevision=name)
    return figure


def convergence(run: Run) -> go.Figure:
    figure = go.Figure()
    for name, result in run.results.items():
        rows = result.history.drop_duplicates("iteration")
        figure.add_scatter(x=rows.iteration, y=rows.best_fitness, name=name,
                           line=dict(color=COLORS[name]), mode="lines+markers", marker_size=5)
    figure.update_layout(template="plotly_white", height=350, margin=dict(l=8,r=8,t=12,b=12),
                         xaxis_title="Completed iteration", yaxis_title="Best-so-far fitness",
                         hovermode="x unified", legend_orientation="h")
    return figure

