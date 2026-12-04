"""Streamlit entry point. Launch with streamlit run app.py."""
from time import monotonic

import pandas as pd
import plotly.express as px
import streamlit as st

from src.fitness import FORMULAS
from src.simulation import Config, Run, repeated_trials, simulate
from src.visualization import COLORS, convergence, population_plot

st.set_page_config(page_title="NIC · Optimization Studio", layout="wide")
state = st.session_state
st.markdown("""<style>
.block-container{padding-top:3.5rem;max-width:1500px}
[data-testid="stSidebar"] h2{letter-spacing:-.04em}
h1,h2,h3{letter-spacing:-.035em}
.st-key-brand{border-bottom:1px solid #d6e1dc;padding-bottom:.5rem}
</style>""", unsafe_allow_html=True)


def install(run):
    state.update(run=run, step=0, playing=False, trials=None, last_tick=monotonic(),
                 cursor=0, page="Landscape")


if "run" not in state:
    install(simulate(Config()))

with st.sidebar:
    with st.container(key="brand"):
        st.markdown("### Optimization Studio")
        st.caption("Nature-inspired computing lab")
    st.header("Configuration")
    mode = st.selectbox("Algorithms", ["Both", "PSO", "Firefly"])
    function = st.selectbox("Fitness function", [*FORMULAS, "Custom"])
    expression = st.text_input("Expression in x and y", value=FORMULAS["Sphere"]) if function == "Custom" else FORMULAS[function]
    if function == "Custom":
        st.caption("Use +, −, *, /, ** and sin, cos, exp, log, sqrt, abs or pi.")
    left, right = st.columns(2)
    population = left.number_input("Population", 2, 40, 20)
    iterations = right.number_input("Iterations", 1, 100, 30)
    with st.expander("Search bounds", expanded=function == "Custom"):
        span = 5.12 if function == "Rastrigin" else 5.
        bounds = []
        for axis in ("X", "Y"):
            left, right = st.columns(2)
            bounds.append(tuple(col.number_input(f"{axis} {label}", -1e6, 1e6, val,
                                                 key=f"{function}{axis}{label}", format="%.6f")
                                for col, label, val in [(left, "min", -span), (right, "max", span)]))
    seed = st.number_input("Random seed", 0, 2**32-1, 42)
    with st.expander("PSO parameters"):
        pso_params = (st.slider("Inertia w", 0., 1.5, 0.72, 0.01),
                      st.slider("Cognitive c₁", 0., 4., 1.49, 0.01),
                      st.slider("Social c₂", 0., 4., 1.49, 0.01))
    with st.expander("Firefly parameters"):
        fa_params = (st.slider("Attractiveness β₀", 0., 2., 1., 0.01),
                     st.slider("Absorption γ", 0., 5., 0.15, 0.01),
                     st.slider("Randomization α", 0., 1., 0.12, 0.01))
    draft = Config(mode, function, expression, tuple(bounds), population, iterations, seed,
                   pso_params, fa_params)
    if st.button("Run Simulation", type="primary", width="stretch"):
        try:
            with st.spinner("Computing iteration histories…"):
                fresh = simulate(draft)
            install(fresh)
        except ValueError as error:
            state.playing = False
            st.error(str(error))
    if st.button("Reset Simulation", width="stretch"):
        install(None)

st.title("Optimization simulator")
st.write("Explore how particle swarms and fireflies search a two-dimensional fitness landscape.")
run: Run = state.run
if run is None:
    st.info("Choose a configuration and select Run Simulation to initialize the population.")
    st.stop()
cfg = run.config
st.caption(f"{cfg.function}  ·  {cfg.expression if cfg.function == 'Custom' else FORMULAS[cfg.function]}  |  "
           f"{cfg.population} agents per algorithm  ·  {cfg.iterations} iterations  ·  Seed {cfg.seed}")
if draft != cfg:
    st.info("The sidebar contains changes. Select Run Simulation to apply them.")
page = st.segmented_control("Workspace", ["Landscape", "Results & exports", "Repeated trials"],
                            key="page", selection_mode="single", label_visibility="collapsed")
st.divider()


def csv_button(label: str, data: pd.DataFrame, filename: str):
    st.download_button(label, data.to_csv(index=False).encode(), filename, "text/csv",
                       on_click="ignore")


def show_results():
    st.subheader("Convergence")
    st.plotly_chart(convergence(run), width="stretch", theme=None)
    st.subheader("Final results")
    summary = run.comparison()
    st.dataframe(summary, hide_index=True, width="stretch")
    if len(summary) == 2:
        a, b = summary.itertuples(index=False)
        if a.final_best == b.final_best:
            st.write("Both algorithms reached the same best fitness in this run.")
        else:
            winner = min((a, b), key=lambda row: row.final_best)
            st.write(f"{winner.algorithm} reached the lower fitness in this run "
                     f"({winner.final_best:.6g}), first recorded at iteration {winner.first_best_iteration}.")
    st.caption("Timing covers optimization and history collection. Each agent scored counts as one objective evaluation.")
    st.subheader("Download CSV")
    csv_button("Final comparison", summary, "comparison.csv")
    for name, result in run.results.items():
        csv_button(f"{name} iteration history", result.history, f"{name.lower()}_history.csv")
        if name == "Firefly":
            csv_button("Firefly movement events", result.events, "firefly_events.csv")


def show_trials():
    st.subheader("Repeated-run comparison")
    st.write("Each trial starts both algorithms at the same coordinates using a new seed. "
             "Firefly can evaluate several moves per agent in one iteration, so equal iteration "
             "budgets can require different numbers of fitness evaluations.")
    count = st.number_input("Paired trials", 2, 20, 5)
    if st.button("Run paired trials", type="primary"):
        try:
            with st.spinner("Evaluating paired trials…"):
                state.trials = repeated_trials(cfg, count)
        except ValueError as error:
            st.error(str(error))
    if state.trials is not None:
        data, stats = state.trials
        st.markdown(f"#### Results from {data.trial.nunique()} paired trials")
        st.dataframe(stats, hide_index=True, width="stretch")
        chart = px.box(data, x="algorithm", y="final_best", color="algorithm", points="all",
                       hover_data=["trial", "seed", "evaluations"], color_discrete_map=COLORS,
                       labels={"algorithm": "Algorithm", "final_best": "Final best fitness"})
        chart.update_layout(showlegend=False, height=350)
        st.plotly_chart(chart, width="stretch")
        st.caption("Sample standard deviation uses n − 1. Timings exclude history collection during trials.")
        st.dataframe(data, hide_index=True, width="stretch")
        csv_button("Download paired trials", data, "paired_trials.csv")


def seek(step):
    state.step = state.cursor = max(0, min(cfg.iterations, step))
    state.playing = False


def start_playback():
    if state.step == cfg.iterations:
        seek(0)
    state.playing = True
    state.last_tick = monotonic()


def inspect(step):
    st.subheader("Iteration Details")
    for name, result in run.results.items():
        rows = result.history[result.history.iteration == step]
        st.markdown(f"#### {name}")
        if step == 0:
            st.caption("Initialized coordinates and fitness, before any movement.")
        elif name == "PSO":
            previous = result.history[result.history.iteration == step-1]
            improved = (rows.personal_fitness.to_numpy() < previous.personal_fitness.to_numpy()).sum()
            st.caption(f"{improved} of {len(rows)} particles improved their personal best this step. "
                       "dx, dy and dvx, dvy measure changes since the previous snapshot.")
        else:
            st.caption(f"{int(rows.moves.sum())} attractions across {int((rows.moves > 0).sum())} moving fireflies. "
                       "The table shows the population after all pair comparisons.")
        st.dataframe(rows, hide_index=True, width="stretch")
        if name == "Firefly":
            with st.expander("Pairwise movement events"):
                st.caption("Rows follow execution order. Noise is the random displacement before clipping.")
                st.dataframe(result.events[result.events.iteration == step], hide_index=True, width="stretch")


if page in ("Results & exports", "Repeated trials"):
    state.playing = False
    (show_results if page == "Results & exports" else show_trials)()
else:
    heading, choose = st.columns([2, 1])
    heading.subheader("Fitness landscape")
    view = choose.radio("Projection", ["2D contour", "3D surface"], horizontal=True,
                        label_visibility="collapsed")
    controls = st.columns([1, 1, 1, 1, 1, 1.3])
    controls[0].button("Play", on_click=start_playback, disabled=state.playing, width="stretch")
    controls[1].button("Pause", on_click=lambda: state.update(playing=False),
                       disabled=not state.playing, width="stretch")
    controls[2].button("Previous", on_click=lambda: seek(state.step-1), width="stretch")
    controls[3].button("Next", on_click=lambda: seek(state.step+1), width="stretch")
    controls[4].button("Rewind", on_click=seek, args=(0,), width="stretch")
    speed = controls[5].selectbox("Playback speed", ["1×", "2×", "½×"], label_visibility="collapsed")
    interval = {"1×": 1., "2×": 0.5, "½×": 2.}[speed]

    @st.fragment(run_every=interval if state.playing else None)
    def playback():
        if state.playing and monotonic()-state.last_tick >= interval*0.9:
            state.step = min(state.step+1, cfg.iterations)
            state.last_tick = monotonic()
            if state.step == cfg.iterations:
                state.playing = False
                st.rerun()
        state.cursor = state.step
        def scrub():
            state.step = state.cursor
            state.playing = False

        st.slider("Completed iteration", 0, cfg.iterations, key="cursor", on_change=scrub)
        # A slider callback in a fragment needs a full rerun to refresh transport buttons.
        if not state.playing and timer_active:
            st.rerun()
        step = state.step
        for col, (name, result) in zip(st.columns(len(run.results)), run.results.items()):
            with col.container(border=True):
                st.markdown(f"#### {name} · iteration {step}")
                frame = result.history[result.history.iteration == step].iloc[0]
                left, right = st.columns(2)
                left.metric("Best so far", f"{frame.best_fitness:.5g}")
                right.metric("Population mean", f"{frame.mean_fitness:.5g}")
                st.plotly_chart(population_plot(run, name, step, view == "3D surface"),
                                theme=None, width="stretch", key=f"plot_{name}_{view}")
        st.caption("Contour lines connect positions with equal fitness. Diamonds mark the best solution found through the selected iteration.")
        inspect(step)
    timer_active = state.playing
    playback()

