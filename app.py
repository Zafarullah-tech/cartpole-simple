"""
app.py - the Streamlit app. Run it with:   streamlit run app.py

Three tabs, one idea each:
    1. Cut the 4 CartPole numbers into boxes (discretise)
    2. Train Monte Carlo and TD on the same grid and compare
    3. See the cost of a grid that is too coarse or too fine
"""

import inspect
from pathlib import Path

import pandas as pd
import streamlit as st

import plots
from rl import Discretiser, evaluate, rollout, simple_controller_episode, train
from run_experiments import run_all

HERE = Path(__file__).parent

st.set_page_config(page_title="CartPole: coarse vs fine grids", page_icon="🎯", layout="wide")


# ---------------------------------------------------------------- helpers ---
# newer Streamlit versions use width="stretch", older ones use_container_width=True
_NEW_API = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig):
    """Draw a Plotly figure at full width."""
    if _NEW_API:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def size_text(n_bytes):
    """Human-readable size."""
    if n_bytes < 1024:
        return f"{n_bytes:.0f} bytes"
    if n_bytes < 1024 ** 2:
        return f"{n_bytes / 1024:.1f} KB"
    return f"{n_bytes / 1024 ** 2:.1f} MB"


def memory_text(states):
    """Q-table size: states x 2 actions x 8 bytes per number."""
    return size_text(states * 2 * 8)


@st.cache_data
def load_saved_results():
    return pd.read_csv(HERE / "results.csv")


@st.cache_data
def example_path():
    return simple_controller_episode()


# ----------------------------------------------------------------- header ---
st.title("🎯 CartPole: how fine should the grid be?")
st.caption("Discretise the state space and compare Monte Carlo (MC) and TD control.")

st.info(
    "**The idea in 3 lines**\n\n"
    "1. CartPole gives the agent **4 continuous numbers** (cart position, cart speed, pole angle, pole speed).\n"
    "2. A Q-table needs a *countable* list of states, so we cut every number into `bins` pieces. "
    "That makes **bins⁴ states**.\n"
    "3. **Too few bins** → different situations look the same, the agent is confused. "
    "**Too many bins** → the agent almost never sees the same box twice, so it cannot learn."
)

tab1, tab2, tab3 = st.tabs(
    ["1️⃣ Cut the state into boxes", "2️⃣ Train MC vs TD", "3️⃣ Cost of too coarse / too fine"]
)

# ================================================================= TAB 1 ====
with tab1:
    st.subheader("Step 1: turn 4 numbers into one state")
    bins = st.slider("Bins per number  (try 1, then 6, then 20)", 1, 20, 6)
    disc = Discretiser(bins)
    path = example_path()
    example = path[45]

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        m1, m2 = st.columns(2)
        m1.metric("Number of states (bins⁴)", f"{disc.n_states:,}")
        m2.metric("Q-table memory", memory_text(disc.n_states))

        show(plots.cartpole_figure(example, "One moment of CartPole"))

        names = ["cart position x", "cart speed", "pole angle θ", "pole speed θ̇"]
        table = pd.DataFrame(
            {
                "the 4 numbers": names,
                "value now": [round(v, 3) for v in example],
                "falls in box": [f"{disc.bin_of(example[d], d) + 1} of {bins}" for d in range(4)],
            }
        )
        st.dataframe(table, hide_index=True)
        st.caption(
            f"These 4 box numbers are combined into **one state id = {disc.state(example):,}** "
            f"(out of {disc.n_states:,}). The agent only ever sees this id."
        )

    with right:
        show(plots.grid_figure(disc, path))
        st.caption(
            "Grid lines = box borders. The orange line is a real path of the pole while a simple rule "
            "balances it. All points inside one box have the **same state id**: the agent cannot "
            "tell them apart."
        )

    zones = plots.find_zones(load_saved_results())
    if bins < zones["good_min"]:
        st.error(
            f"**Too coarse.** {disc.n_states:,} state{'' if disc.n_states == 1 else 's'}: big boxes mix up very different situations "
            "(for example 'pole leaning a little' and 'pole falling fast'). This is called **state aliasing**."
        )
    elif bins > zones["good_max"]:
        st.warning(
            f"**Too fine.** {disc.n_states:,} states: tiny boxes. The agent visits most of them rarely "
            "or never, so it has to learn each box separately. This is the **curse of dimensionality**."
        )
    else:
        st.success(
            f"**Good range.** {disc.n_states:,} states: boxes are small enough to separate the situations "
            "and few enough to be visited many times."
        )
    st.caption("The verdict above comes from the experiment in Tab 3.")

# ================================================================= TAB 2 ====
with tab2:
    st.subheader("Step 2: train Monte Carlo and TD on the same grid")
    st.markdown(
        "- **MC** waits until the episode is over, then learns from the **real total reward**.\n"
        "- **TD (Q-learning)** learns after **every step**, using a **guess** of the future reward."
    )

    c1, c2, c3 = st.columns(3)
    bins2 = c1.slider("Bins per number", 2, 20, 6, key="bins2")
    episodes = c2.slider("Training episodes", 200, 3000, 1000, step=100)
    seed = c3.number_input("Random seed", min_value=0, max_value=999, value=1)

    if st.button("▶ Train both agents", type="primary"):
        bar = st.progress(0.0, text="Starting ...")
        out = {}
        for i, algo in enumerate(("mc", "td")):
            def update(fraction, i=i, algo=algo):
                bar.progress((i + fraction) / 2, text=f"Training {plots.NAMES[algo]} ...")

            result = train(algo, bins2, episodes=episodes, seed=int(seed), progress=update)
            result["score"] = evaluate(result["Q"], result["disc"], episodes=30)
            result["frames"] = rollout(result["Q"], result["disc"])
            out[algo] = result
        bar.empty()
        st.session_state["run"] = {"bins": bins2, "episodes": episodes, "out": out}

    run = st.session_state.get("run")
    if not run:
        st.info("Choose a grid size and press **Train both agents** (takes a few seconds).")
    else:
        out = run["out"]
        st.markdown(
            f"**Results:** {run['bins']} bins per number = {run['bins'] ** 4:,} states, "
            f"{run['episodes']} training episodes."
        )
        col_mc, col_td = st.columns(2)
        for col, algo in ((col_mc, "mc"), (col_td, "td")):
            with col:
                st.markdown(f"##### {plots.NAMES[algo]}")
                a, b = st.columns(2)
                a.metric("Score after training", f"{out[algo]['score']:.0f} / 500")
                b.metric("Boxes ever visited", f"{out[algo]['visited_pct']:.1f}%")

        show(plots.learning_figure({a: out[a]["returns"] for a in ("mc", "td")}))
        st.caption(
            "Reward = number of steps the pole stays up (max 500). Early on the agent explores randomly, "
            "so the curve starts low. 'Score after training' = average of 30 test games with no exploration."
        )

        st.markdown("##### Watch the trained agents play (press ▶ Play)")
        v1, v2 = st.columns(2)
        for col, algo in ((v1, "mc"), (v2, "td")):
            with col:
                frames = out[algo]["frames"]
                show(plots.animation_figure(frames, f"{plots.NAMES[algo]}: pole stayed up {len(frames) - 1} steps"))

# ================================================================= TAB 3 ====
with tab3:
    st.subheader("Step 3: what does a bad grid cost?")

    if "my_results" in st.session_state:
        df = st.session_state["my_results"]
        st.caption("Showing the results of **your own run**.")
    else:
        df = load_saved_results()
        st.caption(
            f"Saved experiment: {df['bins'].nunique()} grid sizes × 2 algorithms × {df['seed'].nunique()} seeds, "
            f"{int(df['episodes'].iloc[0])} training episodes each. Every agent was tested on 30 games after training."
        )

    zones = plots.find_zones(df)
    show(plots.sweep_figure(df, zones))
    st.caption(
        "Lines = average over seeds. Shaded band = ±1 standard deviation (how much the seeds differ). "
        f"Green zone = grid sizes whose average score is at least 80% of the best one ({zones['best_score']:.0f})."
    )

    left, right = st.columns(2)
    with left:
        show(plots.bar_figure(df, "visited_pct", "Why 'too fine' hurts: boxes the agent ever visited",
                              "% of boxes visited", fmt=lambda v: f"{v:.1f}%"))
    with right:
        show(plots.bar_figure(df, "memory_kb", "Q-table memory grows with bins⁴",
                              "memory (KB, log scale)", log_y=True,
                              fmt=lambda v: size_text(v * 1024)))

    # ---- summary written from the real numbers ----
    g = df.groupby(["bins", "algo"])["score"].mean().unstack()
    small, big = int(df["bins"].min()), int(df["bins"].max())
    visited_big = df[df["bins"] == big]["visited_pct"].mean()
    mc_wins = int((g["mc"] > g["td"]).sum())
    episodes_used = int(df["episodes"].iloc[0])

    st.markdown("#### What the numbers say")
    st.markdown(
        f"- **Too coarse:** with only {small ** 4:,} state(s) the average score is {g.loc[small].mean():.0f} / 500. "
        "Different pole situations share a box, so the agent cannot react correctly.\n"
        f"- **Sweet spot:** the best average score ({zones['best_score']:.0f}) is at "
        f"{zones['best_bins'] ** 4:,} states ({zones['best_bins']} bins per number)."
    )
    if zones["good_max"] < big:
        st.markdown(
            f"- **Too fine:** with {big ** 4:,} states the agents visited only {visited_big:.1f}% of the boxes, "
            f"so most Q-values never got learned. The score falls to {g.loc[big].mean():.0f}, "
            f"and the Q-table needs {memory_text(big ** 4)}."
        )
    st.markdown(
        f"- **MC vs TD:** with {episodes_used} training episodes, MC scored higher on {mc_wins} of {len(g)} grid sizes. "
        "TD learns from guesses, so it needs more episodes to catch up: try **3000 episodes** in Tab 2."
    )

    with st.expander("Show the table of average scores"):
        table = g.rename(columns={"mc": "MC score", "td": "TD score"}).round(0)
        table.insert(0, "states", [b ** 4 for b in table.index])
        table["boxes visited (%)"] = df.groupby("bins")["visited_pct"].mean().round(1)
        st.dataframe(table)

    with st.expander("🔁 Run the experiment again yourself (about 2 minutes)"):
        if st.button("Run experiment"):
            bar = st.progress(0.0, text="Running ...")
            st.session_state["my_results"] = run_all(progress=bar.progress)
            st.rerun()
        if "my_results" in st.session_state and st.button("Go back to the saved results"):
            del st.session_state["my_results"]
            st.rerun()
