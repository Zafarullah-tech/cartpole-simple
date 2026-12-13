"""
plots.py - every chart / drawing used by the app.
No learning happens here, it only DRAWS things.
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from rl import HIGH, LOW

BLUE = "#2563EB"      # Monte Carlo
ORANGE = "#EA580C"    # TD (Q-learning)
GREEN = "#16A34A"
RED = "#DC2626"
AMBER = "#D97706"
GREY = "#64748B"
COLORS = {"mc": BLUE, "td": ORANGE}
NAMES = {"mc": "Monte Carlo (MC)", "td": "TD (Q-learning)"}


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ==========================================================================
# 1. Drawing the cart and the pole
# ==========================================================================
def _cart_xy(x):
    return [x - 0.3, x + 0.3, x + 0.3, x - 0.3, x - 0.3], [0, 0, 0.3, 0.3, 0]


def _pole_xy(x, theta):
    return [x, x + math.sin(theta)], [0.3, 0.3 + math.cos(theta)]


def _cartpole_layout(title):
    return dict(
        title=dict(text=title, x=0.01, font=dict(size=15)),
        xaxis=dict(range=[-2.7, 2.7], visible=False, fixedrange=True),
        yaxis=dict(range=[-0.35, 1.5], visible=False, scaleanchor="x", fixedrange=True),
        height=270,
        margin=dict(l=5, r=5, t=40, b=5),
        template="plotly_white",
        showlegend=False,
    )


def _static_traces(x, theta, label):
    cx, cy = _cart_xy(x)
    px, py = _pole_xy(x, theta)
    return [
        go.Scatter(x=[-2.6, 2.6], y=[0, 0], mode="lines", line=dict(color=GREY, width=3), hoverinfo="skip"),
        go.Scatter(                     # the two "game over" walls at x = +-2.4
            x=[-2.4, -2.4, None, 2.4, 2.4], y=[-0.15, 0.4, None, -0.15, 0.4],
            mode="lines", line=dict(color=RED, width=2, dash="dot"), hoverinfo="skip",
        ),
        go.Scatter(x=cx, y=cy, mode="lines", fill="toself", fillcolor=BLUE,
                   line=dict(color="#1E3A8A", width=2), hoverinfo="skip"),
        go.Scatter(x=px, y=py, mode="lines", line=dict(color=ORANGE, width=9), hoverinfo="skip"),
        go.Scatter(x=[x], y=[0.3], mode="markers", marker=dict(color=RED, size=11), hoverinfo="skip"),
        go.Scatter(x=[0], y=[1.4], mode="text", text=[label], textfont=dict(size=13, color=GREY), hoverinfo="skip"),
    ]


def cartpole_figure(obs, title="CartPole"):
    """A still picture of the cart and the pole for one observation."""
    x, _, theta, _ = obs
    fig = go.Figure(_static_traces(x, theta, ""))
    fig.update_layout(**_cartpole_layout(title))
    return fig


def animation_figure(frames, title):
    """Animated CartPole (with a Play button) from a list of observations."""
    step = max(1, math.ceil(len(frames) / 150))        # keep at most ~150 frames
    picked = list(range(0, len(frames), step))
    n = len(frames) - 1

    def label(i):
        return f"step {i} / {n}"

    x0, _, th0, _ = frames[0]
    fig = go.Figure(_static_traces(x0, th0, label(0)))

    anim_frames = []
    for i in picked:
        x, _, th, _ = frames[i]
        cx, cy = _cart_xy(x)
        px, py = _pole_xy(x, th)
        anim_frames.append(
            go.Frame(
                name=str(i),
                traces=[2, 3, 4, 5],
                data=[
                    go.Scatter(x=cx, y=cy),
                    go.Scatter(x=px, y=py),
                    go.Scatter(x=[x], y=[0.3]),
                    go.Scatter(x=[0], y=[1.4], text=[label(i)]),
                ],
            )
        )
    fig.frames = anim_frames

    ms = int(20 * step)                                   # real-time speed (0.02 s per step)
    play = dict(frame=dict(duration=ms, redraw=True), fromcurrent=True, transition=dict(duration=0))
    fig.update_layout(
        **_cartpole_layout(title),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.01, y=0.02, xanchor="left", yanchor="bottom",
            buttons=[
                dict(label="▶ Play", method="animate", args=[None, play]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ],
        )],
    )
    return fig


# ==========================================================================
# 2. Tab 1: the grid over (theta, theta_dot)
# ==========================================================================
def grid_figure(disc, path):
    """Grid lines + a real path of the pole through the grid."""
    theta_edges, speed_edges = disc.edges(2), disc.edges(3)
    fig = go.Figure()

    # shade every box that the path touched
    touched = {(disc.bin_of(o[2], 2), disc.bin_of(o[3], 3)) for o in path}
    for i, j in touched:
        fig.add_shape(type="rect", x0=theta_edges[i], x1=theta_edges[i + 1],
                      y0=speed_edges[j], y1=speed_edges[j + 1],
                      fillcolor=_rgba(BLUE, 0.18), line=dict(width=0), layer="below")
    for e in theta_edges:
        fig.add_vline(x=e, line_width=1, line_color="rgba(100,116,139,0.55)")
    for e in speed_edges:
        fig.add_hline(y=e, line_width=1, line_color="rgba(100,116,139,0.55)")

    fig.add_trace(go.Scatter(
        x=[o[2] for o in path], y=[o[3] for o in path], mode="lines+markers",
        line=dict(color=ORANGE, width=2), marker=dict(size=5, color=ORANGE),
        name="path of the pole", hovertemplate="θ=%{x:.3f} rad<br>θ̇=%{y:.2f} rad/s<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"What the agent sees: {len(touched)} shaded boxes visited "
                        f"(out of {disc.bins ** 2} boxes in this 2-D view)", x=0.01, font=dict(size=14)),
        xaxis=dict(title="pole angle θ (rad)", range=[LOW[2], HIGH[2]], zeroline=False),
        yaxis=dict(title="pole rotation speed θ̇ (rad/s)", range=[LOW[3], HIGH[3]], zeroline=False),
        height=430, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white", showlegend=False,
    )
    return fig


# ==========================================================================
# 3. Tab 2: learning curves
# ==========================================================================
def learning_figure(results):
    """results = {"mc": returns_list, "td": returns_list}"""
    fig = go.Figure()
    for algo, returns in results.items():
        smooth = pd.Series(returns).rolling(50, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=list(range(1, len(returns) + 1)), y=smooth, mode="lines",
            name=NAMES[algo], line=dict(color=COLORS[algo], width=3),
        ))
    fig.update_layout(
        title=dict(text="Learning curve: how long the pole stays up during training", x=0.01, font=dict(size=15)),
        xaxis_title="training episode", yaxis_title="reward per episode (average of last 50)",
        yaxis=dict(range=[0, 520]), height=360, template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.12, x=0.35),
    )
    return fig


# ==========================================================================
# 4. Tab 3: the cost of discretisation
# ==========================================================================
def find_zones(df):
    """
    Which grid sizes are 'good'?  Rule: the average score of the two algorithms
    is at least 80% of the best average score.
    Smaller grids -> too coarse, bigger grids -> too fine.
    """
    avg = df.groupby("bins")["score"].mean()
    good = avg[avg >= 0.8 * avg.max()].index
    return {
        "best_bins": int(avg.idxmax()),
        "best_score": float(avg.max()),
        "good_min": int(good.min()),
        "good_max": int(good.max()),
    }


def _tick_labels(bins_list):
    return [f"{b ** 4:,}<br>({b} bins)" for b in bins_list]


def sweep_figure(df, zones):
    """Score vs grid size, MC and TD, with the three coloured zones."""
    bins_list = sorted(df["bins"].unique())
    pos = {b: i for i, b in enumerate(bins_list)}
    fig = go.Figure()

    # coloured zones
    lo, hi = pos[zones["good_min"]] - 0.5, pos[zones["good_max"]] + 0.5
    last = len(bins_list) - 0.5
    for x0, x1, color, text in [(-0.5, lo, RED, "Too coarse"), (lo, hi, GREEN, "Sweet spot"), (hi, last, AMBER, "Too fine")]:
        if x1 > x0:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.10, line_width=0, layer="below")
            fig.add_annotation(x=(x0 + x1) / 2, y=1.0, yref="paper", text=f"<b>{text}</b>",
                               showarrow=False, font=dict(color=color, size=14), yanchor="bottom")

    for algo in ("mc", "td"):
        g = df[df["algo"] == algo].groupby("bins")["score"].agg(["mean", "std"]).reindex(bins_list).fillna(0)
        x = [pos[b] for b in bins_list]
        fig.add_trace(go.Scatter(x=x + x[::-1],
                                 y=list(g["mean"] + g["std"]) + list(g["mean"] - g["std"])[::-1],
                                 fill="toself", fillcolor=_rgba(COLORS[algo], 0.15),
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=g["mean"], mode="lines+markers", name=NAMES[algo],
                                 line=dict(color=COLORS[algo], width=3), marker=dict(size=8),
                                 hovertemplate="score %{y:.0f}<extra>" + NAMES[algo] + "</extra>"))
    fig.update_layout(
        xaxis=dict(title="number of states  (bins per number)", tickmode="array",
                   tickvals=list(range(len(bins_list))), ticktext=_tick_labels(bins_list), range=[-0.5, last]),
        yaxis=dict(title="score after training (max 500)", range=[0, 520]),
        height=440, template="plotly_white", margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=-0.28, x=0.3),
    )
    return fig


def bar_figure(df, column, title, ytitle, log_y=False, fmt=lambda v: f"{v:.0f}"):
    """Simple bar chart of one column (averaged over seeds and algorithms).
    `fmt` turns a number into the label printed above its bar."""
    bins_list = sorted(df["bins"].unique())
    values = df.groupby("bins")[column].mean().reindex(bins_list)
    fig = go.Figure(go.Bar(
        x=list(range(len(bins_list))), y=values, marker_color=GREY,
        text=[fmt(v) for v in values], textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=14)),
        xaxis=dict(tickmode="array", tickvals=list(range(len(bins_list))),
                   ticktext=_tick_labels(bins_list), title="number of states"),
        yaxis=dict(title=ytitle, type="log" if log_y else "linear"),
        height=330, template="plotly_white", margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig
