"""
rl.py - the whole reinforcement-learning part of the project (about 150 lines).

CartPole gives us 4 continuous numbers every step:
    x          cart position
    x_dot      cart speed
    theta      pole angle
    theta_dot  pole rotation speed

A Q-table needs a *finite* list of states, so we cut every number into
`bins` equal pieces ("discretise"). With `bins` pieces per number there are
bins ** 4 states in total.   (bins=6  ->  1,296 states)
"""

import random

import gymnasium as gym
import numpy as np

# Values outside these limits are clipped. The velocities are not limited by
# CartPole itself, so we pick the range in which they almost always stay.
LOW = (-2.4, -2.0, -0.21, -3.0)
HIGH = (2.4, 2.0, 0.21, 3.0)


class Discretiser:
    """Turns 4 continuous numbers into ONE integer state id."""

    def __init__(self, bins):
        self.bins = int(bins)
        self.n_states = self.bins ** 4

    def bin_of(self, value, dim):
        """Which bin (0 .. bins-1) does one number fall into?"""
        lo, hi = LOW[dim], HIGH[dim]
        value = min(max(value, lo), hi)                   # clip
        k = int((value - lo) / (hi - lo) * self.bins)     # scale to 0..bins
        return min(k, self.bins - 1)

    def state(self, obs):
        """4 numbers -> one state id."""
        b = self.bins
        s = 0
        for dim in range(4):
            s = s * b + self.bin_of(obs[dim], dim)
        return s

    def edges(self, dim):
        """Positions of the bin borders (used for drawing the grid)."""
        return list(np.linspace(LOW[dim], HIGH[dim], self.bins + 1))


# --------------------------------------------------------------------------
# Choosing actions
# --------------------------------------------------------------------------
def best_action(q_row, rng):
    """Greedy action; if both actions look equal, pick randomly."""
    if q_row[0] == q_row[1]:
        return rng.randint(0, 1)
    return 0 if q_row[0] > q_row[1] else 1


def epsilon_greedy(q_row, eps, rng):
    """With probability eps explore (random), otherwise exploit (best)."""
    if rng.random() < eps:
        return rng.randint(0, 1)
    return best_action(q_row, rng)


# --------------------------------------------------------------------------
# Training: Monte Carlo (MC) and Temporal Difference (TD = Q-learning)
# --------------------------------------------------------------------------
def train(algo, bins, episodes=800, alpha=0.1, gamma=0.99, seed=0, progress=None):
    """
    Train one agent and return a dict with the results.

    algo = "mc"  -> Monte Carlo: wait until the episode ends, then update
                    every visited (state, action) with the REAL total return G.
    algo = "td"  -> Q-learning:  update after EVERY step using a guess of
                    the future:  reward + gamma * (best Q of the next state).
    """
    rng = random.Random(seed)
    env = gym.make("CartPole-v1")
    disc = Discretiser(bins)
    Q = np.zeros((disc.n_states, 2))
    visited = np.zeros(disc.n_states, dtype=bool)
    returns = []

    for ep in range(episodes):
        # exploration: starts fully random (1.0), falls to 5% after 70% of training
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))

        obs, _ = env.reset(seed=seed * 100_000 + ep)
        s = disc.state(obs)
        visited[s] = True
        done, total, memory = False, 0.0, []

        while not done:
            a = epsilon_greedy(Q[s], eps, rng)
            obs, r, terminated, truncated, _ = env.step(a)
            s2 = disc.state(obs)
            visited[s2] = True
            done = terminated or truncated
            total += r

            if algo == "td":
                # target = reward + discounted value of the best next action
                # (if the pole really fell there is no "next")
                target = r if terminated else r + gamma * Q[s2].max()
                Q[s, a] += alpha * (target - Q[s, a])
            else:
                memory.append((s, a, r))
            s = s2

        if algo == "mc":
            # go backwards through the episode, computing the return G
            first_visit = {}
            for t, (s_t, a_t, _) in enumerate(memory):
                first_visit.setdefault((s_t, a_t), t)
            G = 0.0
            for t in range(len(memory) - 1, -1, -1):
                s_t, a_t, r_t = memory[t]
                G = r_t + gamma * G
                if first_visit[(s_t, a_t)] == t:          # first visit only
                    Q[s_t, a_t] += alpha * (G - Q[s_t, a_t])

        returns.append(total)
        if progress and (ep % 20 == 0 or ep == episodes - 1):
            progress((ep + 1) / episodes)

    env.close()
    return {
        "algo": algo,
        "disc": disc,
        "Q": Q,
        "returns": returns,
        "visited_pct": 100.0 * visited.mean(),
    }


# --------------------------------------------------------------------------
# Testing a trained agent (no exploration, no learning)
# --------------------------------------------------------------------------
def evaluate(Q, disc, episodes=50, seed=12345):
    """Average score of the greedy policy. 500 is the maximum."""
    rng = random.Random(seed)
    env = gym.make("CartPole-v1")
    scores = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            a = best_action(Q[disc.state(obs)], rng)
            obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            total += r
        scores.append(total)
    env.close()
    return float(np.mean(scores))


def rollout(Q, disc, seed=7):
    """One greedy episode; returns the list of observations (for animation)."""
    rng = random.Random(seed)
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    frames, done = [list(obs)], False
    while not done:
        a = best_action(Q[disc.state(obs)], rng)
        obs, _, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        frames.append(list(obs))
    env.close()
    return frames


def simple_controller_episode(seed=3):
    """
    A hand-made 'balancing rule' (push the cart the way the pole is falling).
    Used only to draw a realistic path on the grid in Tab 1.
    """
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    path, done = [list(obs)], False
    while not done and len(path) < 200:
        a = 1 if (obs[2] + 0.5 * obs[3]) > 0 else 0
        obs, _, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        path.append(list(obs))
    env.close()
    return path
