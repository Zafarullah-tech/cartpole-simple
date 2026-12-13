"""
run_experiments.py - runs the main experiment and saves results.csv

The question:  "How does the NUMBER OF BINS change how well MC and TD learn?"

For every grid size we train both algorithms several times (different random
seeds) with the SAME training budget, then test the learned policy.

Run it with:   python run_experiments.py
(takes 1-2 minutes; the app already ships with a results.csv, so this is optional)
"""

import pandas as pd

from rl import evaluate, train

BINS_LIST = [1, 2, 3, 4, 6, 8, 10, 14, 20]   # bins per number -> bins**4 states
SEEDS = [1, 2, 3, 4, 5]
EPISODES = 1000                               # same budget for every grid


def run_all(bins_list=BINS_LIST, seeds=SEEDS, episodes=EPISODES, progress=None):
    rows = []
    total_jobs = len(bins_list) * len(seeds) * 2
    done_jobs = 0
    for bins in bins_list:
        for seed in seeds:
            for algo in ("mc", "td"):
                result = train(algo, bins, episodes=episodes, seed=seed)
                rows.append(
                    {
                        "algo": algo,
                        "bins": bins,
                        "states": bins ** 4,
                        "seed": seed,
                        "episodes": episodes,
                        "score": evaluate(result["Q"], result["disc"], episodes=30),
                        "visited_pct": result["visited_pct"],
                        "memory_kb": bins ** 4 * 2 * 8 / 1024,
                    }
                )
                done_jobs += 1
                if progress:
                    progress(done_jobs / total_jobs)
                else:
                    print(f"bins={bins:2d}  {algo}  seed={seed}  score={rows[-1]['score']:.0f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run_all()
    df.to_csv("results.csv", index=False)
    print("\nSaved results.csv")
    print(df.groupby(["bins", "algo"])["score"].mean().unstack().round(0))
