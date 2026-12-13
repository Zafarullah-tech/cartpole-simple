# CartPole: how fine should the grid be?

**Task:** discretise the CartPole state space and compare Monte Carlo (MC) and TD control.
Show the cost of discretising too coarsely or too finely.

## How to run (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

(macOS/Linux: use `source .venv/bin/activate` instead of the second line.)
The browser opens by itself. Always run the commands **inside this folder**.

## The 4 files you need to understand

| File | What it does |
|---|---|
| `rl.py` | The learning code. `Discretiser` (4 numbers -> 1 state id), `train` (MC and TD/Q-learning), `evaluate`. About 150 lines. |
| `plots.py` | Only draws charts and the animated cart. No learning here. |
| `run_experiments.py` | Trains many agents for many grid sizes and saves `results.csv`. |
| `app.py` | The 3-tab web page. It reads `results.csv` and calls `rl.py`. |

`results.csv` is the saved experiment (5 seeds, 1000 episodes, grids from 1 to 160,000 states).
You can re-create it with `python run_experiments.py` (about 1-2 minutes) or with the button in Tab 3.

## The 3 tabs

1. **Cut the state into boxes** - move the slider, see how 4 numbers become one state id, how big the Q-table gets, and the verdict (too coarse / good / too fine).
2. **Train MC vs TD** - train both on the same grid, compare learning curves and scores, watch both agents play.
3. **Cost of too coarse / too fine** - score, visited boxes and memory for every grid size.

## The two algorithms in one line each

- **MC:** play the whole episode, then update each visited (state, action) towards the *real* total reward `G`.
  `Q(s,a) += alpha * (G - Q(s,a))`
- **TD (Q-learning):** update after *every step* towards `reward + gamma * best Q of the next state` (a guess).
  `Q(s,a) += alpha * (reward + gamma * max Q(s',a') - Q(s,a))`

## Results of the saved experiment (average score, max 500, 1000 episodes)

| bins per number | states | MC | TD |
|---|---|---|---|
| 1 | 1 | 9 | 9 |
| 2 | 16 | 215 | 55 |
| 4 | 256 | 227 | 165 |
| 6 | 1,296 | 303 | 146 |
| 10 | 10,000 | 274 | 103 |
| 20 | 160,000 | 137 | 52 |

- Too coarse: 1 state cannot balance at all (score 9).
- Too fine: with 160,000 states the agent visits only about 2% of the boxes and the score drops.
- In this setup MC scores higher than TD. TD improves a lot with more episodes (try 3000 in Tab 2).
  No agent is perfect: a plain Q-table with only 1000 episodes rarely reaches 500.
