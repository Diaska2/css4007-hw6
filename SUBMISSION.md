# HW6 submission

## AI-use declaration

- **Claude (Anthropic, Sonnet 5.5)** wrote the first versions of all code (`floors.py`, `gridworld.py`, `solver.py`, `run_part_c.py`, `part_b.py`), the hand-calculation worksheet in `outputs/part_a_calculations.md`, and the draft of this file. It also ran the programs and found and fixed two bugs: a wrong forced-path rule check, and correlated seeds between the random-action generator and the environment (fixed in `part_b.py`).
- I (the student) must still: copy the Part A calculations onto paper, photograph and commit them before the first program, re-run Part B with real Gymnasium, and read and understand everything before submitting.

## Setup and reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, gymnasium
python run_part_c.py                     # Part C: rule checks, solver, simulations -> outputs/part_c_*
python part_b.py                         # Part B: 4 conditions x 3 batches x 50 -> outputs/part_b_*
python part_b.py --backend gymnasium     # same, but fails loudly if Gymnasium is missing
```

Versions are written by `part_b.py` to `outputs/versions.txt`. The runs in this folder used Python 3.13 and NumPy 2.5.3.
**Gymnasium was not installed in the environment where these files were generated (no network for pip), so every Part B number below comes from a local stand-in** (`LocalFrozenLake` in `part_b.py`) that copies the FrozenLake-v1 4x4 rules (same map, actions, reward 1 only at the goal, slip 1/3 each, 100-step limit). Its random stream differs from Gymnasium's, so exact counts will change. **Re-run `python part_b.py` with Gymnasium installed and refresh the Part B table before submitting.**

## Part A — Paper calculations

Worksheet (to copy to paper): [outputs/part_a_calculations.md](outputs/part_a_calculations.md). Scan/photo: `TODO — add photo here and commit before the first program`.

V1 map (every nonterminal tile):

```
 -1   -1   10    G
 -1    #   -1    H
 -1   -1   -1   -1
```

V2 using only V1: (1,2) = 8.0, best **right** (up -3.9, right 8.0, down -3.9, left -1.9); (1,3) = 10.0, best **right** (up 8.0, right 10, down -1.9, left -3.9); (2,3) ice = 5.21, best **up** (up 0.8·8 + 0.1·(-1.9) + 0.1·(-10) = 5.21; right -7.39; down -2.71; left -0.91). No ties at the maximum. Two rounds are not enough because V2 looks only two steps ahead, the values are still changing (ice: V2 = 5.21, converged 5.82), and only three tiles were computed.

## Part B — FrozenLake

### Fixed policy, written before the experiments

Actions on `SFFF / FHFH / FFFH / HFFG` (state = row·4 + col): 0 down, 1 right, 2 down, 3 left, 4 down, 6 down, 8 right, 9 right, 10 down, 13 right, 14 right.
Reasoning: the shortest hole-free route is 0→4→8→9→10→14→15 (down, down, right, right, down, right). Every other nonterminal state takes the shortest hole-free step toward the goal. It was designed for the non-slippery lake and kept unchanged for the slippery one.

### Results (PROVISIONAL: local stand-in, not Gymnasium; see Setup)

| Slippery? | Policy | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Success % | Mean steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| False | random | 11 | 1 | 49 | 0 | 2% | 8.26 |
| False | random | 22 | 1 | 49 | 0 | 2% | 9.08 |
| False | random | 33 | 0 | 50 | 0 | 0% | 6.94 |
| False | fixed | 11 | 50 | 0 | 0 | 100% | 6.00 |
| False | fixed | 22 | 50 | 0 | 0 | 100% | 6.00 |
| False | fixed | 33 | 50 | 0 | 0 | 100% | 6.00 |
| True | random | 11 | 1 | 49 | 0 | 2% | 6.26 |
| True | random | 22 | 0 | 50 | 0 | 0% | 7.20 |
| True | random | 33 | 1 | 49 | 0 | 2% | 7.36 |
| True | fixed | 11 | 0 | 50 | 0 | 0% | 4.66 |
| True | fixed | 22 | 2 | 48 | 0 | 4% | 4.70 |
| True | fixed | 33 | 3 | 47 | 0 | 6% | 5.82 |

Files: [episode rows](outputs/part_b_episodes.csv), [summary](outputs/part_b_summary.md), [one text-rendered episode](outputs/part_b_sample_episode.txt), [success/failure traces for every condition](outputs/part_b_traces.txt), [versions](outputs/versions.txt).
The random action generator is seeded with `[episode_seed, 7]` so it is reproducible but independent of the environment's own generator, which `reset(seed=episode_seed)` seeds. The same 150 episode seeds are used in all four conditions.

**What slipping changed.** Without slipping the fixed policy follows its route and reaches the goal in 150/150 episodes in exactly 6 steps. With slipping the same policy reaches it in only 5/150: the route runs next to holes (state 4 beside hole 5, state 10 beside hole 11, state 8 beside hole 12), and every step has a 2/3 chance of moving sideways. The random policy was already almost always failing (2/150 goals in both settings); a uniformly random choice followed by a uniform slip is still a uniform random direction, so its success stays near zero. No episode hit the 100-step limit in any condition (every episode ended in the goal or a hole), so the time-limit column is all zeros.

**Consistency.** The deterministic fixed policy is identical in every batch. The random and slippery-fixed results move between batches (0-2% and 0-6%), which is what small samples of rare events do, so those percentages are rough estimates, not exact rates.

**Why one successful episode is not enough.** A single success can be luck: the random policy reaches the goal in a few episodes by chance, and a slippery fixed policy with a ~3% rate still produces occasional successes. Only repeated, seeded runs with the outcome counted per batch show the rate and its variation.

**Traces.** The successful and failed traces are in `outputs/part_b_traces.txt` (for example the slippery fixed policy: success seed 22046 in 10 steps, failure seed 11000 in 4 steps). Time-limit outcomes never occurred, and the traces file says so for each condition.

**Why this is not training.** The policy tables never change; episodes only measure how good a fixed rule is. Nothing uses the rewards to update the policy, so no learning happens.

## Part C — Custom solver

### Compare code with paper

[outputs/part_c_paper_vs_code.txt](outputs/part_c_paper_vs_code.txt): V1 for all nine nonterminal tiles and all twelve V2 action values match the hand calculations exactly (V2(1,2) = 8.0, V2(1,3) = 10.0, V2(2,3) = 5.21). There were no discrepancies to correct.

### Values, policies and convergence

[Paper map values and policy](outputs/part_c_paper_map_values_policy.txt) · [extended map values and policy](outputs/part_c_extended_map_values_policy.txt).

| Map | Iterations (full updates) | Final max change | Converged |
| --- | --- | --- | --- |
| paper | 12 | 2.2e-07 | yes |
| extended | 11 | 2.4e-07 | yes |

Tolerance 1e-6, safeguard 10,000 iterations. Tie-breaking: actions whose Q-values differ by less than 1e-9 are tied and the first in the order up, right, down, left is used for the arrow; all tied actions are listed in the map files (no ties at the maximum occurred on either map).

Paper map policy and values:

```
 4.200   8.000  10.000   G            →  →  →  G
 2.780   #       5.824   H            ↑  #  ↑  H
 1.536   2.818   4.242   2.818        →  →  ↑  ←
```

Extended map policy and values (the only changes are in the bottom row: V(3,1) = 1.502 and the arrow at S):

```
 4.200   8.000  10.000   G            →  →  →  G
 2.780   #       5.824   H            ↑  #  ↑  H
 1.502   2.818   4.242   2.818        ↑  →  ↑  ←
```

### Simulation results

Policy simulated for 50 episodes per batch, seeds 1000·batch + i, 100-step limit, discounted return r0 + 0.9 r1 + ...
Files: [episodes](outputs/part_c_episodes.csv), [summary](outputs/part_c_simulation_summary.md).

| Map | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Mean steps | Mean discounted return |
| --- | --- | --- | --- | --- | --- | --- |
| paper | 11 | 47 | 3 | 0 | 5.04 | 2.230 |
| paper | 22 | 44 | 6 | 0 | 4.96 | 1.442 |
| paper | 33 | 42 | 8 | 0 | 4.88 | 0.970 |
| extended | 11 | 50 | 0 | 0 | 5.00 | 1.502 |
| extended | 22 | 50 | 0 | 0 | 5.00 | 1.502 |
| extended | 33 | 50 | 0 | 0 | 5.00 | 1.502 |

### Explain your results

**What changed with sand and water.** [Map comparison](outputs/part_c_map_comparison.txt). The values of the sand and water tiles themselves do not change (V(3,2) = 2.818 and V(3,4) = 2.818 on both maps) because a tile's reward is paid when you ENTER it, so the extra cost shows up in the values of the tiles next to it. The start tile changed: V(3,1) fell from 1.536 to 1.502, and the best action at S changed from right to up. On the paper map moving right costs -1 + 0.9·2.818 = 1.536 at S; with sand on (3,2) it costs -2 + 0.9·2.818 = 0.536, which makes the left-column route (up, up, right through mud, right, right: 1.502) the best. The water at (3,4) only matters if you enter it from (3,3) or (2,4), and the policy never does.

**Where cost and risk mattered.** The paper policy goes S → (3,2) → (3,3) → ice → (1,3) → G, because it avoids the -3 mud and the -2 sand does not exist yet. That route steps on ice, which has a 10% chance of sliding into the hole, so 17 of 150 episodes (11%) end in the hole. Once sand makes that route costlier, the extended policy takes the all-deterministic left-column route, paying -3 for mud but with zero hole risk: 150/150 goals, exactly 5 steps and return 1.502 every time. On the ice tile both maps choose up, the action with the best value (5.824 versus 4.475 for left, 1.678 for down and -6.918 for right).

**Simulations versus computed values.** V*(start) is an expected discounted return over infinite horizon; simulations are 150 finite episodes capped at 100 steps. On the paper map the simulated mean discounted return over all 150 episodes was 1.547 against V* = 1.536, close but not equal because the samples are random (batch means range from 0.970 to 2.230). On the extended map the policy is deterministic, so every episode gives 1.502 = V* exactly. Both policies end every episode in far fewer than 100 steps, so the cap does not cut off any return.

### Rule checks

[outputs/part_c_rule_checks.txt](outputs/part_c_rule_checks.txt): all checks pass. They cover boundary moves staying in place with the tile's reward (e.g. (1,1) up = stay, -1), wall moves (mud down = stay on mud, -3), ice probabilities 0.8 + 0.1 + 0.1 = 1 for every action and every (state, action) on both maps, floor rewards (mud -3, sand -2, water -5, goal +10, floor -1, hole -10), moves from sand and water being deterministic, no transitions or reward after G or H, and a forced run that stops at the goal with the expected discounted return.
