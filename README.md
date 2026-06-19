# Robot-Arm Grasping with RL — Does reward design *cause* the policy's behavior?

> A controlled reward-design study in simulation: train a Franka arm to lift-and-place a
> cube with **PPO** on Isaac Lab's `Isaac-Lift-Cube-Franka-v0`, then change **one reward
> axis at a time** and watch the learned policy move in **both directions — collapse and
> repair**. The subject here is not absolute performance; it is the **causal link from
> reward to behavior**, established with **seed-paired** comparison.

Isaac Lab + PPO are used as a *controlled stage*. The stage (framework, task, PPO) is
off-the-shelf; the contribution is the **experiment design, the reward design, the
reward-hacking debugging, and the analysis**.

## TL;DR — the finding

Changing a single reward term drives the same policy either way: **remove the transport
reward and the behavior is gone (E3); over-penalize motion and the policy dies (E5); add
the right term and a broken seed is fixed (E7).** All three are shown with seed-paired
comparison, so the change is the reward — not seed luck.

![baseline vs E7 on the same goal](docs/assets/demo_e7_vs_baseline.gif)

*The same seed-42 policy on the same commanded goal. **Left (baseline):** the cube ends up
off the goal (the floating RGB triad). **Right (E7, + hold reward):** the cube is placed at
the goal and held there. Same task, same seed — the only difference is one added reward term.*

The best result is not the headline success rate but the *mechanism*: a reward-term
decomposition shows the E7 "hold" bonus worked by **walking the policy into the precise
zone where the existing fine-grained reward lived** — a *bridge* that turned the bad-basin
seed into a good-basin one (`fine_grained` 0.28 → 3.46). That is the strongest piece of
analysis in this project.

## Results — at a glance (seed-paired, 3 seeds 42/123/7)

All runs share one protocol: `num_envs 4096`, `1500 iter`, training seeds {42,123,7},
evaluation `eval_seed 1000` · 64env×8ep (512 episodes) · success = `dist<0.08 ∧ hold≥10`.
**Baseline and each variant are compared seed-by-seed (42-vs-42, …), not as a mean.**

| Experiment | Change (one reward axis) | Mean success@0.08 | per-seed (42 / 123 / 7) | drift, seed 42 | Behavior |
|---|---|---|---|---|---|
| **baseline** | stock reward (6 terms) | **0.843** | 0.53 / 1.00 / 1.00 | 0.039 m | transports & holds (seed 42 unstable, drifts) |
| **E3** | remove `object_goal_tracking` | **0.005** ↓ | 0.00 / 0.02 / 0.00 | — | **lifts but stops** (18–23 cm from goal) |
| **E5** | smoothness penalty ×10 | **0.000** ↓ | 0.00 / 0.00 / 0.00 | — | **freezes** (arm barely moves) |
| **E7** | add hold reward (hand-designed) | **1.000** ↑ | 1.00 / 1.00 / 1.00 | **0.0019 m** | transports & holds (stable, **drift gone**) |

**Reading the table.** drift = `final_dist − min_dist` (how far the cube backs off the
goal right before the episode ends). Reward *magnitudes* are **not** compared across
experiments — each variant has a different reward function — so the comparison is success
rate, distance, and seed-variance spread only.

> **Footnote — why the framing is "cause", not "score".** Two of three baseline seeds
> already solve the task at 100%. The point is not to beat that ceiling but to show that a
> single reward edit *causes* a specific behavior change in a controlled, seed-paired way.
> See [docs/SPEC.md §1](docs/SPEC.md) and [docs/M3_analysis.md](docs/M3_analysis.md).

## The stage / the task

- **Task:** `Isaac-Lift-Cube-Franka-v0` — a Franka Panda lifts a DexCube and transports it
  to a commanded mid-air pose (goal z 0.25–0.5). Not a reach: it is **approach → lift →
  transport-to-goal**, shaped in stages.
- **Stock reward, 6 terms** (composite): `reaching_object`(+1) → `lifting_object`(+15) →
  `object_goal_tracking`(+16) + `_fine_grained`(+5) + smoothness penalties
  `action_rate`/`joint_vel`. A lift gate (z>0.04) multiplies the transport terms, so the
  transport reward only "opens" once the cube is lifted.
- **Success is defined by me** — the task has no success-termination, so there is no
  built-in success rate. I define success as `lifted ∧ ‖cube−goal‖<0.08 m` sustained for
  **10 consecutive steps** (rejects momentary clipping), threshold 0.08 calibrated to the
  baseline distribution (center of the 50–80% band).
- Source-level analysis and rationale: [docs/SPEC.md](docs/SPEC.md) §2, §5.

## Finding 1 — the large baseline seed variance only appears on the *hard* part

Same reward, same 1500 iter, yet the seeds split: **2/3 seeds solve it completely (100%),
seed 42 only reaches 53%.**

| Experiment | final Mean reward (42 / 123 / 7) | seed spread |
|---|---|---|
| baseline | 100.7 / 147.3 / 148.1 | **~47 (large, bimodal)** |
| E3 (transport removed) | 67.2 / 69.6 / 64.9 | ~5 |
| E5 (penalty over-scaled) | 0.55 / 0.55 / 0.44 | ~0.1 |
| E7 (hold added) | 167.1 / 160.9 / 170.3 | ~9 |

The variance only arises while learning **precise placement** (getting the cube to the
goal at sub-cm and *holding* it there). Remove that part (E3/E5) or pull the policy
straight into it (E7), and **all seeds converge to the same place — the variance
disappears.**

→ This is why **single-seed conclusions are banned** here: looking only at seed 42 would
have mislabeled this a "53% task", and it is why every comparison is **seed-paired**.

## Finding 2 (the core result) — *how* the E7 hold reward worked

E7's point is not "it raised success." It is that a **reward-term decomposition** explains
*why* it did.

**Why it was designed (a measured baseline weakness):** seed 42 brought the cube near the
goal and then drifted off at the end of the episode (`min_dist` 0.067 < `final_dist` 0.106
= 39 mm drift). The stock `object_goal_tracking` rewards *getting close* but adds no
incentive to *stay*. So I designed a new term that rewards **dwelling** in a tight zone:

```
object_goal_hold = 1.0  if (lifted ∧ ‖cube−goal‖ < r_hold)  else 0.0      # weight 5
```

`r_hold=0.05` is deliberately **tighter** than the success threshold (0.08) so a
success@0.08 improvement is **not tautological** with the reward. Unlike the stock tanh
terms (which always chase the exact center), this term is **flat** inside the zone, so the
episode return is proportional to dwell-steps — it rewards *staying*, not *re-centering*.

**Reward-term decomposition — what actually changed (episode sum, end of training):**

| term (weight) | baseline seed42 (53%) | baseline seed123 (100%) | **E7 seed42 (100%)** |
|---|---|---|---|
| `object_goal_tracking` (16) | **8.55** | 13.31 | **13.37** |
| `..._fine_grained` (5) | **0.28** | 3.43 | **3.46** |
| `object_goal_hold` (5, E7 only) | — | — | 4.19 |

**The mechanism.** Baseline seed 42 failed because `fine_grained` (the reward that *lives*
in the precise-hold zone) earned only 0.28/5 — the policy **barely reached the precise
zone**. Adding the hold reward pushed seed 42's `fine_grained` from 0.28 → **3.46** and
`object_goal_tracking` from 8.55 → **13.37**, making its reward profile **essentially
identical to the good basin (seed 123)**.

> So the hold reward did not act alone. It was a **bridge that walked the policy into the
> precise-hold zone and *opened* the fine-grained reward that was already there** — turning
> the bad-basin seed 42 into a good-basin profile.

Result: seed 42 goes 53% → 100%, drift 39 mm → **1.9 mm** (effectively gone), min_dist
67 mm → 3.2 mm. **No zone-edge hacking** — min_dist p50 converges to the center (3.2 mm),
not to the r_hold edge (50 mm).

## Finding 3 — two ways to break the reward (E3 / E5)

**E3 — a behavior that isn't rewarded isn't learned.** Removing the transport reward
(`object_goal_tracking`, terms 3 & 4) makes the policy *lift the cube but not move it to
the goal* (success 0.843 → 0.005, cube left 18–23 cm away). The decomposition makes it
literal: `lifting` stays at 13.44 while `goal_tracking` is 0. Even the good-basin seeds
(123/7), at **100% in baseline, fail** — transport was the reward's doing, not seed luck.

![E3 lifts but stops](docs/assets/demo_e3_lifts_but_stops.gif)

*E3: the cube is lifted but never carried to the goal (the RGB triad on the left).*

**E5 — an over-grown penalty backfires.** Scaling the smoothness penalty ×10 makes the
policy *minimize motion to avoid the penalty* rather than solve the task (success 0, arm
frozen). In the decomposition every reward term is ~0 **and even the penalty sum is ~0** —
"move less, lose less" became the optimum. The opposite of the intent (smooth motion); a
textbook reward hacking.

![E5 frozen](docs/assets/demo_e5_frozen.gif)

*E5: the arm barely moves — the cube is left sitting on the table, goal untouched.*

## What I built (and what I reused)

To be precise about authorship: I did **not** write a simulator, a task, or a learning
algorithm. The stage is off-the-shelf and **the IsaacLab source is unmodified**.

| | What |
|---|---|
| **Stage (reused)** | Isaac Lab 2.2.1, `Isaac-Lift-Cube-Franka-v0`, rsl_rl PPO. **IsaacLab source untouched.** |
| **Experiment design** | one-axis controlled variation × seed-paired protocol; success definition & calibration (SPEC §4/§5/§7) |
| **E3 / E5** | existing reward terms turned off / over-scaled via CLI (Hydra override) — **analysis experiments**, source untouched |
| **E7** | the hold reward, **written as code** — isolated in [custom_rewards/](custom_rewards/), IsaacLab unmodified |
| **Eval tool** | [scripts/eval_success.py](scripts/eval_success.py) — object→goal success judging **implemented from scratch** (the built-in metric is EE→goal, which is wrong for this) |

E7 lives entirely inside `RL_isaac/`: the reward function
([custom_rewards/rewards.py](custom_rewards/rewards.py)), a `RewardsCfg` subclass
([custom_rewards/hold_env_cfg.py](custom_rewards/hold_env_cfg.py)), a `gym.register`
([custom_rewards/__init__.py](custom_rewards/__init__.py)), and a thin wrapper that adds
two import lines to the stock `train.py`
([scripts/train_e7.py](scripts/train_e7.py)). Because the hold term changes neither the
observation nor the action space, evaluation reuses the stock `-Play-v0` env and
`eval_success.py` unchanged.

## Methodology — what makes the conclusions trustworthy

- **seed-paired comparison.** baseline vs variant are matched *by training seed*. This is
  the control for the PPO seed variance in Finding 1 — comparing seed means alone would
  bury the effect.
- **separated reward / eval zones.** the hold zone (0.05) is tighter than the success
  threshold (0.08), so the improvement is not tautological with the reward; training seeds
  {42,123,7} and the eval seed {1000} are also separated.
- **metric cross-checking.** the binary `lifted_ever` reads **1.0 even for a fully frozen
  policy (E5)**, because the cube spawns above the lift threshold (0.055 > 0.04) — a spawn
  artifact. So nothing is judged on a binary metric alone; everything is cross-checked
  with continuous metrics (min_dist, drift), reward decomposition, and video.
- **ceiling effect.** the success threshold is loose for the good seeds, so 123/7 sit at
  100% from baseline and success rate alone cannot show the E7 gain — the continuous drift
  metric is what surfaces it.

## Honest limitations

- **The body of the E7 gain is a single seed.** 123/7 are at a sub-cm ceiling from
  baseline, so E7's change there is noise (123 worsens 3.4 mm, 7 improves 0.8 mm). "mean
  0.843 → 1.000" is true, but the real statistical improvement is *rescuing one broken
  seed*, not "every seed better." Three seeds suffice to characterize variance but are a
  small sample.
- **One task, one algorithm, all simulation.** Lift-Cube only, PPO only. Generalization to
  other tasks/robots/algorithms is untested.
- **Hyperparameters unswept.** the E5 multiplier (×10), E7 weight (W=5), and success
  threshold (0.08) were each set to one value from the baseline distribution; no
  sensitivity analysis.

## Design decisions & future work

**Design decisions**
- **PPO first** — Isaac Lab's standard on-policy algorithm, well-suited to thousands of
  parallel envs on the GPU.
- **`Isaac-Lift-Cube-Franka-v0`** as the stage — a real transport task (not a reach), with
  a staged reward that gives clear single-axis terms to vary.
- **Success defined and calibrated by me** — no built-in success rate exists; threshold
  0.08 / hold 10 calibrated to the baseline distribution, then frozen for all experiments.

**Future work**
- **PPO vs SAC** — does an off-policy algorithm reduce the precise-placement variance?
- **High-W hold hacking** — at W=5 there was no zone-edge hacking; a larger weight may
  surface "even a corrective reward backfires when over-weighted." Unexplored.
- **More tasks/robots** to generalize the causal conclusion.
- **sim-to-real / custom-scene transfer / domain randomization** — a separate large problem
  (interface matching, domain gap), explicitly **out of scope** here; the whole project is
  completed inside simulation to prioritize finishing a first RL project.

## Reproduce

```bash
cd <repo>/IsaacLab   # note: isaaclab.sh needs a non-empty TERM, so prefix TERM=xterm

# baseline / E3 / E5 — stock train.py + CLI override (3-seed loops in docs/M2_notes.md)
TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Lift-Cube-Franka-v0 --headless --num_envs 4096 --max_iterations 1500 --seed 42
# E3: env.rewards.object_goal_tracking.weight=0.0 env.rewards.object_goal_tracking_fine_grained.weight=0.0
# E5: env.rewards.action_rate.weight=-1.0 env.curriculum.action_rate.params.weight=-1.0  (joint_vel likewise)

# E7 — custom hold reward (wrapper loads custom_rewards/)
TERM=xterm ./isaaclab.sh -p /home/user/RL_isaac/scripts/train_e7.py \
  --task Isaac-Lift-Cube-Franka-Hold-v0 --headless --num_envs 4096 --max_iterations 1500 --seed 42

# evaluate (identical protocol for every experiment)
TERM=xterm ./isaaclab.sh -p /home/user/RL_isaac/scripts/eval_success.py \
  --task Isaac-Lift-Cube-Franka-Play-v0 --load_run <timestamp> \
  --num_envs 64 --eval_seed 1000 --num_episodes 8 --headless
```

Full run records & run-dir mapping: [docs/M1_notes.md](docs/M1_notes.md) (baseline),
[docs/M2_notes.md](docs/M2_notes.md) (E3/E5/E7); the synthesis is in
[docs/M3_analysis.md](docs/M3_analysis.md).

## Repository layout

```
custom_rewards/rewards.py       # the E7 hold reward, written from scratch (IsaacLab untouched)
custom_rewards/hold_env_cfg.py  # RewardsCfg subclass adding one term + gym task cfg
custom_rewards/__init__.py      # gym.register("Isaac-Lift-Cube-Franka-Hold-v0", ...)
scripts/train_e7.py             # thin wrapper: stock train.py + 2 import lines
scripts/eval_success.py         # object→goal success judging (from scratch) + threshold sweep
docs/SPEC.md                    # full design: task, reward terms, experiment, eval protocol
docs/M1_notes.md                # baseline + success-judging/eval protocol
docs/M2_notes.md                # E3 / E5 / E7 runs, hypotheses, reward hacking
docs/M3_analysis.md             # synthesis: comparison tables, decomposition, seed variance
```

## Stack

Isaac Lab 2.2.1 · Isaac Sim 5.0.0 · PyTorch 2.7.0+cu128 (RTX 4090) · rsl_rl PPO ·
Ubuntu 22.04 · Python 3.11 (Isaac Sim kit python).

## Demos

The GIFs above are single-environment renders of the trained checkpoints (re-rendered at
`--num_envs 1` with a pulled-in camera; the policies are unchanged). All use the same
render seed, so the commanded goal pose is identical across clips — the only thing that
differs is the reward the policy was trained with.

- [`docs/assets/demo_e7_vs_baseline.gif`](docs/assets/demo_e7_vs_baseline.gif) — baseline vs E7 (headline)
- [`docs/assets/demo_e3_lifts_but_stops.gif`](docs/assets/demo_e3_lifts_but_stops.gif) — E3
- [`docs/assets/demo_e5_frozen.gif`](docs/assets/demo_e5_frozen.gif) — E5
