# From Causal-Dynamical Foundations to Robotic World Models

The repository is [MIT-licensed](LICENSE). For the detailed software choices,
PR-sized coding plan, simulation sequence, and Dreamer-style imagination work,
see [WORLD_MODELS_ROBOTICS_PLAN.md](WORLD_MODELS_ROBOTICS_PLAN.md).

## Completed scope

The original causal-dynamical curriculum has 13 notebooks covering dynamics, causal
graphs / inference, SSMs, planning, toy world models, and meta-learning. The independent
math portfolio now has all 17 planned notebooks across Modules 01–04:

- Linear algebra: vector spaces, fundamental subspaces, eigenvalues, SVD.
- Least squares: projection geometry, normal equations / QR, pseudoinverse, ridge.
- Optimization: gradient descent / heavy-ball, Newton, Gauss–Newton, LM, dogleg.
- Constraints: Lagrange multipliers, duality, KKT / small active-set QPs, hard / soft SVM.

Each new notebook follows derive → implement → verify → visualize → apply. Its
assertions include independent numerical references and the relevant defining
identities. The applications introduce system identification, inverse kinematics,
range localization, actuator calibration, policy-update bounds, and command allocation.
These examples are not yet a connected robot agent.

The reliability work also addresses the previously incomplete chaos execution and
the world-model control demonstration:

- Repair escaped docstrings and the Feigenbaum plot's non-raw LaTeX string.
- Support the modern NetworkX d-separation API while retaining older 3.x compatibility.
- Predict reward from current state / action rather than hiding transition cost only
  in the next latent; check one-step accuracy on held-out episodes.
- Give the tiny-grid MPC a goal-visible horizon, exhaustive vectorized candidates,
  predicted-terminal reward masking, and finite-state re-encoding to avoid latent drift.
- Check goal reaching from five starts instead of declaring success from low training loss.
- Add JEPA-inspired variance regularization and representation-spread / next-state-ID
  checks: zero prediction loss alone does not rule out representation collapse.
- Discover and execute all notebooks with fresh kernels, a nonzero failure exit code,
  JSON reports, and headless CI.

Verification is reproducible from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/execute_notebooks.py --report reports/notebook-validation.json
```

The JSON report records what actually ran. Passing execution / numerical assertions
does not certify every research analogy, global convergence, or physical safety.

### Validation snapshot — 2026-11-19

The full suite passes **30/30 notebooks** on Python 3.12.10. In the fixed toy grid,
the world model achieves 100% one-step next-state accuracy on held-out episodes;
MPC reaches the goal from all five evaluated starts (return **0.95** from the main
start). The JEPA-inspired state-ID probe reaches 100% with nonzero embedding spread.
These are in-distribution toy results, not robotics or unseen-layout benchmarks.

## What still remains

No notebook from the four-module math roadmap is missing. The remaining work is
**integration and empirical research**, not more boxes to mark complete:

1. There is no single agent tying belief / memory, learned dynamics, planning, and
   adaptation together behind reusable train / evaluate interfaces.
2. The current world model is deterministic and fully observed on a tiny one-hot grid.
   It is not a stochastic RSSM or a faithful Dreamer / MuZero implementation. Its MPC
   uses known terminal-observation semantics and task-specific state re-encoding.
3. JEPA is a small action-conditioned embedding experiment, not a visual / video
   representation learner or a faithful V-JEPA reproduction.
4. Results need multi-seed evaluation, trajectory-level splits, unseen dynamics,
   uncertainty calibration, and control baselines. Five start states on one fixed
   layout are not an out-of-distribution generalization result.
5. MAML currently adapts sine-wave regressors, not robot dynamics or a control policy.
6. There is no robot simulator, rigid-body / sensor pipeline, hardware interface,
   collision monitor, or independently enforced real-world safety layer.
7. Some older LaTeX Python strings still emit non-failing escape-sequence warnings;
   cleaning these is minor future hardening, not missing mathematical coverage.

For learner onboarding and outreach, [START_HERE.md](START_HERE.md) now provides
all 30 notebook / Colab links, [CONTRIBUTING.md](CONTRIBUTING.md) explains how to
help, and [OUTREACH.md](OUTREACH.md) has a measured launch plan. Collecting feedback
from actual beginners and shipping small, reproducible lessons are the next
community priorities.

The public front door is now the browser campaign [Agent Loop](explore/index.html)
([INTERACTIVE_LEARNING.md](INTERACTIVE_LEARNING.md)). The **next notebooks to
write** (optional Jupyter labs, then Phase 9 pendulum / arm / true-model MPC) are
specified in [NEXT_NOTEBOOKS.md](NEXT_NOTEBOOKS.md). That notebook batch is
planned, not implemented. It does not replace Phases 10–17 below.

## Expansion milestones — planned, not implemented

Keep development simulation-first and CPU-friendly until a measured bottleneck needs
a GPU. Do not start by adding ROS, a full video model, and a robot at the same time.

| Phase | Deliverable | Acceptance criteria |
|-------|-------------|---------------------|
| 9 — Robotics / control foundations | SO(3)/SE(3) transformations; planar-arm forward kinematics, Jacobian, IK; pendulum / two-link dynamics; PID and LQR baselines | Finite-difference Jacobian checks, integration / equilibrium tests, reproducible bounded-action rollouts |
| 10 — Belief under noisy sensing | Kalman / EKF and one nonlinear alternative; sensor noise, occlusion, delayed measurements | State-estimation RMSE and uncertainty coverage across noise levels; compare full-state and belief-state control |
| 11 — Continuous learned simulators | Action-conditioned dynamics, reward, and learned termination; deterministic baseline, ensemble uncertainty, then stochastic RSSM | Episode-level train/validation/test splits; one-step and long-horizon errors; calibration on held-out dynamics |
| 12 — Continuous imagination control | CEM-based MPC with action bounds and an uncertainty penalty / fallback | Compare random, PID/LQR, true-model MPC, and learned-model MPC; report return, success, violations, and latency over multiple seeds |
| 13 — Causal shifts / fast adaptation | Change mass, friction, delay, or actuator gain; adapt a world model / controller rather than a sine regressor | Adaptation curves against scratch, joint-training, and non-adaptive baselines; held-out parameter combinations; separate correlation from identified intervention effects |
| 14 — Integrated simulated robot | A Gymnasium-compatible two-link reaching environment, optionally MuJoCo; encode → infer belief → imagine → plan → act → adapt | Reproducible benchmark configuration; unseen targets / dynamics; noisy observations; ablations for memory, planning, uncertainty, and adaptation |

### Recommended first experiment

Start with **continuous pendulum control**, then move to a **two-link reaching robot**.

1. Implement / select a small simulator with explicit state, torque input, time step,
   reset seed, and action limits. Keep physics and observations separate.
2. Establish random and classical-controller baselines before training a neural model.
3. Collect diverse bounded-action trajectories. Split by entire episode, not adjacent
   transition rows, and keep a separate test set of masses / friction values.
4. Train a deterministic next-state model plus an ensemble; evaluate prediction error
   and uncertainty as the rollout horizon grows.
5. Run true-model MPC first, then replace only the model with the learned simulator.
   This isolates planner bugs from model exploitation.
6. Add partial observation / state estimation, then adaptation, one component at a time.

Suggested layout for that future capstone:

```text
robotics_world_models/
  environments/      # simulator adapters and observation models
  belief/            # filters / recurrent latent state
  models/            # dynamics, reward, termination, uncertainty
  planning/          # CEM / MPC and fallback controllers
  adaptation/        # online system identification / meta-learning
  experiments/       # seeded configurations and evaluation entry points
```

This layout is a proposal; these directories do not exist yet. Keep pedagogical
derivations in notebooks, but put reusable agent components in importable modules.
The detailed plan turns this layout into an installable `src/robotics_world_models/`
package; neither layout is implemented yet.

### Evidence required before claiming a research result

- Report distributions across at least ten evaluation seeds, not only a favorable plot.
- Record success / episode return, prediction error by horizon, constraint violations,
  state-estimation error, adaptation sample cost, and planning latency.
- Fix train / validation / test scenarios and tune only on validation data.
- Compare identical action budgets and comparable planning compute across baselines.
- Test unseen dynamics and observation corruptions, not just familiar start positions.
- Include ablations and failure cases; a learned planner exploiting its simulator is
  a failure even when predicted reward is high.

## Hardware is a separate, later gate

ROS 2, cameras, and a real arm can follow the simulated capstone. Require explicit
hardware authorization, calibrated sensing, torque / speed limits, a watchdog,
emergency stop, collision checks, and an independent conservative fallback first.
Keep experimental learned models outside the low-level safety controller. A notebook
QP or learned collision classifier is not a hardware safety certificate.

After the Phase 14 simulated capstone, the detailed plan proposes three optional
extensions: Phase 15 visual / JEPA world models, Phase 16 ROS 2 / Gazebo integration,
and Phase 17 separately authorized hardware work. These are future milestones,
not additional completed curriculum phases.
