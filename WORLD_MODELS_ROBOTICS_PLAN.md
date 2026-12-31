# World Models, Robotics, and Imagination — Engineering Plan

**Planning snapshot: 2026-11-19.** The repository has 30 working educational
notebooks and an [MIT license](LICENSE). The package, simulators, robot interfaces,
and additional notebooks described below are **planned, not implemented**. This
document adds a delivery plan; it does not install a robotics stack or run a robot.

## The direction

Build an inspectable agent that can **observe → infer state → imagine consequences
→ plan → act → adapt**. Keep the mathematical explanations in notebooks and put
reusable software behind tested Python interfaces.

Here, **"dreams" means Dreamer-style latent imagination**: use a learned model to
simulate action-conditioned futures and eventually train a policy inside those
imagined trajectories. It does not mean that a good-looking generated video proves
physical understanding or that a model is safe to connect to motors.

The longer-term ambition is a simulated arm that reaches, handles noisy sensing,
adapts to changed dynamics, and later learns from images. Start with a pendulum;
do not begin with a humanoid, a video foundation model, and ROS all at once.

## Three releases before the bigger stack

| Release | Working software to deliver | Learning artifact |
|---------|-----------------------------|-------------------|
| **R1 — Control laboratory** | Installable package, seeded pendulum adapter, classical controllers, true-model MPC, short tests, evaluation CLI | Kinematics / control notebooks and an honest baseline report |
| **R2 — Learned simulator** | Episode replay, noisy-state estimation, learned dynamics ensemble, uncertainty-aware MPC | Prediction-versus-control plots, held-out dynamics evaluation, model-exploitation examples |
| **R3 — Simulated robot and imagination** | Two-link MuJoCo adapter, integrated agent, adaptation experiments; RSSM / Dreamer-style policy extension after the model passes checks | Reaching demo, adaptation curves, imagined-versus-real rollout comparison, ablations |

R1 is the immediate implementation target. Visual models, ROS integration, and
hardware follow separate gates. A negative learned-model result is still a useful
release if it is reproducible and clearly explained.

## Software choices

The current host is Windows / PowerShell. GPU availability has not been checked.
The first two releases must have small CPU configurations and work without ROS.

| Layer | First choice | Why / when |
|-------|--------------|------------|
| Numerical foundations | Existing NumPy, SciPy, Matplotlib | Reuse the math portfolio and verify algorithms against independent references |
| Learned models | Existing PyTorch | Small state-based networks first; no new deep-learning framework needed |
| Environment API | Gymnasium | Standard reset / step, observation spaces, action limits, and episode semantics |
| First simulator | `Pendulum-v1` plus explicit observation / dynamics wrappers | Continuous torque control with a small, inspectable state |
| Arm physics | Official `mujoco` Python bindings and Gymnasium `Reacher-v5` | Two-link reaching before contact-rich manipulation; start headlessly |
| Package / configuration | `pyproject.toml`, dataclasses, JSON configs | Separate executable software from notebook generation without a large configuration framework |
| Software verification | pytest once the new package exists; existing notebook executor retained | Fast numerical / interface tests plus the existing 30-notebook validation |
| Reports | JSON / CSV, Matplotlib, optional TensorBoard later | Local, reviewable results without requiring a hosted service |
| Robot middleware, later | ROS 2, `rclpy`, `tf2`, `rosbag2`, `ros2_control` | Sensor / actuator integration, frames, recording, and independent low-level control |
| ROS simulation, later | Matched ROS 2 / Gazebo / Ubuntu versions | Test interfaces in simulation before considering hardware |
| GPU-scale simulation, optional | Isaac Sim / Isaac Lab | Only after a measured need and hardware / version compatibility checks |

Keep Gymnasium / MuJoCo in optional simulation dependencies rather than adding
ROS, JAX, and Isaac to the existing notebook requirements. Pin experiment versions
after Windows / Linux smoke tests, and record them in every run manifest. Rendering
has separate graphics requirements even when the physics / learning runs on CPU.

Do not use the older `mujoco-py` path for the new simulator adapter. The upstream
DreamerV3 reference uses JAX; evaluate it in its own pinned environment if needed,
not by mixing its dependencies into the PyTorch learning curriculum. A small
independent PyTorch implementation is **Dreamer-inspired**, not a faithful
reproduction merely because it contains an RSSM and actor-critic.

## Proposed agent architecture

```mermaid
flowchart LR
    Observation["Observation / sensor packet"] --> Belief["Filter or RSSM posterior"]
    Belief --> Model["Dynamics, reward, continuation"]
    Model --> Imagination["Action-conditioned imagined rollouts"]
    Imagination --> Decision["CEM MPC or trained actor"]
    Decision --> Guard["Bounds, freshness checks, fallback"]
    Guard --> Simulator["Gymnasium / MuJoCo"]
    Simulator --> Observation
    Simulator --> Replay["Episode replay"]
    Replay --> Model
    Replay --> Belief
    Decision -->|candidate actions| Model
```

The guard in this diagram is a simulation-side check, not a certified hardware
safety controller. Hardware needs a separate, independently enforced safety path.

### Contracts before architectures

- **Environment:** `reset(seed=...)` and `step(action)` return observations, reward,
  `terminated`, `truncated`, and diagnostic information. Time limits are not learned
  task failure; value bootstrapping and continuation targets must distinguish them.
- **Observation:** define field shapes, dtypes, sensor masks, timestamps, units, and
  coordinate frames. Start with proprioception; add images later. Hidden mass or
  friction belongs to evaluator diagnostics, not the learned controller's inputs.
- **Actions:** define physical units and bounds. If the planner uses normalized
  actions, test its conversion to torque / force. Log clipping and constraint events.
- **Model:** one-step prediction and batched multi-step rollout share reward and
  continuation semantics. Any oracle access exists only in the true-model baseline.
- **Agent:** reset recurrent state per episode, assimilate each new observation,
  choose one bounded action, and log why it fell back. Do not continue controlling
  solely from its own imagined state while ignoring new observations.
- **Replay / evaluation:** preserve whole episodes, seeds, scenario IDs, and terminal
  flags. Freeze normalization statistics on training data. Keep test scenarios out
  of training, model selection, and adaptation tuning.

### Proposed repository layout

```text
pyproject.toml
src/robotics_world_models/
    contracts.py
    config.py
    environments/
        pendulum.py
        reacher_mujoco.py
        observations.py
    controllers/
        pid.py
        lqr.py
    belief/
        kalman.py
        ekf.py
    data/
        replay.py
        collect.py
    models/
        delta.py
        ensemble.py
        rssm.py
        jepa.py
    planning/
        cem.py
        imagination.py
    agents/
        mpc.py
        dreamer.py
    adaptation/
        system_identification.py
        context.py
    experiments/
        train.py
        evaluate.py
configs/
tests/
Robotics_and_Control/
robotics/ros2_ws/src/world_model_bridge/
artifacts/
reports/
```

These are future paths, not runnable entry points today. Introduce modules as their
milestones require them, rather than creating empty files for every future idea.
Keep large replay files, videos, and checkpoints out of Git; commit small configs,
result summaries, and selected figures. Do not refactor all 30 notebooks at once.

## Milestones and acceptance gates

Phases 9–14 refine [the existing roadmap](ROADMAP.md). Phases 15–17 extend it.

| Phase | Build / code | Simulation / evaluation gate |
|-------|--------------|------------------------------|
| **9 — Control foundations** | SO(3)/SE(3), planar-arm forward kinematics, analytic Jacobian, damped IK, pendulum dynamics, PID / LQR, bounded true-model CEM | Finite-difference Jacobians; integration / equilibrium checks; seeded rollouts; every action inside bounds |
| **10 — Noisy belief** | Linear Kalman sanity case, pendulum EKF, observation masks / delays; nonlinear alternative only if needed | Estimation RMSE, covariance coverage / PSD checks, dropout recovery, full-state versus belief-state control |
| **11 — Learned simulators** | Delta-state / reward / continuation heads, episode replay, ensemble, then recurrent stochastic state | Held-out episode prediction error by horizon; uncertainty calibration; no test-parameter or future-observation leakage |
| **12 — Imagination control** | Vectorized CEM learned-model MPC, uncertainty penalty, fallback; optional RSSM actor-critic after MPC works | Random / classical / true-model / learned-model comparisons; real return versus imagined return; action bounds, latency, failures |
| **13 — Shifts and adaptation** | Change mass, friction, gain, or delay; system identification / context adaptation before MAML | Fixed adaptation budget; unseen parameter combinations; non-adaptive, joint-training, and scratch baselines |
| **14 — Integrated simulated arm** | MuJoCo Reacher adapter, common agent loop, two-link state / belief control; contact tasks only afterward | Unseen targets, noisy sensors, changed dynamics; reproducible reaching metric; memory / uncertainty / adaptation ablations |
| **15 — Visual world models** | Small image encoder / decoder, action-conditioned visual RSSM, optional JEPA-inspired branch | No representation collapse; state probes; control performance from images, not just low embedding loss |
| **16 — ROS software integration** | URDF / frames, ROS messages, clock handling, recorder, command gateway, simulator bridge | Simulation-only end-to-end replay; stale-message, disconnect, delayed-sensor, and restart tests |
| **17 — Hardware, separately authorized** | Calibrated sensors / actuation, independently enforced limits, watchdog, stop / fallback path | Explicit hardware authorization and reviewed, low-energy supervised trials; no direct learned motor-command bypass |

### Pendulum first, but compare the right controllers

Gymnasium's pendulum uses a three-value observation (cosine, sine, angular velocity)
and bounded torque. Test angle wrapping and action normalization explicitly.
Use separate tasks for **near-upright stabilization** and **swing-up**. A local LQR
or PD stabilizer is not expected to solve arbitrary swing-up starts; add an
energy-shaping or true-model MPC baseline for that task rather than making an
unfair learned-versus-LQR comparison.

Collect diverse bounded trajectories, not only trajectories from a successful
controller. For mass / friction changes, use a tested configurable dynamics adapter
and record its parameters. Do not claim stock environment randomization that has
not actually been implemented.

## What the Dreamer-style extension must contain

1. **Sequence replay:** correct episode boundaries, initial recurrent state, sensor
   masks, and prediction targets. Test resets and truncated episodes explicitly.
2. **RSSM:** deterministic recurrent state plus stochastic prior / observation
   posterior; reconstruction or representation learning, reward, continuation, and
   an explicit KL treatment. Verify that latent information is actually useful.
3. **Imagined rollouts:** start from posterior states inferred from real experience;
   roll forward with candidate actions and predicted continuation, not privileged
   future simulator states. Compare imagination against held-out real trajectories.
4. **Actor / critic:** train on bounded imagined actions with discount / lambda-return
   semantics tested on small hand-computed cases. Re-evaluate policies in the actual
   simulator; a high predicted reward is not enough.
5. **Failure controls:** detect model exploitation, uncertainty growth, representation
   collapse, and action saturation. Keep the validated classical / MPC baselines.

Do this with state observations before pixels. Do not replace the RSSM with Mamba
just because there is an SSM notebook: a memory backbone swap needs its own accuracy,
compute, and partial-observation ablation.

For a JEPA-inspired visual branch, use action conditioning, a target-network design,
and explicit anti-collapse checks. Compare control and state probes against the
reconstructive model. A JEPA representation alone is not a reward predictor,
calibrated uncertainty model, or planner.

## PR-sized coding sequence

| PR | Focused change | What must work before moving on |
|----|----------------|----------------------------------|
| **1 — Executable baseline** | Package, Pendulum adapter, bounded random policy, evaluator, JSON report, fast contract tests | One documented headless command reproduces a seeded rollout; no neural training needed |
| **2 — Control / kinematics lessons** | Planar-arm notebook, Jacobian / IK checks, pendulum stabilization / swing-up baselines | Independent numerical checks and comparable scenario / action budgets. Pedagogical notebook slice: [NEXT_NOTEBOOKS.md](NEXT_NOTEBOOKS.md) Wave B |
| **3 — Oracle MPC** | CEM planner using a pure, batched true dynamics model | No mutation of the live environment during candidate search; correct reward / horizon logic |
| **4 — Sensing and belief** | Noise / delay / dropout wrappers, Kalman / EKF state estimation | Angular residual, mask, reset, and covariance tests; belief-control report |
| **5 — Data and learned model** | Episode collector, split manifest, normalization, delta model, ensemble, checkpoint / evaluation | Held-out one-step / multi-step report and calibration plots, not just training loss |
| **6 — Learned MPC** | Replace only oracle rollout with learned rollout; uncertainty penalty / fallback | Real simulator outcomes compared to oracle MPC with equivalent planning budgets |
| **7 — Latent dreams** | RSSM sequence training and optional imagined actor-critic | Noncollapsed state, hand-checked return targets, policy evaluation in the real simulator |
| **8 — Adaptation** | Controlled dynamics shifts, identification / context updates; MAML optional | Same adaptation samples / compute across baselines; untouched held-out combinations |
| **9 — Arm capstone** | MuJoCo Reacher adapter and integrated agent | Existing model / planner interfaces still work; state-based reaching benchmark and ablations |
| **10 — Pixels** | Visual RSSM / optional JEPA branch on the validated arm task | Image-based control metrics and collapse / leakage checks |
| **11 — ROS bridge** | Separate ROS workspace, simulator I/O, frame / clock / recording support | Fault-tested simulation bridge without hardware actuation |

PRs 7–9 can be staged independently after learned MPC is validated; do not make a
basic two-link simulator demo wait for a large visual policy model. Hardware is a
separate proposal after these releases, not an automatic next PR.

### Immediate definition of done: PR 1

- Add only the package / simulation dependencies needed for the baseline; preserve
  existing notebook requirements and execution tooling.
- Specify pendulum observation / action units, reset seeds, time step, and episode
  semantics in one configuration and a small adapter.
- Implement a bounded random baseline and an evaluator with explicit reset / step
  limits, returning a structured report with seed, config, versions, and episode data.
- Test repeatable resets, action shape / bounds, terminal versus time-limit handling,
  and evaluator isolation between episodes. No trained quality claims yet.
- Document an actually implemented command, save one small baseline plot, and add
  short package tests alongside—not instead of—the current notebook CI.

## Experiments, compute, and honest results

- **Splits:** train / validation / test by whole trajectory and scenario. Freeze test
  seeds and parameter combinations before tuning. Treat adaptation examples as a
  separate, explicitly budgeted support set.
- **Metrics:** real return, reaching / stabilization success under a predefined
  tolerance, state-estimation error, prediction error at several horizons,
  uncertainty coverage, constraint events, fallback rate, and planning latency.
- **Comparisons:** random, appropriate classical control, oracle MPC, learned MPC,
  and later the imagined policy. Match environment steps, action limits, and account
  for planner / training compute; do not compare unequal horizons without saying so.
- **Research runs:** target at least five independent training seeds and twenty
  evaluation episodes per held-out scenario per trained model. Also meet the
  roadmap's minimum ten evaluation seeds; report variation across training runs,
  not just many episodes from one checkpoint. Reduce claims if compute only supports
  a smaller preliminary experiment.
- **CI:** numerical / contract tests plus a one-seed, tightly bounded smoke run.
  Training a tiny model for a few steps tests the pipeline, not learning quality.
  Keep long training, video recording, and multi-seed benchmarks opt-in.
- **Hardware / compute:** start CPU-first and measure wall time / memory. Profile
  batch rollouts before moving to a GPU. Isaac's current requirements include
  substantial RTX / RAM / VRAM needs; use its compatibility checker before choosing
  it. Do not install it merely because it makes more impressive screenshots.

Each release should include one worked notebook, one reproducible command, one
small visual demo, and one results / limitations report. Link these from
[START_HERE.md](START_HERE.md) and use [OUTREACH.md](OUTREACH.md) to invite learners to
try a specific lesson, not an unverified promise of a robot brain.

## ROS, simulation, and the eventual physical robot

For the first ROS integration, a conservative matched stack is **Ubuntu 24.04 +
ROS 2 Jazzy + Gazebo Harmonic**. It is the supported previous LTS combination,
not the newest one. Current Gazebo guidance also lists **Ubuntu 26.04 + ROS 2
Lyrical + Gazebo Jetty**. Recheck compatibility at implementation time; do not mix
ROS / Gazebo releases independently. Keep this Ubuntu workspace separate from the
Windows notebook environment. A Linux VM is an option; use WSL2 only after checking
graphics, clocks, network discovery, and simulator behavior for this setup.

The ROS bridge needs joint / image messages, explicit frames, simulated time,
recorded sensor / command streams, and a checked command gateway. Test sensor
dropouts, stale timestamps, process crashes, and controller restarts in simulation.
ROS is middleware, not a learned world model; Gazebo is the integration simulator,
not proof that a policy will transfer to hardware.

Before any physical trial, require explicit authorization for the named robot,
calibration, a conservative independent controller, enforced speed / torque limits,
a watchdog, emergency stop, and collision / workspace checks. Start supervised and
low-energy. Keep learned planning outside the low-level safety loop. Neither WSL2,
a notebook QP, nor a learned collision score is a real-time safety guarantee.

## Reference software and background

Official tooling references checked while planning on 2026-11-19; versions and
hardware requirements should be rechecked when implementing each milestone.

- [Gymnasium environment API](https://gymnasium.farama.org/api/env/),
  [Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/),
  [Reacher](https://gymnasium.farama.org/environments/mujoco/reacher/), and
  [time-limit handling](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
- [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/stable/python.html).
- [DreamerV3 project](https://danijar.com/project/dreamerv3/) and
  [upstream JAX reference implementation](https://github.com/danijar/dreamerv3).
- [JEPA background](https://openreview.net/forum?id=BZ5a1r-kVsf).
- [ROS 2 Jazzy installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
  and [ROS / Gazebo compatibility guidance](https://gazebosim.org/docs/harmonic/ros_installation/).
- [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
  and [Isaac Lab](https://github.com/isaac-sim/IsaacLab), optional rather than baseline dependencies.

MIT covers this repository's material. Third-party software, models, datasets,
papers, and robot assets retain their own licenses and attribution requirements.
