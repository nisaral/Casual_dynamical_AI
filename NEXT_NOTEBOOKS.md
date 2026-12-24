# Next notebooks — interactive labs, then control foundations

**Status: planned, not implemented. Do not treat these paths as runnable yet.**

This is the near-term notebook plan. It sits between the finished 30-notebook
curriculum and the later robotics package in
[WORLD_MODELS_ROBOTICS_PLAN.md](WORLD_MODELS_ROBOTICS_PLAN.md). The aim of the
repo stays the same: an agent that **models state, reasons about interventions,
imagines consequences, plans, and adapts**. The next work is to let more people
reach that idea in a sitting, then start Phase 9 with inspectable continuous
dynamics.

## Why this batch, not a robotics stack

Phases 0–8 and the 17 math notebooks are educationally complete. The research
roadmap still wants a pendulum, Kalman filters, learned simulators, and a
two-link arm. Those later pieces need a package, Gymnasium, and evaluation
harnesses. Jumping there now would raise the barrier just as outreach asks for
smaller lessons.

The current series is also hard to enter:

- Core theory notebooks are dense walls of markdown with **4–6 code cells**.
  `Belief_Architecture.ipynb` is two huge markdown cells and two code cells.
- There are **no sliders, parameter panels, or predict-then-rerun labs**.
  “Interactive” today means “open Colab and edit a constant.”
- Exercises live as end-of-file homework, not cells you can fail and fix.
- Paths such as `Calculus & Dynamics/` and `fratals.ipynb` are awkward for
  Colab, Windows, and first-time clones.
- The visual hook (toy-grid MPC) sits behind PyTorch and several prior phases.

So the next few notebooks do two jobs at once:

1. **Access:** the browser campaign in [`explore/`](explore/index.html) (see
   [INTERACTIVE_LEARNING.md](INTERACTIVE_LEARNING.md)). Wave A Jupyter labs are
   optional companions, not the public front door.
2. **Progress:** Phase 9 control math as notebooks, still CPU / NumPy first,
   before `src/robotics_world_models/` exists.

Gymnasium, MuJoCo, ROS, pixels, and hardware stay on the later plan.

## Design rules for every new notebook

Keep the existing loop: **derive → implement → verify → visualize → apply**.
Add a sixth beat that the older notebooks only hint at: **predict, change one
thing, see the geometry move**.

| Rule | Why |
|------|-----|
| 15–40 minutes, one idea | People finish a lab; they do not finish a 30k-character theory dump in one sitting |
| ASCII paths, no spaces | `labs/` and `Robotics_and_Control/` stay easy on Windows, GitHub, and Colab |
| Saved default figure | GitHub preview and CI still show the story when widgets are off |
| Widgets optional | `ipywidgets` in Jupyter / Colab; headless CI runs the default parameter set |
| Runnable checks | Exercises are code cells with assertions, plus a short “what you should see” note |
| One “poke this” cell | Highlighted constants or sliders; the learner predicts before rerunning |
| Figure alt text | Markdown under each plot: what the axes are and what a change should do |
| Colab first cell | Optional `%pip` for numpy / scipy / matplotlib / ipywidgets; CPU only |
| Honest scope line | Each notebook says what it is not (not DreamerV3, not a robot, not a safety controller) |
| Builder script | Generate from `scripts/`, same as math / MCTS / world-model notebooks |

### Interactivity without breaking CI

GitHub Actions already executes every `*.ipynb` headlessly with
`MPLBACKEND=module://matplotlib_inline.backend_inline`. Widgets must not be
required for that path.

Pattern for lab notebooks:

```python
import os
INTERACTIVE = os.environ.get("CD_AI_INTERACTIVE", "").lower() in {"1", "true", "yes"}
try:
    from ipywidgets import interact
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False

def show(r=0.0, x0=0.2):
    ...  # always draws and saves the default PNG

show()  # CI / GitHub stored output
if INTERACTIVE and HAS_WIDGETS:
    interact(show, r=(-1.0, 1.0), x0=(-1.5, 1.5))
```

Do not add `ipywidgets` to the required `requirements.txt` until a lab actually
needs it at import time. Prefer an extras line later (`pip install ipywidgets`)
documented in the lab’s first cell. Matplotlib parameter cells are enough if
widgets prove flaky on Colab.

### Shared lab skeleton

Every new notebook opens with:

1. Title, time estimate, one-sentence learning goal.
2. Prerequisites (three bullets, each linking an existing notebook).
3. “You will change X. Predict Y before you rerun.”
4. A tiny derivation (not a textbook chapter).
5. Implementation you can read in one screen.
6. Numerical check against a closed form or finite difference.
7. The playground figure.
8. AI / world-model bridge in five lines.
9. Two runnable exercises and one stretch exercise.

Target size: **about 12–18 cells, 6–10 of them code**, closer to the math
portfolio than to `Belief_Architecture.ipynb`.

## The next six notebooks

Ship in this order. Each row is one PR-sized notebook plus its builder.

### Wave A — front door (accessibility)

These do not add new theory. They re-stage ideas the repo already proves, in a
form a study group can finish.

| # | Path | Time | What the learner pokes | Why it exists |
|---|------|------|------------------------|---------------|
| A0 | *replaced* | — | Play [Agent Loop](explore/index.html) | The 15-minute tour is the seven-room page, not a fourth notebook |
| A1 | `labs/01_stability_playground.ipynb` | 20 min | Parameter `r` and start `x0` on $\dot x = r + x - x^3$ | Makes “memory = attractor” visible. Companion to Flows / Bifurcations |
| A2 | `labs/02_see_vs_do.ipynb` | 25 min | Toggle **observe sprinkler** vs **do(sprinkler)** | The causal-parrot demo as a lab. Companion to Inference & Causality |

**A0 content (the tour).** Four small panels, each with a default stored PNG:

1. 1D flow arrows + two trajectories (stable memory).
2. Sprinkler numbers: $P(\text{rain}\mid\text{on})$ vs $P(\text{rain}\mid\mathrm{do}(\text{on}))$.
3. Tiny trap-grid: greedy vs a few MCTS simulations.
4. Frozen toy-grid MPC path from the existing world-model figure, plus one sentence that this is in-distribution, not a robot.

End with the four START_HERE routes. No PyTorch training in A0.

**A1 checks.** Saddle-node appearance of two stables as `r` crosses a threshold;
finite-difference $f'(x^*)$ matches the slope drawn on the plot; a start on the
wrong side of the unstable point goes to the other well.

**A2 checks.** Observing the sprinkler lowers $P(\text{rain})$ (explaining away).
`do(sprinkler)` leaves $P(\text{rain})$ at the base rate and raises $P(\text{wet})$.
A one-line table the learner fills by prediction, then a cell that asserts the
signs.

### Wave B — Phase 9, notebook-first (progress)

These start the control foundations in ROADMAP Phase 9 **without** installing
Gymnasium. Physics is a few lines of NumPy / SciPy integration. That keeps CI
inside the 30-minute workflow budget and lets Colab users run on CPU.

| # | Path | Time | What the learner pokes | Why it exists |
|---|------|------|------------------------|---------------|
| B1 | `Robotics_and_Control/01_pendulum_dynamics.ipynb` | 35 min | Mass, damping, torque pulse, start angle | Turns Strogatz flows into a plant. Swing-up vs upright are different tasks |
| B2 | `Robotics_and_Control/02_planar_arm.ipynb` | 35 min | Joint angles and a target $(x,y)$ | FK, analytic Jacobian, damped IK. Uses the pseudoinverse notebook for real |
| B3 | `Robotics_and_Control/03_true_model_mpc.ipynb` | 40 min | Horizon, action bound, start state | CEM / shooting on **true** pendulum dynamics. Oracle planner before any learned model |

**B1 — pendulum as a flow.**

- State $(\theta,\omega)$, torque $u$ with explicit bounds, Euler or RK2 with a
  checked step size.
- Phase portrait, energy, and hanging / upright equilibria.
- PD on the upright linearization (small-angle). Energy-shaping or a torque
  pulse for swing-up. Do not score PD on random swing-up starts.
- Checks: finite-difference Jacobian at equilibria; energy is nearly conserved
  when damping and torque are zero; actions clip to bounds.
- Bridge: this $f(x,u)$ is the thing a world model must learn later.

**B2 — planar 2R arm.**

- Forward kinematics, analytic Jacobian, damped least-squares IK.
- Interactive: sliders for $\theta_1,\theta_2$ and a target; overlay reachable
  workspace.
- Checks: finite-difference Jacobian; FK(IK(x)) lands near reachable targets;
  damping keeps the singular configuration from exploding.
- Bridge: same geometry as the math `pseudoinverse.ipynb` robot-arm application,
  now as a playground with a workspace plot.

**B3 — true-model MPC.**

- Vectorized CEM (or random shooting) that **copies** the pendulum, never
  mutates the live state while searching.
- Compare random torque, PD stabilize, and true-model MPC on the same start
  set and action bounds.
- Checks: planner actions stay in bounds; live env is unchanged during
  candidate rollouts; a short-horizon report of return / success / violations.
- Honest line: this is oracle dynamics, not a learned world model. Learned MPC
  is Phase 12 in the robotics plan.

Skip Kalman / EKF, ensembles, RSSM, MuJoCo, and MAML-on-robots in this batch.
Those are Phases 10–13.

## Suggested learning path after this batch

```
A0 tour
  ├─ new to math     → vector spaces (existing)
  ├─ likes pictures  → A1 stability → Flows on the Line
  ├─ likes causality → A2 see vs do → Belief / Inference
  └─ likes agents    → MCTS → toy world models → B1 pendulum → B2 arm → B3 MPC
```

Update [START_HERE.md](START_HERE.md) only when A0 exists, and make A0 the
“first session” for people who want the idea before the proofs.

## What we will not do in this batch

- Rewrite or split the existing 30 notebooks.
- Rename `Calculus & Dynamics/` or `fratals.ipynb` (breaking links; later cleanup).
- Add Gymnasium / MuJoCo / ROS to `requirements.txt`.
- Create empty `src/robotics_world_models/` files.
- Claim OOD robotics results from a NumPy pendulum.
- Put widget-only cells in CI-critical notebooks.

Later, optional hardening (not these six): Binder badge, path renames with
redirects, splitting Belief Architecture, `ipywidgets` extra in requirements.

## Implementation order (still uncommitted)

1. Shared lab helpers in `scripts/` (markdown header, poke-cell comment, save-PNG
   helper, optional-widget wrapper, compile-check like `math_notebook_builder.py`).
2. **A0 tour** — smallest useful public artifact; use it as the outreach link.
3. **A1** then **A2** — prove the playground pattern on known math.
4. **B1 pendulum** — first new scientific notebook.
5. **B2 arm** — reuses math-portfolio IK ideas.
6. **B3 true-model MPC** — last notebook before the robotics *package* (PR 1 in
   WORLD_MODELS_ROBOTICS_PLAN).

After B3, resume the engineering plan: installable pendulum adapter, random
baseline, evaluator, pytest. Notebooks stay the lessons; the package becomes
the reusable agent.

### Docs to touch when the notebooks actually exist

- [START_HERE.md](START_HERE.md): add a Labs section and Colab links; consider
  A0 as the first session.
- [LEARNING_GUIDE.md](LEARNING_GUIDE.md): short “what / why / verify” rows for
  A0–A2 and B1–B3.
- [Readme.md](Readme.md): badge count, structure tree, “pick your path” row for
  the tour.
- [ROADMAP.md](ROADMAP.md): mark Wave B as the start of Phase 9 (educational),
  still not the integrated agent.
- [OUTREACH.md](OUTREACH.md): point the short post at A0 or A2, not the whole
  30-notebook index.

## Acceptance for a notebook to count as done

- Builder in `scripts/` regenerates it.
- Fresh-kernel run via `python scripts/execute_notebooks.py path --no-write`
  passes on Python 3.12 with the current requirements.
- Default figures saved next to the notebook.
- At least one independent numerical check (finite difference, closed form, or
  env-isolation assert).
- A learner can change one named parameter and see a labeled plot respond.
- Scope sentence present; no Dreamer / robot / safety overclaim.

## Open choices (decide at implementation, not here)

- Matplotlib sliders vs optional `ipywidgets`. Default to matplotlib + a
  highlighted parameter cell if Colab widgets are unreliable.
- Whether A0 loads the existing `WM_C_mpc_path.png` or recomputes a 10-line
  greedy/MPC cartoon so the tour has zero PyTorch.
- Whether B3 lives under `Robotics_and_Control/` or `Reasoning_and_Planning/`
  (recommend Robotics, because the plant is the pendulum).
