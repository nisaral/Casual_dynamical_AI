# Agent Loop — one interactive way through the whole curriculum

**Status: v0 prototype lives in [`explore/`](explore/index.html). Open that file
in a browser (double-click, or any static server). No Python, GPU, or Colab
required. This is a teaching toy, not a robot or a Dreamer reproduction.**

Notebooks stay the place you **derive, implement, and verify**. They are a bad
first contact: thirty files, long markdown, “edit a constant and rerun.” People
understand this material when they can **poke a world, predict, and be wrong in
public**, then open the matching notebook for the proof.

## The product

One campaign. One screen chrome. Seven rooms. The same agent loop the README
already states:

**World → Infer → Intervene → Remember → Plan → Imagine → Adapt**

You play as a small agent. Each room lights one verb. The math portfolio is a
side workshop (linked, not gamified). After a room, one notebook is the
“open the hood” link.

```
explore/index.html     ← front door for humans
notebooks              ← proofs, numerics, CI
robotics package       ← later, WORLD_MODELS_ROBOTICS_PLAN.md
```

## Why a game-shaped loop beats more notebooks

| Job | Vehicle |
|-----|---------|
| Feel the idea in five minutes | Agent Loop room |
| Derive and check the identity | Existing notebook |
| Reuse code in a planner / plant | Later Python package |

A Streamlit dashboard would reuse NumPy, but it needs a running server and a
host. A GitHub Pages page (plain HTML / CSS / JS) opens from the repo, on a
phone, with no install. That matches “accessible to more.”

The loop is a **campaign**, not seven mini-apps: progress is saved in
`localStorage`, the header always shows the same verbs, and later rooms reuse
the earlier worlds (the 1D well returns when the world shifts; the trap grid
returns when the model is wrong).

## Room map (all pillars, one save file)

Chapters light up the agent strip at the top when every room in that chapter is done.

| Room | Chapter | Play | Notebook after |
|------|---------|------|----------------|
| Stay | World | 1D potential well; stability = memory | Flows on the Line |
| Split | World | Bifurcation diagram; wells appear/die | Bifurcations |
| Spiral | World | 2×2 linear systems: sink, saddle, spiral, source | Linear Systems |
| Basin | World | Two attractors and a separatrix | Phase Plane |
| Rhythm | World | Van der Pol limit cycle | Limit Cycles |
| Chaos | World | Logistic cobweb + Lorenz | Discrete maps / fractals |
| Believe | Cause | Bayes bar after wet/dry grass | Belief Architecture |
| Paths | Cause | Chain / fork / collider d-separation | Belief Architecture |
| Intervene | Cause | Observe sprinkler vs do(sprinkler) | Inference & Causality |
| Remember | Memory | Leaky SSM half-life | S4 / Mamba / HiPPO |
| Select | Memory | Write spikes, ignore noise (Mamba gate) | S4 / Mamba / HiPPO |
| Think | Act | Trap grid + UCT at 50 and 400 sims | MCTS |
| Dream | Act | Plan in a lying model, patch it | World Models |
| Horizon | Act | One-step vs long-horizon model error | World Models |
| Embed | Act | JEPA-style collapse vs variance penalty | World Models |
| Shift | Adapt | Pendulum mass jump, retune PD | MAML |
| Span | Math | Drag vectors; rank 1 collapse | Vector spaces |
| Descend | Math | GD step size as a dynamical system | Gradient descent |
| Rank-k | Math | SVD sketch of a picture (LoRA intuition) | SVD from scratch |

Math workshop rooms (Span, Descend, Rank-k) are optional geometry for the
portfolio. They do not replace the 17 math notebooks.

## Play pattern in every room

1. **Hook** — one sentence, second person.
2. **Play** — one control, immediate geometry.
3. **Predict** — a two-choice question before the reveal, where it matters
   (especially Intervene and Dream).
4. **Reveal** — what the numbers did, in plain language.
5. **Hood** — one notebook link.

Win condition is *understanding*, not a high score: a checkmark when you have
seen the qualitative change (two wells, posterior moved, do ≠ see, long vs
short memory, search finds the detour, imagination walks into the trap, shift
breaks the old policy).

## Technical rules

- Static files only in `explore/` so GitHub Pages or `file://` works.
- No build step, no bundler, no tracking.
- Keyboard and on-screen controls (the grid is buttons, not canvas-only).
- Default contrast on paper-in-ink chrome; traps labeled `T`, not color-only.
- Headless notebook CI is untouched; this app is not executed by
  `execute_notebooks.py`.
- Honest footer on every screen: toy worlds, in-distribution, not a robot.

Do not port PyTorch training into the browser for v0. Dream’s “learned model”
is a hand-editable transition table you can break and patch. That is the
pedagogy (model bias). Fitting a net can wait.

## How this sits next to the other plans

- [NEXT_NOTEBOOKS.md](NEXT_NOTEBOOKS.md) Wave A (`labs/00_fifteen_minute_tour`)
  is **replaced as the public front door** by Agent Loop. Keep A1/A2 as optional
  notebook playgrounds for people who want sliders inside Jupyter.
- Wave B (pendulum, planar arm, true-model MPC) still belongs in notebooks /
  later package code. Room 7 is a taste of shift, not Phase 9 coverage.
- [WORLD_MODELS_ROBOTICS_PLAN.md](WORLD_MODELS_ROBOTICS_PLAN.md) stays the
  software path once someone wants a reusable agent.

## v0 (what is in `explore/` now)

- Hub plus **19 rooms** in six chapters, hash-linked (`#intervene`, `#chaos`, …).
- Agent strip that lights World → Belief → Memory → Imagine → Adapt.
- Missions with checkmarks, insight toasts, `localStorage` progress.
- MCTS on a 5×5 trap grid; lying imagination; compounding-error horizon; JEPA collapse.
- Math workshop: span, gradient-descent dynamics, SVD rank-k.
- Links out to the real notebooks.

## Later, only if v0 gets used

- Host via GitHub Pages (`/explore/`).
- A “study group” mode: pause on the predict question.
- Pendulum plant shared with the Phase 9 notebook (same equations, JS vs NumPy).
- Optional Sound / reduced-motion toggle.
- Do not add accounts, leaderboards, or LLM chat in the loop; they dilute the
  geometry.

## How to open v0

Double-click `explore/index.html`, or from the repo root:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000
```

Then visit `http://127.0.0.1:8000/explore/`.
