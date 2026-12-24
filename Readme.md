# Causal-Dynamical AI

[![Notebook validation](https://github.com/nisaral/Casual_dynamical_AI/actions/workflows/notebooks.yml/badge.svg)](https://github.com/nisaral/Casual_dynamical_AI/actions/workflows/notebooks.yml)
[![30 notebooks](https://img.shields.io/badge/notebooks-30-blue)](START_HERE.md#notebook-index)
[![Python 3.12 tested](https://img.shields.io/badge/Python-3.12%20tested-blue)](START_HERE.md#run-locally)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb)

**Learn the math behind AI that remembers, reasons about interventions, and plans.**
Start in the browser with [Agent Loop](explore/index.html) — one campaign for the
whole curriculum. Then work through 30 executable Python notebooks, from vector
spaces and gradients to causal graphs, state-space models, and small learned world
models.

**Derive → implement → verify → visualize → connect to AI.** Read the saved outputs
on GitHub, or run a notebook in Colab without setting up a local environment.
The full suite runs on CPU; a GPU is not required.

[Start here](START_HERE.md) · [All 30 notebooks](START_HERE.md#notebook-index) ·
[Learning guide](LEARNING_GUIDE.md) · [Next milestones](ROADMAP.md)

## Pick your path

| You want to… | Start with | What comes next |
|--------------|------------|-----------------|
| Feel every idea in one sitting | [Agent Loop](explore/index.html) (browser, no install) | The matching notebook behind each room |
| Learn the math behind ML | [Vector spaces](math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb) | Least squares → optimization → constrained optimization / SVMs |
| Understand dynamics and memory | [Flows on the line](Calculus%20%26%20Dynamics/1D%20flows/Stability%20%26%20Potential/Flows_on_the_Line.ipynb) | Stability → phase planes → chaos → SSMs |
| See an agent plan | [MCTS look-ahead](Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb) | [Learned world models and MPC](World_Models/Dreamer_JEPA_World_Models.ipynb) → adaptation |

The [starter guide](START_HERE.md) includes prerequisites, local setup, and a Colab
launch link for every notebook. You do not need to read every paper before starting.

## A preview: planning with a learned model

![A model-predictive planner navigating a toy grid using learned transitions](World_Models/WM_C_mpc_path.png)

This is an inspectable toy-grid experiment, **not** a robotics benchmark or a full
DreamerV3 / V-JEPA / MuZero reproduction. [The roadmap](ROADMAP.md) separates what
works today from the continuous-control and robotics work still to do.

## Why this repo?

I'm interested in how an agent can move beyond prediction to model state, reason
about interventions, and evaluate the consequences of actions. This notebook series
explores the mathematical tools behind those capabilities, and where small models
still fail.

**The Shortcomings I'm exploring:**

- **Causality:** They often mistake correlation for causation (the "Causal Parrot" problem).
- **Planning:** They struggle with "Look-ahead" — reasoning through the consequences of an action before taking it.
- **Extrapolation:** They are brilliant at repeating what they've seen, but often fail when faced with structural changes that weren't in the training data.

This repo is my one unified notebook series for exploring how to fuse **Dynamical Systems** (state evolution), **PGMs** (causal logic), and **Deep Learning** (scalable training) to build World Models.

---

## What is a World Model?

In this repo, we study World Models not as a single architecture, but as a system that allows an agent to simulate reality. We implement and study the **"Big Three"** approaches:

- **Latent World Models (DreamerV3/MuZero):** Models that learn a compressed "hidden state" of the world and "imagine" future trajectories to plan actions.
- **Joint-Embedding Predictive Architectures (V-JEPA):** Meta's approach to learning by predicting missing pieces of a video or image in "concept space" rather than pixel space.
- **State Space Models (Mamba/S4):** Connecting continuous-time dynamics (ODEs) to efficient long-sequence processing and memory.

---

## Prerequisites & Background

For the foundations route, start with **basic Python and algebra**. The later
dynamics and optimization notebooks use calculus and matrix algebra; the SSM,
world-model, and meta-learning notebooks benefit from familiarity with neural
networks, loss functions, and PyTorch. Use [the learning paths](START_HERE.md#choose-a-learning-path)
to fill gaps rather than treating the advanced material as an entry requirement.

If you are new to the concept of **World Models**, **State Space Models**, or **Embodied AI**, here are some core concepts and papers to skim before diving in:

- **World Models:**
  - Ha & Schmidhuber's [World Models (2018)](https://arxiv.org/abs/1803.10122)
  - Yann LeCun's [A Path Towards Autonomous Machine Intelligence (JEPA)](https://openreview.net/forum?id=BZ5a1r-kVsf)
- **State Space Models (SSMs):**
  - Gu & Dao's [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
  - Gu et al.'s [Efficiently Modeling Long Sequences with Structured State Spaces (S4)](https://arxiv.org/abs/2111.00396)
- **Continuous/Dynamical Deep Learning:**
  - Hasani et al.'s [Liquid Neural Networks (LNNs)](https://arxiv.org/abs/2006.04439)
  - Chen et al.'s [Neural Ordinary Differential Equations (Neural ODEs)](https://arxiv.org/abs/1806.07366)

---

## The Roadmap (Phase-by-Phase)

| Phase | Focus | Status | Notebooks |
|-------|-------|--------|-----------|
| 0 | The Math Engine (ODEs, bifurcations, phase plane, limit cycles, chaos) | **Done** | `Calculus & Dynamics/**` |
| 1–3 | Causal Logic (Bayes nets, d-sep, VE, BP, MCMC, do-calculus) | **Done** | `Probabilistic_Graphs_and_State/**` |
| 4 | The State (SSMs: HiPPO, S4, Mamba) | **Done** | `State_Space_Models/SSM_S4_Mamba_HiPPO.ipynb` |
| 5 | Emergence (fractals, attractors, chaos) | **Done** | `Calculus & Dynamics/chaos/**` |
| 6 | Reasoning (MCTS, look-ahead, interventions) | **Done** | `Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb` |
| 7 | Embodiment / World Models (Dreamer-style + JEPA) | **Done** | `World_Models/Dreamer_JEPA_World_Models.ipynb` |
| 8 | Meta-Learning (MAML, Reptile, few-shot adaptation) | **Done** | `Meta_Learning/MAML_and_Fast_Adaptation.ipynb` |

**Study path:** choose an entry point in [START_HERE.md](START_HERE.md), then use
[LEARNING_GUIDE.md](LEARNING_GUIDE.md) for the plain-language tour of every phase.

**Done means educational coverage**, not a full DreamerV3, V-JEPA, MuZero, or robotics
implementation. The repository now also includes a completed **17-notebook
[Mathematics for Machine Learning portfolio](math-for-machine-learning/README.md)**:
linear algebra, least squares, optimization, and constrained optimization / SVMs.
Together with the 13 core notebooks, that makes **30 notebooks**.

The next **notebooks** to write — short interactive labs, then pendulum / planar-arm
/ true-model MPC — are in [NEXT_NOTEBOOKS.md](NEXT_NOTEBOOKS.md). That batch is
planned, not implemented. The later integration / robotics work and its acceptance
criteria are in [ROADMAP.md](ROADMAP.md). The detailed software stack, coding
sequence, simulator choices, and Dreamer-style expansion are in
[WORLD_MODELS_ROBOTICS_PLAN.md](WORLD_MODELS_ROBOTICS_PLAN.md).
The latest machine-readable execution results live in
[reports/notebook-validation.json](reports/notebook-validation.json).

---

## Repository Structure

```
Causal-Dynamical-AI/
├── Calculus & Dynamics/                 # Phase 0 + 5
│   ├── 1D flows/
│   │   ├── Stability & Potential/Flows_on_the_Line.ipynb
│   │   └── Bifurcations/Bifurcations.ipynb
│   ├── 2D flows/
│   │   ├── Linear system/Linear_Systems.ipynb
│   │   ├── Phase_Plane/Phase_Plane.ipynb
│   │   └── Limit Cycles/Limit_Cycles.ipynb
│   └── chaos/
│       ├── Discrete_Maps_Hyperbolic.ipynb
│       └── fractals/fratals.ipynb
├── Probabilistic_Graphs_and_State/      # Phase 1–3
│   ├── Belief_Architecture.ipynb        # Bayes, BN, d-sep, VE, KL
│   └── Inference_Algorithms_and_Causality.ipynb  # BP, MCMC, do-calculus
├── State_Space_Models/                  # Phase 4
│   └── SSM_S4_Mamba_HiPPO.ipynb
├── Reasoning_and_Planning/              # Phase 6
│   └── MCTS_Lookahead_Planning.ipynb
├── World_Models/                        # Phase 7
│   └── Dreamer_JEPA_World_Models.ipynb
├── Meta_Learning/                       # Phase 8
│   └── MAML_and_Fast_Adaptation.ipynb
├── math-for-machine-learning/           # Independent Modules 01–04; 17 notebooks
│   ├── 01_linear_algebra/
│   ├── 02_least_squares/
│   ├── 03_optimization/
│   └── 04_constrained_optimization/
├── explore/                             # Agent Loop — browser campaign (no install)
├── scripts/                             # notebook builders / executors
├── START_HERE.md                        # Beginner paths and all 30 Colab links
├── INTERACTIVE_LEARNING.md              # Why the loop exists; room map
├── LEARNING_GUIDE.md                    # plain-language study path
├── CONTRIBUTING.md                      # Questions, corrections, and notebook contributions
├── OUTREACH.md                          # Share-ready copy and learner outreach plan
├── ROADMAP.md                           # Remaining world-model / robotics milestones
├── WORLD_MODELS_ROBOTICS_PLAN.md         # Software, simulation, and implementation plan
├── LICENSE                              # MIT terms for reuse and contributions
├── reports/notebook-validation.json     # Fresh-kernel execution summary
├── requirements.txt
└── Readme.md
```

---

## Suggested Reading Order

1. **Flows on the Line** → stability as memory
2. **Bifurcations** → when rules (hyperparameters) change qualitative behavior
3. **Linear Systems** → eigenvalues of $A$ as the health of a latent state
4. **Phase Plane** → nonlinear geometry, separatrices as decision boundaries
5. **Limit Cycles** → rhythm, oscillations, inference guardrails
6. **Discrete Maps & Fractals** → autoregression as iterated maps; chaos metrics
7. **Belief Architecture** → causal graphs, d-separation, variable elimination
8. **Inference & Causality** → BP, Gibbs/MH, $P(Y\mid do(X))$ vs $P(Y\mid X)$
9. **SSM / S4 / Mamba** → scalable continuous-time memory
10. **MCTS Planning** → look-ahead using a model as an interventional simulator
11. **World Models** → learn the simulator; MPC in imagination; JEPA latents
12. **MAML / Reptile** → fast adaptation when the task/world shifts

---

## Quick Start

**No local setup:** [open the first math notebook in Colab](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb).
For a local environment, use Python 3.12. The OS-specific
[setup instructions](START_HERE.md#run-locally) cover virtual environments; the
commands below assume you have activated yours:

```bash
git clone https://github.com/nisaral/Casual_dynamical_AI.git
cd Casual_dynamical_AI

python -m pip install -r requirements.txt
jupyter lab
```

Open any notebook above. Figures are saved next to each notebook when cells are run.

To rebuild the generated notebooks (this resets their stored outputs):

```bash
python scripts/build_inference_notebook.py
python scripts/build_ssm_notebook.py
python scripts/build_mcts_notebook.py
python scripts/build_world_models_notebook.py
python scripts/build_maml_notebook.py
python scripts/build_math_portfolio.py
python scripts/execute_notebooks.py --report reports/notebook-validation.json
```

The executor discovers every source notebook, syntax-checks its cells, starts a fresh
kernel with the invoking Python interpreter, and returns nonzero on any failure.
It runs headlessly and shuts down each kernel before moving on. `--no-write` preserves
stored notebook outputs, although cells can still save adjacent figures. To verify
only the mathematics portfolio, run `python scripts/verify_math_notebooks.py`.
GitHub Actions runs the full notebook validation on relevant pushes and pull requests.

---

## How I Document

- **LaTeX for Math:** Re-derive key results from Strogatz, Murphy, Pearl, Gu & Dao.
- **Manual vs. Package:** Prefer raw NumPy implementations (Euler, BP, MH, ZOH discretisation, UCT) before black-box libraries.
- **Visualizations:** Every concept gets a plot — dynamics are best understood through geometry.
- **AI bridge sections:** Each notebook ends with an explicit map to world models / LLMs / agents, carefully separated from proven textbook theorems.

---

## Resources used

- Nonlinear Dynamics and Chaos (Strogatz)
- Probabilistic Machine Learning (Kevin P. Murphy)
- Causality (Judea Pearl)
- S4 / HiPPO / Mamba papers (Gu, Dao, et al.)
- AlphaGo / AlphaZero / MuZero (Silver, Schrittwieser, et al.)

## Contributing & Chat

Questions are welcome, including "I got stuck on this equation." Use the
[learning-question form](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=learning_question.yml)
or the [notebook-bug form](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=notebook_bug.yml).
See [CONTRIBUTING.md](CONTRIBUTING.md) for small first contributions and validation.

Know someone learning ML? Share [the starter guide](https://github.com/nisaral/Casual_dynamical_AI/blob/main/START_HERE.md)
or use the short posts in [OUTREACH.md](OUTREACH.md). Useful feedback and clearer
explanations matter more than a star count.

**License:** [MIT](LICENSE). You can use, adapt, and share this repository's material
under those terms, preserving the copyright and license notice. Third-party
software, papers, datasets, and borrowed assets retain their own licenses.

> **Disclaimer:** This repo is for educational and research exploration purposes. I'm just an enthusiast trying to understand how we build the "whole car" of intelligence, not just the engine.
