# Start Here — Learn Causal-Dynamical AI

This is a public, first-principles notebook series, not a prerequisite-heavy paper
reading club. Pick a route, run one notebook, and change something small enough that
you can predict what should happen. The repository has **30 notebooks**: 17 on math
for ML and 13 on dynamics, causal inference, memory, planning, and adaptation.

Want the whole thesis in one sitting before any notebook? Play
[Agent Loop](explore/index.html) in the browser (no Python). Seven rooms cover
stability, Bayes, do-calculus, memory, MCTS, a lying world model, and a plant
shift. Then come back here for the proofs.

## Choose a learning path

| Route | Helpful background | Suggested order |
|-------|--------------------|-----------------|
| **Math for ML** | Basic Python and algebra; calculus helps in later modules | Vector spaces → fundamental subspaces → eigenvalues → SVD → least squares → optimization → KKT / SVMs |
| **Dynamics and memory** | Derivatives, vectors, and matrices | Flows → bifurcations → linear systems → phase plane → limit cycles → chaos / fractals → SSMs |
| **Causal reasoning** | Basic probability and Python | Belief architecture → inference and interventions → MCTS |
| **World models and agents** | Neural-network training, PyTorch, and basic planning | MCTS → Dreamer / JEPA-inspired toy world models → MAML / Reptile |

You can preview the agent route immediately, but use the earlier routes to understand
its derivations. Robot simulators, continuous-control agents, and hardware deployment
are **future work**, not features already available here. See [ROADMAP.md](ROADMAP.md).

## Your first session

0. Optional: open [Agent Loop](explore/index.html) and walk the campaign (World →
   Cause → Memory → Act → Adapt). **Intervene** and **Dream** are the two ideas
   the rest of the repo exists to make precise.
1. Open [Vector spaces](math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb)
   on GitHub to see the explanations and saved plots.
2. [Open it in Colab](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb),
   connect to a runtime, and choose **Runtime → Run all**.
3. Change one vector or matrix. Predict whether the span or rank changes, then rerun
   the affected cells and compare with your prediction.
4. Write down one result you can now explain without the notebook. If you get stuck,
   [ask a learning question](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=learning_question.yml).

Prefer a visual AI demo? Start with [MCTS](Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb),
then [the learned world-model notebook](World_Models/Dreamer_JEPA_World_Models.ipynb).
The latter learns transitions and plans in a tiny grid, not a real robot environment.

## Run in Colab

Every notebook below has a **Run** link. Colab opens a copy from this GitHub repo;
you do not need to clone it or install Python locally. A default CPU runtime is
enough for these examples. Google may require sign-in to execute or save a copy.

If an import is missing, add a code cell before the notebook's imports and run:

```python
%pip install numpy scipy matplotlib networkx torch sympy
```

Restart the runtime if prompted, then run from the top. Colab changes its package
versions over time; the recorded [30/30 execution report](reports/notebook-validation.json)
comes from a local Python 3.12.10 environment. If a Colab-specific error occurs,
include its package versions and traceback in a [bug report](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=notebook_bug.yml).

## Run locally

Install Python **3.12** and Git. Clone the repository first:

```bash
git clone https://github.com/nisaral/Casual_dynamical_AI.git
cd Casual_dynamical_AI
```

### Windows / PowerShell

Use the virtual environment's executables directly; no activation or execution-policy
change is needed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

If the `py` launcher is unavailable, use your Python 3.12 executable in the first command.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

For a smaller CPU-only PyTorch download, install it before the requirements command:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Open a notebook in JupyterLab and run from the first cell. To reproduce the full
validation report, use the environment's Python:

```bash
python scripts/execute_notebooks.py --no-write --report reports/notebook-validation.json
```

On Windows, replace `python` above with `.\.venv\Scripts\python.exe`. `--no-write`
preserves the notebook files, but notebook cells can still regenerate nearby PNGs.
For math only, use `python scripts/verify_math_notebooks.py --no-write`.

## Notebook index

Read links show saved outputs on GitHub. Run links open the same notebook in Colab.
The ordering below is a suggested progression, not a requirement to finish everything
before trying a later demo.

### Mathematics for machine learning — 17 notebooks

| Module | Notebook | Colab |
|--------|----------|-------|
| Linear algebra | [Vector spaces](math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb) |
| Linear algebra | [Fundamental subspaces](math-for-machine-learning/01_linear_algebra/fundamental_subspaces.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/fundamental_subspaces.ipynb) |
| Linear algebra | [Eigenvalues](math-for-machine-learning/01_linear_algebra/eigenvalues.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/eigenvalues.ipynb) |
| Linear algebra | [SVD from scratch](math-for-machine-learning/01_linear_algebra/svd_from_scratch.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/svd_from_scratch.ipynb) |
| Least squares | [Projection geometry](math-for-machine-learning/02_least_squares/projection_geometry.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/02_least_squares/projection_geometry.ipynb) |
| Least squares | [Normal equations](math-for-machine-learning/02_least_squares/normal_equations.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/02_least_squares/normal_equations.ipynb) |
| Least squares | [Pseudoinverse](math-for-machine-learning/02_least_squares/pseudoinverse.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/02_least_squares/pseudoinverse.ipynb) |
| Least squares | [Ridge regression](math-for-machine-learning/02_least_squares/ridge_regression.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/02_least_squares/ridge_regression.ipynb) |
| Optimization | [Gradient descent](math-for-machine-learning/03_optimization/gradient_descent.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/03_optimization/gradient_descent.ipynb) |
| Optimization | [Newton's method](math-for-machine-learning/03_optimization/newton_method.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/03_optimization/newton_method.ipynb) |
| Optimization | [Gauss–Newton](math-for-machine-learning/03_optimization/gauss_newton.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/03_optimization/gauss_newton.ipynb) |
| Optimization | [Levenberg–Marquardt](math-for-machine-learning/03_optimization/levenberg_marquardt.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/03_optimization/levenberg_marquardt.ipynb) |
| Optimization | [Trust-region dogleg](math-for-machine-learning/03_optimization/trust_region_dogleg.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/03_optimization/trust_region_dogleg.ipynb) |
| Constrained optimization | [Lagrange multipliers](math-for-machine-learning/04_constrained_optimization/lagrange_multipliers.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/04_constrained_optimization/lagrange_multipliers.ipynb) |
| Constrained optimization | [Duality](math-for-machine-learning/04_constrained_optimization/duality.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/04_constrained_optimization/duality.ipynb) |
| Constrained optimization | [KKT conditions](math-for-machine-learning/04_constrained_optimization/kkt.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/04_constrained_optimization/kkt.ipynb) |
| Constrained optimization | [SVM from scratch](math-for-machine-learning/04_constrained_optimization/svm_from_scratch.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/04_constrained_optimization/svm_from_scratch.ipynb) |

### Dynamical systems and chaos — 7 notebooks

| Notebook | Colab |
|----------|-------|
| [Flows on the line](Calculus%20%26%20Dynamics/1D%20flows/Stability%20%26%20Potential/Flows_on_the_Line.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/1D%20flows/Stability%20%26%20Potential/Flows_on_the_Line.ipynb) |
| [Bifurcations](Calculus%20%26%20Dynamics/1D%20flows/Bifurcations/Bifurcations.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/1D%20flows/Bifurcations/Bifurcations.ipynb) |
| [Linear systems](Calculus%20%26%20Dynamics/2D%20flows/Linear%20system/Linear_Systems.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/2D%20flows/Linear%20system/Linear_Systems.ipynb) |
| [Phase plane](Calculus%20%26%20Dynamics/2D%20flows/Phase_Plane/Phase_Plane.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/2D%20flows/Phase_Plane/Phase_Plane.ipynb) |
| [Limit cycles](Calculus%20%26%20Dynamics/2D%20flows/Limit%20Cycles/Limit_Cycles.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/2D%20flows/Limit%20Cycles/Limit_Cycles.ipynb) |
| [Discrete maps and hyperbolic geometry](Calculus%20%26%20Dynamics/chaos/Discrete_Maps_Hyperbolic.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/chaos/Discrete_Maps_Hyperbolic.ipynb) |
| [Fractals and strange attractors](Calculus%20%26%20Dynamics/chaos/fractals/fratals.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Calculus%20%26%20Dynamics/chaos/fractals/fratals.ipynb) |

### Causality, memory, planning, and adaptation — 6 notebooks

| Notebook | Colab |
|----------|-------|
| [Belief architecture](Probabilistic_Graphs_and_State/Belief_Architecture.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Probabilistic_Graphs_and_State/Belief_Architecture.ipynb) |
| [Inference algorithms and causality](Probabilistic_Graphs_and_State/Inference_Algorithms_and_Causality.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Probabilistic_Graphs_and_State/Inference_Algorithms_and_Causality.ipynb) |
| [SSM, S4, Mamba, and HiPPO](State_Space_Models/SSM_S4_Mamba_HiPPO.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/State_Space_Models/SSM_S4_Mamba_HiPPO.ipynb) |
| [MCTS look-ahead planning](Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb) |
| [Dreamer / JEPA-inspired world models](World_Models/Dreamer_JEPA_World_Models.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/World_Models/Dreamer_JEPA_World_Models.ipynb) |
| [MAML and fast adaptation](Meta_Learning/MAML_and_Fast_Adaptation.ipynb) | [Run](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/Meta_Learning/MAML_and_Fast_Adaptation.ipynb) |

## Learn with other people

- Use [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for the explanation / verification
  checklist alongside each notebook.
- Ask questions or propose clearer explanations with [CONTRIBUTING.md](CONTRIBUTING.md).
- Share this page with a study group; [OUTREACH.md](OUTREACH.md) includes short,
  accurate descriptions you can adapt.
- Use, adapt, and share the material under the [MIT license](LICENSE), preserving
  its notice. Third-party software, papers, datasets, and assets keep their own terms.
