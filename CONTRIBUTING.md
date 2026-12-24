# Contributing to Causal-Dynamical AI

You do not need to be a researcher to help. A precise learning question, a corrected
equation, or an explanation of where a notebook became confusing is useful work.

## Ask a question or report a problem

- [Learning question](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=learning_question.yml):
  name the notebook and the equation or cell where you got stuck. Say what you tried
  and what you expected to understand.
- [Notebook bug or mathematical correction](https://github.com/nisaral/Casual_dynamical_AI/issues/new?template=notebook_bug.yml):
  include the path, expected result, actual result, and a small reproduction. For
  execution errors, include your Python / package versions and traceback.
- New topics: open an issue with the learning objective and a small, testable demo.
  Check [ROADMAP.md](ROADMAP.md) before proposing a full robotics or video-model stack.

Never include API keys, access tokens, private datasets, or personal information in
issues or notebook outputs.

## Good first contributions

1. Explain one confusing step between two equations.
2. Add an exercise with an expected result or a numerical check.
3. Improve a plot label, notation, or accessible description.
4. Report a broken link or a Colab-specific setup problem.
5. Compare one hand-written algorithm with an independent NumPy / SciPy reference.

Keep the scope narrow. A well-explained one-cell improvement is easier to review
than a new architecture with no checks.

## Change a notebook

1. Follow [START_HERE.md](START_HERE.md#run-locally) to create a Python 3.12 environment.
2. If the notebook has a generator in `scripts/`, edit the generator first and
   regenerate the notebook so a later build does not overwrite your change. The
   math generator is [scripts/build_math_portfolio.py](scripts/build_math_portfolio.py);
   it rebuilds all 17 math notebooks and resets their stored outputs.
3. Keep the derive → implement → verify → visualize → apply structure. Prefer small,
   readable implementations before package comparisons.
4. Run the affected notebook from a fresh kernel. From the repository root:

```bash
python scripts/execute_notebooks.py path/to/notebook.ipynb --no-write
```

Use quotes around paths containing spaces. On Windows, use
`.\.venv\Scripts\python.exe` instead of `python`. `--no-write` keeps the notebook
file unchanged, but cells may still save adjacent figures.

To save fresh outputs for the notebook you intentionally changed, omit `--no-write`.
Review the diff and include only relevant output / figure changes. Before a
cross-cutting change is merged, run the full suite:

```bash
python scripts/execute_notebooks.py --no-write --report reports/notebook-validation.json
git diff --check
```

GitHub Actions also executes the full suite on relevant pushes and pull requests.

## Open a pull request

Describe the learning problem, what changed, and exactly what you verified. Do not
call a toy example a faithful DreamerV3, V-JEPA, S4, or robotics reproduction. New
empirical claims need the baselines and evaluation evidence in [ROADMAP.md](ROADMAP.md).

This repository is [MIT-licensed](LICENSE). Unless separately agreed with the
maintainer, contributions are submitted under the same terms. Preserve attribution
and license notices, and identify the licenses of any third-party code or assets
you propose adding.
