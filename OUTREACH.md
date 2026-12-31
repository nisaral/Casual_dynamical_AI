# Help More People Learn from This Repo

The goal is to make the material easy to discover, run, and ask questions about—not
to announce a production robot system or promise research results we do not have.

## What is ready to share

- **MIT-licensed** code and documentation: use, adapt, and share while preserving
  [the license notice](LICENSE). External software and references keep their own terms.
- **30 executable Python notebooks**, with a recorded 30/30 local execution result.
- **17 math notebooks** plus dynamics, causal inference, SSMs, planning, toy world
  models, and meta-learning.
- A CPU-friendly curriculum, saved plots on GitHub, and **Colab links for all 30**
  notebooks in [START_HERE.md](START_HERE.md).
- A learning-question form, a bug-report form, and [small contribution ideas](CONTRIBUTING.md).

Share this entry point:

https://github.com/nisaral/Casual_dynamical_AI/blob/main/START_HERE.md

For a no-install first contact, the campaign is [`explore/index.html`](explore/index.html)
(Agent Loop). Until GitHub Pages is enabled, people clone or download that folder
and open the file locally.

Use the actual GitHub spelling, `Casual_dynamical_AI`, in URLs even though the
project title is **Causal-Dynamical AI**.

## Owner decisions before a wider launch

1. **Choose a license.** Done: the repo is [MIT-licensed](LICENSE).
2. Pick one notebook as the first lesson rather than asking people to read the
   entire series. Vector spaces is a foundations entry; the toy-grid MPC demo is
   the visual hook for people already comfortable with PyTorch.
3. Decide how much time you can spend answering questions. A small, responsive
   study group is more useful than an unattended discussion board.

## A two-week outreach experiment

| When | Action | Useful signal |
|------|--------|---------------|
| Days 1–2 | Share one introductory post from your own accounts, linking the starter guide and one actual figure | People can identify the intended audience and run a starter notebook |
| Days 3–4 | Reply to learner questions; turn repeated confusion into clearer notebook cells | Questions get answered and explanations improve |
| Days 5–7 | Share one mini-lesson: predict a matrix rank, compare GD step sizes, or inspect the toy MPC path | Readers try the exercise, not just like the post |
| Days 8–10 | Invite a small ML / robotics club or study group to work through one notebook | A few learners finish it and report what broke |
| Days 11–14 | Publish a short changelog based on real feedback and name the next lesson | Repeat visits, substantive issues, and small contributions |

Good places to consider: your LinkedIn / personal feed, university ML or robotics
clubs, Python study groups, and beginner ML communities. Check each community's
rules before posting; use a project or self-promotion thread where required. Do not
cross-post identical promotions repeatedly or send unsolicited messages.

Posts are drafts below. Nothing here has been posted to social accounts.

## Short post

> I'm building a first-principles AI learning repo: 30 Python notebooks on ML math,
> causality, SSMs, planning, and toy world models. CPU-friendly, with Colab links.
> Try a notebook and tell me where the explanation breaks:
> https://github.com/nisaral/Casual_dynamical_AI

## Longer introduction

> Want to understand the math behind AI that remembers and plans—not just call a
> library? I've put together 30 executable notebooks that follow one loop: derive
> the idea, implement it, verify it numerically, visualize it, and connect it to AI.
>
> The series starts with linear algebra, least squares, and optimization, then
> explores dynamical systems, causal graphs, SSMs, MCTS, small learned world models,
> and fast adaptation. There are saved plots and Colab launch links, and no GPU is
> required for the examples.
>
> These are educational implementations, not full Dreamer / V-JEPA reproductions
> or robot benchmarks. I'm looking for feedback from learners: which derivation is
> unclear, what fails in your environment, and which exercise helped it click?
>
> Start here: https://github.com/nisaral/Casual_dynamical_AI/blob/main/START_HERE.md

## Study-group invitation

> I'm looking for a small study group to try one first-principles ML notebook.
> We'll predict what a matrix transformation or gradient update should do, run it,
> then explain why the plot changed. Basic Python is enough for the starter route;
> the later agent notebooks assume more ML background.
>
> Pick a notebook here:
> https://github.com/nisaral/Casual_dynamical_AI/blob/main/START_HERE.md
>
> If you get stuck, open a learning question with the equation or cell number.
> That feedback will shape the next lesson.

## Measure learning, not just reach

Review GitHub **Insights → Traffic** weekly; GitHub's short traffic retention means
you should record the baseline and follow-up when running the experiment. Track
visitors / clones alongside questions answered, explanations improved, and repeat
participants. Stars are a discovery signal, not evidence of learning.

Do not invent adoption numbers or call fixed toy-grid accuracy an OOD result.
Use [ROADMAP.md](ROADMAP.md) to discuss the next simulation-first control / robotics
milestones without implying they are already implemented.
