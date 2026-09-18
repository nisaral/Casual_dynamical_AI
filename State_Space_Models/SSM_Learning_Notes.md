# The State-Space Story — Study Notes

**Read this:** [`SSM_Learning_Notes.pdf`](SSM_Learning_Notes.pdf) — **53 pages**, 10 chapters.

Prose chapters with full derivations, production code, and **14 figures** explained in long captions. Every equation is preceded by the paragraph it compresses.

## Chapter map

| Ch | Title | You leave able to… |
|----|-------|--------------------|
| 1 | Three strategies for remembering | Contrast Transformer / RNN / SSM with real cost formulas (KV bytes, prefill FLOPs, decode/token) |
| 2 | The continuous world | Derive the forced solution, transfer function, stability, controllability, and the $O(N)$-bit capacity bound |
| 3 | Stepping onto tokens | Derive ZOH and bilinear, compare the α-family, initialize Δ log-uniformly without breaking it |
| 4 | One model, two faces | Prove scan ≡ FFT for LTI; work-vs-depth for all three algorithms |
| 5 | HiPPO and S4 | Why random $A$ fails; the 4-step HiPPO derivation; DPLR + Woodbury; S4D initializations |
| 6 | Mamba | Selection as a *derived* gate; associativity proof; the parallel scan |
| 7 | Mamba-2 and SSD | Derive $T = L \odot (CB^\top)$; the chunked algorithm; Mamba-3 (ICLR 2026) |
| 8 | The GPU chapter | Roofline math, arithmetic intensity, IO complexity, mixed-precision recipe |
| 9 | Production systems: 2026 | Hybrid convergence (~75/25 + MoE), KV economics, vLLM sharp edges, distillation |
| 10 | The plot, limits, and how to study | Timeline through Mamba-3; provable limits; 10-day plan; glossary; references |

## What's in the code

- Educational NumPy: ZOH, kernel construction, scan, causal FFT convolution (the scan ≡ FFT unit test)
- Educational PyTorch selective scan — slow and honest
- Production entry points: `mamba-ssm`, HF `AutoModelForCausalLM`, stateful `InferenceParams` decoding
- `init_dt_bias` — the log-uniform timescale initialization
- `build_param_groups` — the weight-decay exclusions that silently ruin long-range quality if you get them wrong

## Sources
- Lectures: https://www.youtube.com/watch?v=A7iAmVr0QE4 · https://www.youtube.com/watch?v=BDTVVlUU1Ck
- Papers: HiPPO → LSSL → S4/S4D → H3/Hyena → Mamba → Mamba-2/SSD → Gated DeltaNet → Mamba-3 → hybrids
- Full reference list (foundational, limits, distillation, code) in the PDF's last chapter

## Rebuild
```bash
cd State_Space_Models
python scripts/gen_ssm_figures.py
pdflatex SSM_Learning_Notes.tex
pdflatex SSM_Learning_Notes.tex   # second pass for TOC and cross-references
```

## How to read
1. Read each chapter as prose first; skim the equations.
2. Second pass: re-read the paragraph above each equation — the math only compresses that paragraph.
3. Stare at each figure until the caption makes sense without looking back.
4. Run the notebook checks (scan vs FFT, selective toy) — Chapter 10 has a 10-day plan built around them.
