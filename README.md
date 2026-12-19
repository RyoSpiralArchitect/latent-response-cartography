# Latent Response Cartography

**When does moving a long way through a language model's hidden states change what it predicts?**

LRC starts with continuous inputs sampled without choosing a word or a semantic category. It measures the geometry of the resulting states, then intervenes on real token pairs. The longer-term question is whether different words can share a continuous range of functions, and whether a single word can hide distinct functions across contexts.

[日本語の実験報告](experiments/lrc00/README.md) · [実験条件と限界](experiments/lrc00/NOTES.md) · [Observation tables](experiments/lrc00/data/) · [Offline verification](tools/verify.py)

## LRC-00 · Exploratory pilot

We measured [EleutherAI's Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m) at five training checkpoints. We selected block 3 after examining the activation geometry. With a single input at the median embedding radius, the leading principal component (PC1) explained **94.23%** of centered variation across 64 isotropic directions in the final checkpoint.

We fixed that axis and sampled 512 held-out vocabulary IDs in 256 disjoint pairs. For each pair we replaced part of A's post-block-3 state with the corresponding part of B's state. We then ran the remaining blocks and compared the next-token distributions with Jensen–Shannon divergence in nats.

| Component transferred from B | Median JS to A | Median JS to B | Closer to A | Kept A's top token |
|---|---:|---:|---:|---:|
| PC1 | 0.01177 | 0.40358 | 256/256 | 211/256 |
| Orthogonal complement | 0.41319 | 0.00962 | 0/256 | 34/256 |

In 163 pairs, PC1 accounted for more than half of the squared distance between the states. Moving only that coordinate put the new state closer to B in Euclidean distance. In **all 163**, the output distribution stayed closer to A. This is a relative comparison. The top token did change in some pairs.

![Training trajectory, prefix controls, and the two activation exchange paths](experiments/lrc00/LRC00.png)

The figure uses the FP32 sweep. The table uses a double-precision endpoint check. One top-token result differed across precisions. No nearer-distribution decision changed. Prefix identity mattered substantially. At the final checkpoint, the centered participation ratio at block 3 was 1.13 for single inputs and 44.36 with the model's BOS/EOS token prepended.

**Scope.** These are exploratory next-token measurements on one model. PC1 and its 511-dimensional complement are unequal interventions. The study does not establish semantic equivalence, a causal role for every remaining direction, or an attractor. Transfer to held-out natural contexts remains open.

## Check the evidence

Run this from the repository root with Python 3.12. It uses only the standard library, checks the evidence hashes and recomputes headline comparisons directly from the archived rows.

```sh
python3 tools/verify.py
```

## Run the model

Use a fresh Python 3.12 environment. The CPU runner downloads five checkpoints from Hugging Face (about 1.41 GB total), checks the [weight hashes](experiments/lrc00/hashes.txt), and writes a new directory under `runs/`. Allow additional space for the dependencies. Numeric results may vary across machines.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r experiments/lrc00/requirements.txt
sh experiments/lrc00/run.sh
```

## Provenance and license

The [LRC-00 archive inventory](experiments/lrc00/evidence.sha256) covers the original CSVs, logs, figure and weight manifest from 2026-12-18 JST. The import preserves the measured rows. We separated reruns from the archive, added offline checks and made the precision switch explicit. See [AGENTS.md](AGENTS.md) for the contribution workflow.

[MIT](LICENSE) covers the original research code, documentation and results in this repository. Model weights and dependencies are distributed separately under their own licenses. [Pythia model card](https://huggingface.co/EleutherAI/pythia-70m) · [Pythia paper](https://arxiv.org/abs/2304.01373)
