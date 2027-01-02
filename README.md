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

## LRC-00-B · Word and function, judged separately

[日本語の確認報告](experiments/lrc00b/README.md) · [Protocol (Japanese)](experiments/lrc00b/protocol.md) · [Confirmation record](experiments/lrc00b/data/confirm/)

LRC-00-B carried the same exchange into synthetic token-ID contexts and judged two things separately for each transplant. The **word** is judged at the single input, from the top next token and the distance between distributions. The **function** is the normalized effect of the transplanted state on a copy task and a two-choice continuation task, in frames held back until the confirmation run. We fixed the protocol before the confirmation run. It names two hypotheses, where Z is endpoint A or B of the transplant:

1. The word differs from Z's, but the function agrees with Z's.
2. The word is the same as Z's and the distribution is near, but the function differs.

We measured 512 new token pairs in 64 frames once, in one pinned CPU environment. The first attempt stopped at the input check of the analysis, before any judgment. The second (commit `880f2a3`) is the published result.

| Analysis | Hypothesis | Candidates | Cases | Verdict |
|---|---|---:|---:|---|
| Primary, difference rule | 1 | 637 | 22 | observed |
| Primary, difference rule | 2 | 149 | 10 | observed |
| Secondary, both-ends rule | 1 | 0 | 0 | withheld |
| Secondary, both-ends rule | 2 | 0 | 0 | withheld |

"Observed" means at least 10 cases. It does not mean a high rate. Hypothesis 2 has exactly the 10 cases the verdict needs. The hypothesis-1 cases came from PC1 at endpoint A (5 of 5 candidates) and the complement at endpoint B (17 of 19). PC1 at B (0 of 416) and the complement at A (0 of 197) gave none. Transplanting PC1 moved the task log-odds little compared with the full exchange (median family values of the normalized effect 0.001–0.081). The 511-dimensional complement carried nearly the full effect (0.928–1.001).

**Scope.** The difference rule asks that the task log-odds of the A and B runs differ by at least 2 nats, and that the full exchange moves the A run's log-odds by at least 1 nat. Its verdicts concern how far those log-odds move, not preference flips: in 6,478 of 18,041 eligible pair-frames, the A and B runs preferred the same answer. The both-ends rule also requires each run to prefer its correct answer by at least 1 nat. Only one family (C2) met it in at least half of its pair-frames, so both verdicts were withheld. The study supports no claim about tasks where both runs prefer the correct answer. The units are not independent, so the Clopper–Pearson intervals are approximate. This is one model, one layer and one axis, in synthetic contexts. Transfer to natural text remains open.

## LRC-01 · Sensitivity to the assignment and actual choices

[日本語の解析報告](experiments/lrc01/README.md) · [Independent panel contract](experiments/lrc01/contract.md) · [Evidence](experiments/lrc01/data/)

We audited 24,576 archived pair-frames and tested a fresh K3-style panel. Across 128 new blocks, the median assignment contrast after subtracting the unrelated-query control was 3.308 nats (95% block bootstrap interval 2.746–3.880). The model preferred the correct candidate for both queries in 251 of 512 assignment/order cells. Both answers ranked first across the vocabulary in 21 cells. Recentring on unrelated queries changed which cells passed. The archived confirmation and its withheld secondary verdicts stand.

## LRC-02 · When does a change of prefix recover both answers?

[日本語の実験報告](experiments/lrc02/README.md) · [Frozen contract](experiments/lrc02/contract.md) · [Paired cases](experiments/lrc02/data/cases.csv)

We changed only the final token of synthetic prompts. Either candidate byte could finish a character. In one condition the tokenizer merged one candidate with that final fragment. In the other, both candidates survived as separate tokens. Across 2,112 paired comparisons, the affected candidate gained 1.574 nats in log probability on unrelated queries. Two-choice success on both queries went from 390 to 360 cells (266 gains, 296 losses). The change was −1.42 percentage points (95% interval −3.60 to +0.80, resampling 11 groups of four candidates). **The pre-specified recovery criterion was not met.** Both answers ranked first across the vocabulary in 6 and 17 cells, respectively. Matching the fragment in the demonstrations gave different results in a secondary comparison.

### LRC-02X · Can the same key have different answers after two different fragments?

[日本語の探索報告](experiments/lrc02x/README.md) · [Plan for the additional panel](experiments/lrc02x/contract.md) · [Evidence](experiments/lrc02x/data/)

This exploratory follow-up grew out of the LRC-02 diagnostics. We paired ID 212 with each of the 44 other bytes used in LRC-02. With the query fixed, changing the fragment in the examples to match the query increased two-choice success on both keys from 56 to 236 of 352 cases. Both fragments allowed either answer to complete a character.

In a separate task, the same examples assigned **opposite answers** to the two keys depending on the fragment. All four queries were correct in 157/352 cases by two-choice preference and 39/352 by unique vocabulary leader. After ASCII punctuation the same bytes scored 170/352 by two-choice preference, but none of the 1,408 individual answers ranked first. The model could use an exact two-token match to a demonstrated sequence. This test leaves generalization to unseen combinations open.

## LRC-03 · What survives when the final two tokens never appeared together?

[日本語の総括](experiments/lrc03-series.md) · [実験報告](experiments/lrc03/README.md) · [Frozen contract](experiments/lrc03/contract.md) · [Decision](experiments/lrc03/data/decision.json) · [Crossed-distance plan](experiments/lrc03b/plan.md)

We placed a different spacer between the key and the final fragment in every example and introduced a new spacer at test. With opposite mappings for the two fragments, we exchanged the assignment of both answers and tested whether the ordering of the two keys followed both assignments. It did in **259/352 pairs** for character completions and **252/352** for bytes after ASCII. All six pre-specified checks passed. Only 2 and 6 pairs, respectively, had all four forced choices correct under both assignments. The key and fragment were always shown together at the same separation. Exact matching of the final two tokens is unnecessary in this setup.

## LRC-03B · How far can the key be from the final fragment?

[日本語の実験報告](experiments/lrc03b/README.md) · [Plan](experiments/lrc03b/plan.md) · [Decision](experiments/lrc03b/data/decision.json) · [Post hoc comparison](experiments/lrc03b/motion.md)

We crossed the gap in the examples with the gap in the query, keeping prompts at 86 tokens. With four intervening tokens in both places, a nonperiodic example order and no ID 212, the task contrast was **0.0947 nats** (95% interval 0.0802–0.1100, resampling 22 pairs of frames). The ordering of the two keys followed both assignments at both endings in 37/176 pairs, compared with 48/704 for unrelated keys and 1/176 in the reverse direction. All three pre-specified checks passed. None of the 352 example lists gave four correct two-choice answers.

The four individual log odds moved toward their new targets in only 1/176 pairs, outside the 37. We found after inspection that both keys often moved together. Re-pairing the same rows to change only the demonstrated keys, keeping the demonstrated answers in place, altered the frequency of individual movement while leaving the average contrast unchanged.

## LRC-03I · When does swapping the last state reverse the contrast?

[日本語の介入報告](experiments/lrc03i/README.md) · [Plan](experiments/lrc03i/protocol.md) · [Decision](experiments/lrc03i/data/decision.json) · [Layer effects](experiments/lrc03i/data/effects.csv)

We exchanged one group of residual states at a time between prompts differing only in the query key. **The block-3 spacer criterion was withheld.** Both intervals included zero. In the exploratory four-spacer comparison the strongest effect changed location. After block 2, exchanging just the key gave a signed half-drop of 0.06617 nats, compared with 0.01159 at the last token. After block 3, exchanging just the last token changed the contrast from +0.09473 to −0.09423 nats. Only 48/1,408 forced choices changed. These exchanges reuse earlier prompts and do not establish a unique information path.

## LRC-03C · Which pair changed, and which mapping did it carry?

[日本語の実験報告](experiments/lrc03c/README.md) · [Plan](experiments/lrc03c/contract.md) · [Decision](experiments/lrc03c/data/decision.json) · [Single-list analysis](experiments/lrc03c/single.md)

Both pairs of keys occurred equally often in the examples. We changed the mapping of just one pair by exchanging four key tokens, keeping the example answers in place. With four intervening tokens, an observer comparing candidate log odds across the two lists identified the changed pair in **1,264/1,408 comparisons**. All four criteria passed. In 894 comparisons neither the two-choice preference nor the vocabulary leader changed for any of the eight queries. The observer got 799 of those 894 right.

In a post hoc test using just one example list, an observer who knew the task structure could infer the mapping from four queries in **1,776/2,816 groups**. The model got all four two-choice answers right in **0/2,816 groups**. The two observers used different information and made different predictions.

## LRC-03H · Exchanging one attention head at the final token

[日本語の介入報告](experiments/lrc03h/README.md) · [Plan](experiments/lrc03h/protocol.md) · [Selection record](experiments/lrc03h/data/selection.json) · [Decision](experiments/lrc03h/data/decision.json) · [Four-list examples](experiments/lrc03h/placements.md)

We selected head 7 using only the one-spacer panel. **The single-head transfer criterion was withheld.** With four spacers and four keys, exchanging its output at the terminal token reduced the signed contrast from +0.03742 to +0.02357 nats. Exchanging the other seven heads together reversed it to −0.00948.

Post hoc, the largest single-head effect occurred at head 7 in all 22 frame pairs with one spacer, and at head 2 in all 22 with four spacers on both layouts. In 112 of 704 quartets, the binary choice and vocabulary leader for each query stayed fixed across all four example lists and six intervention conditions. The signed interaction went from positive to negative in 3 of those 112 quartets after a head 7 exchange, 84 after a head 2 exchange and 110 after exchanging the entire terminal state. These quartets were selected on the observed outcomes.

**Precision note for the LRC-03 series.** FP64 describes the model parameters, residual states and final readouts. In this pinned Transformers implementation, eager attention normalizes scores with a float32 softmax and casts back to the query type. Rotary frequencies also use float32. [Numerical controls](experiments/lrc03h/attempts.md)

## LRC-04 · Which gap predicts the stronger head exchange?

[日本語の報告](experiments/lrc04/README.md) · [Plan](experiments/lrc04/protocol.md) · [Placement grid](experiments/lrc04/data/grid.csv) · [Decision](experiments/lrc04/data/decision.json) · [Checks and reproduction](experiments/lrc04/attempts.md)

We specified heads 2 and 7 before collecting 98,560 new inputs. At a query gap of one token, exchanging head 7 at the final position weakened the signed assignment contrast more. At four tokens, head 2 did. The pattern held for both example gaps and across all 16 combinations of gaps and key positions in each inventory. These are averages over 22 frames. The byte and alphabetic inventories share backgrounds.

With continuation bytes, switching the example and query gaps from (1,4) to (4,1) moved the mean unperturbed contrast from 0.1735 to 0.1750 nats. The difference between head exchange effects went from −0.0959 to +0.0782 nats. At (4,4) the head 2 exchange reversed the mean contrast, yet 331 of the 352 task queries kept both their binary choice and their vocabulary leader.

## LRC-05 · Can the same two inputs agree in one context and diverge in another?

[日本語の報告](experiments/lrc05/README.md) · [Plan](experiments/lrc05/protocol.md) · [Revisiting LRC-00 through 04](experiments/lrc05/revisit/README.md) · [All pairs](experiments/lrc05/data/pairs.csv) · [Decision](experiments/lrc05/data/decision.json) · [Replay and rounding](experiments/lrc05/replay.md)

We sampled continuous inputs without selecting vocabulary items. The same four unseen points appeared in two groups of contexts. Changing only the example answers changed which coordinate distinguished the predicted choices. With a one-token query gap, the signed mapping contrast was positive for **96/96 planes in both groups**. The model chose the geometrically predicted candidate on 12,476 of 24,576 two-choice queries.

**Both pair-level hypotheses were withheld.** For pairs with different next-token leaders, 11 of 294 edge and axis combinations showed matching responses in group A. One replicated in B and none survived all single-frame omissions. The other hypothesis required two points with the same leader and Jensen–Shannon divergence at most 0.05 nats. The smallest divergence across all 384 edges was 0.05104. There was no eligible pair.

The head exchange with the larger effect on the mapping contrast switched from head 7 at one token to head 2 at four tokens when the exchange crossed the relevant coordinate. The same ranking for unsigned distribution shifts persisted even in controls without a consistent mapping from coordinate sign to answer.

In a [post hoc comparison](experiments/lrc05/edges/README.md), an observer with access to both endpoints, two sets of examples and all four assignment and order combinations could infer which set distinguished the edge in both banks on 323/384 edges at one token. After exchanging the entire terminal state at block 3, the count was again 323. The intersection was 307 edges. In every one of those 307, the signed edge contrast reversed in both banks. Swapping the endpoint outputs would itself predict this reversal.

## LRC-06 · Can two nearby inputs reveal a functional direction?

[日本語の報告](experiments/lrc06/README.md) · [First test](experiments/lrc06/result-b.md) · [Oblique estimates](experiments/lrc06/rotation/README.md) · [Token roles](experiments/lrc06/roles/README.md) · [Replacement and new draws](experiments/lrc06/transfer/README.md) · [Replay](experiments/lrc06/replay.md)

Two isolated continuous inputs had to share a top token, with each margin at least 0.10 nats and full-vocabulary JS at most 0.05 nats. The observer averaged signed differences in answer log odds over 16 controlled lists per direction and bank. The initial axis and sign test fell short at 130/278 eligible edges in both banks. On a new panel, changing the example and query tokens while keeping the same points and layout raised joint success from 97/255 to 205/255. The recurring marker and the other background tokens each had a larger mean effect than changing the answers. Their relative order remained uncertain.

In a separate oblique task, changing the inventory increased alignment on the original 96 groups. With fresh directions and the replacement inventory, 455/598 and 453/598 component signs agreed with the target. Mean cosine was 0.491 and 0.543 across all 96 groups, including 19 zeros. The observer used eight pairs of inputs to reconstruct a direction. Its prediction of the other bank's response sign on a ninth probe succeeded on 49/96 groups.

## LRC-07 · Can a measured direction be used?

[日本語の報告](experiments/lrc07/README.md) · [Continuous inputs](experiments/lrc07/result-a.md) · [Literal queries](experiments/lrc07/words/README.md) · [New keys](experiments/lrc07/projection/README.md) · [Original estimates](experiments/lrc07/reuse/README.md) · [Replay](experiments/lrc07/replay.md)

The first continuous two-query test fell short in all four settings. In a separate token dictionary task, the observer recovered the pair and orientation on 82/96 groups using small input contrasts. Applying the selected tokens in new lists gave 2,609/3,072 correct vocabulary leaders. Direct calibration with the actual tokens did better at 2,859. Replacing the query keys with words absent from the examples reduced the first figure to 1,501. A nearest-neighbour comparison gave 1,576.

The final test used the original 96 estimates from the new LRC-06e panel unchanged, including 19 zeros. Expanding the queries along those directions on short lists gave 2,122/3,072 correct binary choices and 2,014 correct vocabulary leaders. A 90° turn gave 1,542 and 1,441. Across the 52 groups where every eligible pair used in estimation had identical binary and top choices, both new queries led the vocabulary correctly on 8/832 pairs at the small separation, 410 after expansion and 96 after a turn. This breakdown is exploratory. The examples still use continuous inputs and the same underlying directions. The short-list attempt to express those directions with literal query words fell short.

## LRC-08 · Which mattered more, the distance or the midpoint?

[日本語の報告](experiments/lrc08/README.md) · [Plan](experiments/lrc08/protocol.md) · [Contrasts](experiments/lrc08/data/effects.csv) · [Replay](experiments/lrc08/replay.md)

We varied separation and midpoint independently for the queries from LRC-07d. On the original short lists, widening at a fixed midpoint improved binary accuracy by 16.76 percentage points. Translating the pair toward the origin improved it by 0.23 points at the original separation and by 1.76 points after widening. The interaction was +1.53 points (simultaneous 95% interval +0.55 to +2.51). Both short formats passed the prespecified tests, including comparisons adjusted for a 90° turn. They shared all 96 estimated directions, including 19 zeros. The second format changed the answer tokens and order.

Among the 394 previously tracked pairs where both vocabulary leaders became correct after both changes, 352 also succeeded with widening alone. The remaining 42 needed both changes to succeed among these four settings. On the original lists, shortening both endpoints of the widened pair along their rays to radius R added two correct binary choices. Increasing the angle to the central axis from 35.27° to 45° at that radius added 52 more. This is a result for the specified inputs on one checkpoint.

## LRC-08B and LRC-08C · Where do the choices change?

[日本語の報告](experiments/lrc08c/README.md) · [Paths](experiments/lrc08b/protocol.md) · [Precision plan](experiments/lrc08c/protocol.md) · [Contrasts](experiments/lrc08c/data/effects.csv) · [Explorer](experiments/lrc08b/reader.md) · [Replay](experiments/lrc08c/replay.md)

We traced 3,840 query pairs on ten paths. On the original short lists, the vocabulary leader differed from the reference in 6,733 of 199,680 comparisons at matched separation and 1,305 at matched angle. Changing the assignment and presentation order moved the boundaries. In all 50 frames where all four arrangements went from failure to joint success and kept it through the end of the constant-radius arc, the four entry intervals had no common point. All eight previously tracked pairs that lost success after the midpoint moved succeeded **only in the interior** of that arc.

[LRC-08B stopped](experiments/lrc08b/stopped/README.md) when shared-prefix and full calculations exceeded the tolerance. We sealed the partial responses, [isolated the discrepancy in one frame](experiments/lrc08b/numerics/README.md) and ran LRC-08C from the start with double-precision attention softmax. We found 22,453 intervals with a change. The two surrounding leaders also matched in the earlier precision with full computation for 5,524/19,164 leader changes at the finest width and 17,885/19,154 at 128 times that width. Ten wider intervals had different endpoint choices in the primary calculation. Changes between equal sampled states may have gone undetected.

A [post hoc comparison with the target held fixed](experiments/lrc08c/order/README.md) matched the same twelve demonstrations, including multiplicities, in two orders. Of 1,540 comparisons with a nonzero estimated direction, 941 differed in joint top success at one or more of the 65 common angles. In 478 comparisons, each order went from failure to joint success and stayed there through the last sampled point. All 478 pairs of entry windows were disjoint. At a coarser width of 1/64 of the path, 435 remained disjoint with both queries' leaders matching across calculations at both ends of each window.

## LRC-09 · Does a map of responses survive a change of keys?

[日本語の報告](experiments/lrc09/README.md) · [Plan](experiments/lrc09/protocol.md) · [Held-out scores](experiments/lrc09/data/confirm/decision.json) · [Pairs](experiments/lrc09/data/confirm/ends.csv) · [Replay and local viewer](experiments/lrc09/replay.md)

We swapped the answers assigned to two keys in twelve demonstrations. For each of 368 query tokens absent from the demonstrations, we measured which side of the panel median its log-odds change fell on after adjustment for proximity to the keys and token-specific tendencies. We selected a map on 192 key pairs, then tested it on 192 new pairs with the same query tokens. A weighted vote of the other 367 tokens in a different context predicted a token's side **60.46%** of the time (99% interval 59.44–61.48%). A proximity rule learned on the first panel reached 59.52% using just the keys and token positions. Removing its fitted contribution left the map at 57.66%. The binary choice changed on 40,691/141,312 swaps for these queries.

Sharing the same most likely continuation in isolation, with similar next-token distributions, added 0.33 percentage points of agreement over matched controls (99% interval −0.51 to +1.17). Among pairs chosen in advance, the 40 near pairs with different continuations agreed 54.83% of the time (53.47–56.20%), and the 40 far pairs with the same continuation agreed 47.25% of the time (45.89–48.61%). Both group means passed the planned thresholds. The latter interval extends to within two points of 50%, where splitting a panel at its median can produce apparent differences. The comparisons concern relative responses in this panel. They do not establish effects for individual pairs, transfer to unseen query tokens or shared meanings.

## Check the evidence

Run this from the repository root with Python 3.12. It uses only the standard library, checks the evidence hashes and recomputes headline comparisons directly from the archived rows. For LRC-00-B it also reruns the confirmation analysis on the committed tables with the recorded analysis code. The analysis output and the tables must match byte for byte.

```sh
python3 tools/verify.py
python3 -m unittest discover -s experiments/lrc01
python3 -I experiments/lrc01/verify.py
python3 -I -m unittest discover -s experiments/lrc02
python3 -I experiments/lrc02/verify.py
python3 -I -m unittest discover -s experiments/lrc02x
python3 -I experiments/lrc02x/verify.py
python3 -I -m unittest discover -s experiments/lrc03
python3 -I experiments/lrc03/verify.py
python3 -I -m unittest discover -s experiments/lrc03b
python3 -I experiments/lrc03b/verify.py
python3 -I -m unittest discover -s experiments/lrc03i
python3 -I experiments/lrc03i/verify.py
python3 -I -m unittest discover -s experiments/lrc03c
python3 -I experiments/lrc03c/verify.py
python3 -I -m unittest discover -s experiments/lrc03h
python3 -I experiments/lrc03h/verify.py
python3 -I -S -m unittest discover -s experiments/lrc04
python3 -I -S experiments/lrc04/verify.py
python3 -I -S experiments/lrc05/revisit/verify_revisit.py
python3 -I -S -m unittest discover -s experiments/lrc05
python3 -I -S experiments/lrc05/verify.py
python3 -I -S -m unittest discover -s experiments/lrc05/edges
python3 -I -S experiments/lrc05/edges/trace_edges.py
python3 -I -S -m unittest discover -s experiments/lrc06
python3 -I -S -m unittest discover -s experiments/lrc06/rotation
python3 -I -S -m unittest discover -s experiments/lrc06/roles
python3 -I -S -m unittest discover -s experiments/lrc06/transfer
python3 -I -S experiments/lrc06/verify.py
python3 -I -S -m unittest discover -s experiments/lrc07
python3 -I -S -m unittest discover -s experiments/lrc07/words
python3 -I -S -m unittest discover -s experiments/lrc07/projection
python3 -I -S -m unittest discover -s experiments/lrc07/reuse
python3 -I -S experiments/lrc07/verify.py
python3 -I -S -m unittest discover -s experiments/lrc08
python3 -I -S experiments/lrc08/verify.py
python3 -I -S -m unittest discover -s experiments/lrc08b
python3 -I -S -m unittest discover -s experiments/lrc08c
python3 -I -S experiments/lrc08c/verify.py
python3 -I -S -m unittest discover -s experiments/lrc09
python3 -I -S experiments/lrc09/verify.py --published
```

## Run the model

Use a fresh Python 3.12 environment. The CPU runner downloads five checkpoints from Hugging Face (about 1.41 GB total), checks the [weight hashes](experiments/lrc00/hashes.txt), and writes a new directory under `runs/`. Allow additional space for the dependencies. Numeric results may vary across machines.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r experiments/lrc00/requirements.txt
sh experiments/lrc00/run.sh
```

LRC-00-B ran in one pinned Linux environment built from [requirements.lock](experiments/lrc00b/requirements.lock), with [run.sh](experiments/lrc00b/run.sh) and the steps of the protocol. Numbers from another machine or another library version belong in a separate record.

## Provenance and license

The [LRC-00 archive inventory](experiments/lrc00/evidence.sha256) covers the original CSVs, logs, figure and weight manifest from 2026-12-18 JST. The import preserves the measured rows. We separated reruns from the archive, added offline checks and made the precision switch explicit. The [LRC-00-B inventory](experiments/lrc00b/evidence.sha256) covers the exploration and confirmation records. LRC-05 [recovers and checks the original 60 MB confirmation context table](experiments/lrc05/revisit/README.md) from a lossless compressed copy. Its SHA-256 is listed in [tables.sha256](experiments/lrc00b/data/confirm/attempt-2/tables.sha256). See [AGENTS.md](AGENTS.md) for the contribution workflow.

[MIT](LICENSE) covers the original research code, documentation and results in this repository. Model weights and dependencies are distributed separately under their own licenses. [Pythia model card](https://huggingface.co/EleutherAI/pythia-70m) · [Pythia paper](https://arxiv.org/abs/2304.01373)
