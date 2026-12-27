# clip-familiarity

Pre-registered measurement studies of what the final embeddings of CLIP-style
models encode. Each study fixes its measurements and its decision rule as code
constants before the run that decides it, and reports a verdict (kill, hold or
continue) together with every condition that failed.

The current question is whether the image and text towers share one
approximate number axis: does a direction built only from captions such as
"3 cups" order images by how many items they show?

## Results

| Study | Question | Verdict | Results |
| --- | --- | --- | --- |
| P2 pilot | Does a text direction track pretraining exposure (LAION-400M caption counts) and predict zero-shot correctness? | kill | `results/pilot/` |
| Exposure gates | Continue with label-free exposure estimation, or move to the number axis? | move to P3 | `results/gates/` |
| Number axis pilot | Is there one shared number axis in B/32 LAION-400M, measured on synthetic dot arrays that control item size and spacing? | kill | `results/number/` |
| Number axis replication | Does the same rule hold on five unseen checkpoints from three families? | continue | `results/number-replication/` |
| CountBenchQA | Does the caption-built axis transfer to real photographs, and does reranking with it reduce counting error? | continue | `results/countbench/` |
| Phase 3 | Does the axis rank counts on two new real-image benchmarks across 18 checkpoints, and does a calibration that reads no test-set statistic turn it into better counting? | kill | `results/phase3/` |
| Phase 4 | Does the frozen caption direction order counts of two or more on two fresh, count-balanced benchmarks across the same 18 checkpoints, and where does "one" fall? | kill (transfer `not_replicated`, one versus many `partial`) | `results/phase4/` |
| Phase 5 step A | Across 26 public dual encoders, does any reach the published CountBench figure, which base should step B adapt, and does a frozen token readout beat the linear ones by enough to justify the token arms? | kill rule not fired; base `siglip2-b16-webli`; S2 not passed | `results/phase5-step-a/`, `results/phase5-s2/` |
| Phase 5 step B | Does LoRA training of the base on counting cells, vision only (B4a) or vision and text (B4b), beat the frozen base on CountBench and rank counts better while keeping ImageNet-1k and Flickr30k performance? | Tier C (no arm passes: H1 and both guards fail for both arms) | `results/phase5-step-b/` |
| Phase 6 | Does any newer frozen dual encoder pass the registered CountBench bound (411 of 491, set from the CLIP ViT-B/32 model of Paiss et al.), and does counting-aware fine-tuning of the best one (CASP) improve counting on CountBench, two balanced benchmarks and a sealed test set while keeping ImageNet-1k and Flickr30k performance? | no frozen encoder passes the bound; CASP passes 9 of 9 criteria | `results/phase6-audit/`, `results/phase6-casp/` |
| Phase 7 | Do six more 2025 and 2026 frozen encoders change the picture, which CASP components matter, does the result repeat with new training seeds, on a second backbone, with a standard LoRA recipe and on another test set, does that recipe transfer to CLIP ViT-L/14, and what do balanced counts and CC3M replay contribute? | no audited encoder beats CASP; no single component shown necessary; seeds 1 and 2 and the second backbone repeat the gain; standard LoRA gains as well over three seeds, with no difference from CASP shown; it transfers to OpenAI CLIP ViT-L/14 within the caps, but on DFN-2B ViT-L/14 it shows no T2 gain and breaks every retention cap; balanced counts give 48.5% of the raw T2 gain (unresolved after calibration); without replay the ImageNet caps fail | `results/phase7-audit/`, `results/phase7-casp/`, `results/phase7-diagnostics/`, `results/phase7-stage7c/`, `results/phase7-stage7e/` |

What the numbers support:

- **Pilot.** On the decision model, the caption direction ranks images by
  count at Spearman 0.516. That is below the 95th percentile of random image
  directions (0.616). Item count dominates this model's image embeddings, so
  even random directions correlate with it.
- **Replication.** Four of the five unseen checkpoints pass every condition,
  with transfer Spearman 0.82 to 0.88: B/16 LAION-400M, L/14 LAION-400M,
  L/14 OpenAI and SigLIP B/16. B/16 OpenAI fails the text-reader condition.
  Some margins are thin: B/16 LAION-400M clears the permuted-text band by
  only 0.007.
- **Real photographs.** The direction is fit only on synthetic captions. It
  ranks the counts of the 491 CountBenchQA photographs (2 to 10 objects) at
  Spearman 0.72 to 0.81 in all ten checkpoints. In every model this clears
  the random, permuted-text and covariance-matched null directions. It is
  also 0.95 to 1.02 times a 5-fold cross-validated ridge reader trained on
  the photographs, which is a reference, not an upper bound. The
  pre-registered ratio `tau_CB` (1.11 to 1.33) instead divides by a weaker
  difference-of-means probe, so it does not mean the direction beats
  supervised training.
- **AxisCount.** This reranks zero-shot count captions using the axis, at a
  weight of 0.5. It lowers mean absolute count error by 0.11 to 0.29 in all
  ten checkpoints, with paired bootstrap 95% intervals below zero. Top-1
  accuracy improves significantly in only two. Two cautions apply:
  - The method z-scores the projections over the evaluation images and maps
    them onto evenly spaced candidate counts. It therefore assumes counts are
    spread evenly over 2 to 10, which holds for CountBenchQA (44 to 60 images
    per count). AxisCount is a transductive result under uniform counts and
    offers no counting repair. `CB_repair` is only the committed name of the
    gate that tests it.
  - The pre-registered random-direction null always sits above the zero-shot
    error, so it cannot fail. The `CB_repair` verdict rests on the bootstrap
    interval alone.
- **Scale.** Caption projections grow close to linearly over 1 to 10 and
  compress like a logarithm over 1 to 100, for digits and number words
  alike. So the compression is not specific to digit format, but token count
  and word frequency are not controlled. On CountBenchQA, a linear count
  calibration beats a log one in all ten models. That comparison follows the
  benchmark's count distribution and says little about the representation.
- **Phase 3 (pre-registered, decision kill).** Transfer is
  `not_replicated` and the `repair` verdict is `none`. P1 fails on both
  decision benchmarks. On `pixmo-test` the only failing test is T4, which is
  not assessable in all 18 checkpoints: the OWLv2 detector's Spearman with N
  is 0.366, below the 0.50 instrument minimum, and the rule counts that as
  not passed. On `tallyqa-simple` the instrument is also invalid (0.434),
  and the axis fails T1 and T2 in all 18 checkpoints (random-intercept
  mu = -0.385, p = 1). No rung of the non-transductive calibration holds:
  every rung fails on `tallyqa-simple` (0 of 18), and each rung's
  Holm-adjusted p is 1. The robustness gate P3 passes (16 of 18). Under the rule, the
  real-image transfer claim stays restricted to CountBenchQA, and AxisCount
  is a transductive result under uniform counts with no counting repair.
  [docs/reference.md](docs/reference.md#phase-3-results) lists every
  condition and the disclosures.
- **Phase 4 (pre-registered, decision kill).** Transfer is
  `not_replicated` and the one-versus-many verdict is `partial`. On two
  fresh, count-balanced benchmarks the count condition of P1 fails:
  `rho_wc` reaches 0.30 in 1 of 18 checkpoints on `coco-fresh` and in 0 of
  18 on `pixmo-points` (T1), while T2, T4 and T5 fail nowhere. The
  one-versus-many label is `dissociated` on `coco-fresh` and
  `inconclusive` on `pixmo-points` (8 of 18), so the one-versus-many
  verdict is `partial` and the boundary statement about where "one" falls
  is not made. P3 fails (0 of 18). Under the
  rule, the CountBenchQA ordering result did not meet the pre-registered
  gates on balanced ground-truth data, and neither post hoc account met its
  gates on fresh data.
  [docs/reference.md](docs/reference.md#phase-4-results) lists every
  condition, the fetch facts and the audit.
- **Phase 5 step A (pre-registered).** All 24 G-frozen and both G-tuned
  encoders were measured. The kill rule does not fire: the best T2 is
  378 of 491 (`siglip2-so400m-384`, which is also C\*), below the 394
  threshold. Base selection picks `siglip2-b16-webli` (D probe `rho_wc`
  0.366), the smallest vision tower among the eligible candidates within
  0.01 of the best (0.370). Gate S2 does not pass: on D_b the frozen token
  head beats the better ridge readout by 0.040 (95% interval -0.006 to 0.086), short of the
  0.05 minimum, so B1 and B2 are dropped. T3 is scored on 1,728 of 1,746
  items (17 unavailable images, disclosed).
  [docs/reference.md](docs/reference.md#phase-5-step-a-results) gives every
  number and the deviations.
- **Phase 5 step B (pre-registered).** Futility stopped neither LoRA arm,
  so family F is {B4a, B4b} at level 0.025. Both fail H1: on T2, B4a gets
  230 and B4b 239 of 491 items right against the frozen base's 287 (exact
  McNemar p 6.7e-7 and 1.2e-4, in the base's favor), so H2 to H4 are not
  run. Both also break both guards: ImageNet-1k top-1 drops 5.65 and 2.95
  points (limit 1.0) and Flickr30k R@1 drops 10.60 and 7.72 points (limit
  2.0). No arm passes, none is selected, CD and DM do not run, and the
  claim tier is C. As secondary point estimates, readout s ranks D_b
  counts at weighted `rho_wc` 0.460 (B4a) and 0.558 (B4b) against 0.352
  for the base. The session used about 18.2 L4 hours and 48.4 units.
  [docs/reference.md](docs/reference.md#phase-5-step-b-results) gives every
  number and the disclosures.
- **Phase 6 (pre-registered).** Among five newer frozen encoders, the best
  on CountBench (T2) is `siglip2-gopt-384` with 407 of 491. That clears the
  394 threshold but not the 411 dominance bound, so it becomes the base for
  CASP, a counting-aware LoRA fine-tune that keeps single-embedding
  inference. The locked checkpoint (`casp-r1`) passes 9 of 9 criteria. It
  gets 438 of 491 on T2 (exact McNemar p 6.5e-5 against the base) and 152 of
  450 against 118 on the sealed TallyQA set (T4, p 0.0017). `rho_wc` rises
  from 0.302 to 0.479 on `coco-fresh` (T1) and from 0.199 to 0.356 on
  `pixmo-points` (T3). Both guards hold: ImageNet-1k top-1 is 84.98 against
  84.98, and Flickr30k R@1 is 83.98 against 84.08. Sealed accuracy is still
  only 33.8%, against 11.1% for chance.
  The 394 and 411 bars come from the CLIP ViT-B/32 model of Paiss et al.
  (410 of 540). Their ViT-L/14 model is a harder reference: about 83.3%,
  rebuilt from its published confusion matrix. CASP scores 89.2% and the
  frozen base 82.9%.
- **Phase 7.** None of six more frozen encoders beats the frozen base on T2
  (the best, `tulip-g16-384`, ties it at 407) or CASP on T2 or T4. Two new
  training seeds get 435 and 444 on T2 and 150 and 157 on T4, and both keep
  both guards. On a second backbone, `siglip2-so400m-384`, CASP gets 412 of
  491 on T2 against 377 (p 1.0e-4) and 169 of 450 on T4 against 108 (p
  5.7e-8). The base scores come from its Phase 6 re-run; phase 5 step A
  recorded 378 on T2 for the same encoder. Both guards hold there too, with
  larger drops: ImageNet-1k top-1 is 83.83 against 84.20, and Flickr30k R@1
  is 82.96 against 83.74. That is one seed. Six ablations each remove one component or, for the standard
  LoRA arm, several. None differs from `casp-r1` on T2 (p 0.080 or higher),
  so no single component is shown to be necessary. On T4 only the arm
  without distillation differs, and it scores higher (168, p 0.026,
  unadjusted). The ablations use one seed and 400 steps, so they cannot rule
  out small effects.
- **Phase 7, Stage 7C (post hoc, rules committed before the run).** A
  standard LoRA recipe without the CASP components gets 434, 434 and 441 of
  491 on T2 with three new seeds: 29.3 items more than the frozen base (95%
  interval over seeds 19.3 to 39.4), with the retention caps held. No
  difference from CASP is shown (-2.7 items, -12.5 to 7.2), and equality is
  not shown either. The same holds between standard LoRA and the same recipe
  with a loss that contrasts one wrong number instead of nine captions (0.0,
  -18.9 to 18.9).
  - On PixMo-Count, which no training or selection step uses, standard LoRA
    gains 150 of 962 items (116.5 to 184.2; 44.9% to 60.5%). The set is not
    new to the project: Phase 3 scored its test split on other frozen models
    and used its validation split to calibrate them.
  - Per-number offsets on the frozen base do not explain the gain: they
    lower its T2 score to 393.
  - The T1 and T3 gains hold under five caption wordings that no training
    batch uses.
  - On T4, part of the gain needs no image. With the average image in place
    of the real one, `casp-r1` keeps 17 of its 34 extra items and standard
    LoRA seed 1 keeps 25 of 44. By the committed rule, T4 is therefore not a
    headline result. T2 shows no such text prior.
  - `qwen3-vl-embedding-2b`, an embedding model built on a vision-language
    model and added after the audit, gets 343 on T2 and 116 on T4, below the
    frozen base.
  - Seeds 2 and 3 and the second loss started only after a check of seed 1
    whose limits were fixed before the run (`gate.json`).
- **Phase 7, Stage 7E (post hoc, rules committed at `feb5898` before the
  run).** The same standard LoRA recipe (balanced counts, CC3M InfoNCE
  replay, decoupled WiSE-FT merge; 12 arms across 3 seeds per group) is
  tested on OpenAI CLIP ViT-L/14 (`l14-openai`) and DFN-2B CLIP ViT-L/14
  (`dfn-l14-dfn2b`), with ablations removing count balancing (`nat`) and
  removing CC3M replay (`norep`) on `l14-openai`:
  - **OpenAI CLIP ViT-L/14 core (`gain_within_caps`).** Over three seeds,
    T2 rises from 155 to 227, 217 and 223 of 491 (mean 222.3, +67.3 items,
    95% CI [54.8, 79.8]; MAE 1.631 to 0.952; within-1 59.9% to 77.1%),
    beating the preset `vismin-l14` comparator (201) by +21.3 items
    [8.8, 33.8]. That score came from a loader with the wrong activation:
    with the one of the model card the same weights reach 226
    (`results/phase7-stage7f/vismin.json`), so there is no advantage on T2.
    PixMo-Count rises from 274 to 349, 338 and 351 of 962 (mean 346.0,
    +72.0 [54.6, 89.4]; MAE 1.805 to 1.338). T4 rises from 77 to 114, 104
    and 111 of 450 (mean 109.7) with blind gains of 11/37, 8/27 and 15/34
    (`t4_stays`), and unseen T1/T3 wordings hold (`robust`). All retention
    caps hold (IN-10k 75.60% to 76.01% vs 75.96%; IN-50k seed 1 75.326% vs
    75.546%; Flickr30k 73.30% to 73.58% vs 64.92%). Ten-fold CV per-number
    offsets on the frozen base explain only 7.4% of the T2 gain (160 vs
    222.3).
  - **Count-balance ablation (`balance_helps_raw_only_unresolved`).**
    Replacing balanced batches with natural count frequencies (`nat`, T2
    196, 191, 182; mean 189.7; all caps held) cuts raw T2 by 32.7 items
    [18.1, 47.2] (Holm p = 0.0082, 48.5% of the total gain). Under 10-fold
    CV per-number offsets, `nat` rises to 206.3 vs 224.7 for `core` (+18.3,
    95% CI [-16.0, 52.7], Holm p = 0.187, unresolved).
  - **Replay ablation (`replay_protects_retention`).** Dropping CC3M
    InfoNCE replay (`norep`, T2 216, 220, 209; mean 215.0) leaves counting
    unresolved (+7.3 items, Holm p = 0.167) but breaks ImageNet retention:
    `core` stays higher by +2.28 pp on IN-10k (Holm p = 0.0028) and
    +6.85 pp on Flickr30k (Holm p = 0.0015), while `norep` fails both the
    IN-10k and IN-50k drop caps. It still passes the Flickr30k cap.
  - **DFN-2B CLIP ViT-L/14 boundary condition (`no_gain_shown`).** On
    `dfn-l14-dfn2b`, PixMo-Count still gains +71.0 items (317 to 390, 369,
    405; `transfers`), but T2 does not show a reliable gain (309 to 306,
    319, 322; mean +6.7 [-14.5, 27.8]) and all three retention caps fail
    (IN-10k 74.58% to 78.17% vs 82.12%; IN-50k seed 1 74.41% vs 81.41%;
    Flickr30k 67.60% to 71.44% vs 75.34%), even though CC3M `D_ret` rises
    from 67.7% to between 72.5% and 75.2%, so the development guard does
    not see the losses. T4 also fails the image-blind rule
    (`t4_leaves_abstract`: seed 1 keeps 19 of 27 gained items without the
    image). A mismatch between CC3M replay and the DFN-2B pretraining data
    is one possible cause; no arm isolates it.

Every result before Phase 3 uses one stimulus seed, null bands of 100
samples and a single real-image benchmark. The diagnostics in
`results/diagnostics/` are correlations across ten models, not causal tests.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The runs below
used an 8 GB RTX 4070 laptop GPU.

```bash
uv sync                                 # CUDA 13.0 torch (default)
uv sync --group cpu --no-group cu130    # CPU-only alternative
uv run --no-sync pytest                 # offline tests
```

If CUDA runs out of memory, add `--batch-size 32`. Without a GPU, use
`--device cpu`.

## Reproduce

Run these from the repository root, in this order:

```bash
uv run --no-sync clipfam fetch --weights --model all   # B/32 LAION-400M and the samples-seen ladder
uv run --no-sync clipfam fetch --number                # B/32 OpenAI
uv run --no-sync clipfam fetch --replication           # B/16, L/14 and SigLIP checkpoints
uv run --no-sync clipfam fetch --countbench            # pinned CountBenchQA shard
uv run --no-sync clipfam stimuli                       # 7,200 dot arrays in data/stimuli/
uv run --no-sync clipfam number --device cuda
uv run --no-sync clipfam number-replication --device cuda
uv run --no-sync clipfam countbench --device cuda
uv run --no-sync clipfam diagnostics --device cuda
uv run --no-sync clipfam figures --out reports/figures
```

On the laptop, `number` takes about 12 minutes once embeddings are cached,
and `number-replication` takes about 44 minutes. The earlier studies run
with `clipfam fetch --all` followed by `pilot`, `ladder`, and
`fetch --gates` followed by `gates`.

Phase 3 tests whether the number axis generalizes to two new real-image
benchmarks across 18 checkpoints. Its rule was committed before any of its
data was fetched:

```bash
uv run --no-sync clipfam fetch --phase3                # new checkpoints, OWLv2, PixMo, TallyQA (about 18 GB)
uv run --no-sync clipfam stimuli --seed 1 --out data/stimuli-s1
uv run --no-sync clipfam stimuli --seed 2 --out data/stimuli-s2
uv run --no-sync clipfam covariates --device cuda
uv run --no-sync clipfam phase3 --model all --device cuda
```

`fetch --phase3`, `covariates` and `phase3` stop before any embedding when
the PixMo rows do not match the official table or the TallyQA scan does not
keep the expected questions. `phase3` writes `decision.json` only once all
18 decision checkpoints have run at seed 0.

Phase 4 asks whether the frozen caption direction orders counts of two or
more on two fresh, count-balanced benchmarks (`coco-fresh`, `pixmo-points`)
across the same 18 checkpoints, and where "one" falls. Its rule was committed
before any of its data was fetched; the run sequence is:

```bash
uv run --no-sync clipfam phase4-reference                # step 1: commit results/phase4-reference/
uv run --no-sync clipfam fetch --phase4                  # step 2: tables, COCO range reads, PixMo URLs, manifests
uv run --no-sync clipfam fetch --phase4 --replay         # step 3: after the audit, gates G1 and G4
uv run --no-sync clipfam phase4 --model all --device cuda  # step 4: gates G2, G3 and G5
```

`fetch --phase4` refuses every other fetch option set away from its
default (`--run`, `--seed`, `--model` and `--device` included), and its
two options are not
listed by `fetch --help`. `phase4` refuses to run until the replay has
written `results/phase4-fetch/freshness.json` for the committed manifests,
and it writes `decision.json` only once all 18 decision checkpoints have a
record. [docs/reference.md](docs/reference.md#phase-4-one-versus-many)
describes every gate and output.

Each command documents its options with `--help`. Most commands accept
`--seed` and `--run`; a new run name keeps older results.
[docs/reference.md](docs/reference.md) describes the inputs, options and
output fields of every command.

## Outputs

- `results/<run>/summary.md` opens with the verdict and lists every failed
  condition. The rule evaluation itself is in `decision.json` (`pilot.json`
  for the P2 pilot and `gates.json` for the gates). The diagnostics have no
  verdict.
- `results/<run>/<model>.json` holds the metrics, together with the seeds,
  package versions, Git SHA and whether the working tree was dirty. The
  Phase 4 records are the exception: they carry no Git SHA or package
  versions, and the run commit (`41866d2`) is stated in
  [docs/reference.md](docs/reference.md#phase-4-results).
- The decision thresholds are constants in `src/clipfam/report.py` (P2
  pilot) and `src/clipfam/analysis/` (`gates.py`, `number.py`,
  `countbench.py` and `phase3_decision.py`). Each was committed before the
  run it decides.
- `cache/<model>/` stores embeddings, so a rerun skips inference. Set
  `CLIPFAM_RESULTS_DIR` to write results somewhere else.
