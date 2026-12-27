# Command reference

Detailed inputs, options and output fields for every `clipfam` command. The [README](../README.md) gives the overview and the run order; `clipfam <command> --help` lists each command's options.

Run the commands from the repository root. On an 8 GB RTX 4070 laptop, start with the default batch sizes. If CUDA runs out of memory, add `--batch-size 32` to the affected command. Use `--device cpu` on CPU-only installs. All commands except `stimuli` and `figures` accept `--run`, and all except `figures` accept `--seed`; use a new run name to keep older results when changing settings.

## P2 pilot and ladder

Start with the downloads and the small integration check. Do not interpret
the smoke decision as a full-pilot result.

```bash
uv run --no-sync clipfam fetch --all
uv run --no-sync clipfam smoke --device cuda
```

When ready to run both days on the full data, use `pilot`. It produces the
automatic decision in `results/pilot/summary.md`. The ladder runs separately.

```bash
uv run --no-sync clipfam pilot --device cuda
uv run --no-sync clipfam ladder --device cuda
```

To inspect the days separately without producing a decision, use
`clipfam seen` and `clipfam known`. Each command defaults to its own result
directory. Day 1 evaluates all three count kinds and prompt variants. Use
`--count-kind` and `--template` with `seen` to run one combination, or
`--grouping supersense` for lexical groups instead of source datasets.
To populate embedding caches without running statistics, use
`clipfam embed-text` or `clipfam embed-images` with the same device and
model options. A rerun reuses matching embedding caches but recomputes
its statistical results.

## Exposure gates

Two pre-registered gates decide between continuing with P2 prime (label-free
exposure estimation) and moving to P3. Fetch their extra inputs once, then
run both gates:

```bash
uv run --no-sync clipfam fetch --gates
uv run --no-sync clipfam gates --device cuda
```

`fetch --gates` downloads the caption (`lowercased`) count files of CC12M,
YFCC-15M and LAION-400M for the nine datasets counted in all three (27 small
files) and the two RN50 checkpoints trained on CC12M and YFCC-15M (about
400 MB each). The gates also need the pilot counts and the B/32 LAION-400M
checkpoint from `fetch --all`. `gates` accepts `--device`, `--seed`, `--run`
(default `gates`) and `--batch-size`, and writes:

- `wordfreq.json`, gate A, on the primary text setting (B/32 LAION-400M,
  `integrated_tlemmatized_i0.7`, `photo`, ridge, leave-one-dataset-out). It
  reports the within-group Spearman of wordfreq's Zipf frequency alone and
  the partial Spearman of the held-out direction after all pilot controls
  plus `word_frequency` and `has_word_frequency`. It passes if that partial
  Spearman is at least 0.15 and the direction's within-group Spearman
  exceeds the absolute within-group Spearman of word frequency.
- `specificity.json`, gate B. The matrix R holds the held-out within-group
  Spearman of each model (rows) against each corpus's counts (columns), on
  the concepts counted in all three corpora, grouped by their LAION-400M
  dataset. D is the diagonal mean minus the off-diagonal mean, with a 95%
  interval from 1,000 resamples of concepts within groups. The out-of-fold
  scores stay fixed, so fit variance is not resampled. It passes if the
  interval's lower bound is above 0 and every row and column maximum of R
  is on the diagonal.
- `gates.json` and `summary.md`, with the decision: "continue with P2
  prime" only if both gates pass, otherwise "move to P3", listing every
  failed condition. The thresholds are constants in
  `src/clipfam/analysis/gates.py`.

## Number axis stimuli

The number axis pilot (P3) measures whether both CLIP towers hold one
approximate number axis. Its image stimuli are generated locally with PIL
and NumPy, with no external assets:

```bash
uv run --no-sync clipfam stimuli
uv run --no-sync clipfam fetch --number
```

`stimuli` writes the 7,200 PNGs of the full grid (20 values of N, 9
size and spacing cells, 8 shapes, 5 replicates) and `manifest.jsonl` to
`data/stimuli/`. Each manifest line holds the image's `file`, its parameters,
the nominal geometry, the measured ink area, convex hull area and density,
and the SHA-256 of the PNG. A rerun skips every image whose PNG exists and
matches its manifest hash, and rewrites the rest. Options: `--seed` (default
0) and `--out` for another directory. It writes no `results/` step. On
the laptop the full grid takes about 4 minutes and 50 MB, and a rerun over
an intact directory takes under 20 seconds.

`fetch --number` downloads the pinned B/32 `openai` checkpoint (about
605 MB), a reported model of the pilot that stays out of `--model` choices,
`fetch --all` and the ladder.

Then run the measurements and the pre-registered rule:

```bash
uv run --no-sync clipfam number --device cuda
```

`number` reads the stimuli from `data/stimuli/` (`--stimuli` for another
directory). Before any model runs it checks every PNG against its manifest
hash, also when the embeddings are cached, and fails if the manifest or a
PNG is missing, a PNG does not match its hash, or no stimulus shape is a
caption shape noun. Every checkpoint embeds the bytes read for that check,
so each PNG is read once per run. By default (`--model all`) it measures five checkpoints: the decision
model B/32 LAION-400M, the B/32 `openai` checkpoint and the three ladder
checkpoints, which are reported only. `--model` picks one of them. It also
accepts `--device`, `--seed`, `--run` (default `number`) and `--batch-size`.
Image and caption embeddings are cached in `cache/<model>/`, so a rerun
skips inference. It writes to `results/number/`:

- `<model>.json` per checkpoint. `primary` holds rho_I, rho_X, rho_T, tau
  and c. Then M1 (`image_reader`, N 1..10, within shape, secondary folds
  leave one size and spacing cell out), M2 (`text_reader`, count captions
  with N 1..10, groups noun and format, controls token count, numeral Zipf
  frequency and raw norm, also without N = 1), M3 and M4 (`shared_axis`,
  `transfer`, object-noun captions only, difference of means primary and
  ridge secondary, with the plural and label-context comparisons), M5
  (`scale`, both towers, N 1..10 and the wide range), M6 (`zero_shot`) and
  C5 (`readout`).
- M6 classes, fixed before any run: for each shape and each N in 1..10, the
  renormalized mean of the unit embeddings of the 12 count captions (6
  templates, digit and word) with that shape noun. Counting runs per shape;
  `pooled` weights top-1 and mean deviation by image count and averages the
  within-shape Spearman.
- `readout` places each approximate phrase on the image-calibrated axis: the
  per-N image centroids (N 1..10) along the caption direction w_txt. A
  phrase's mean projection gives `interpolated_n` (log-linear between
  centroids, `null` outside them or when they are not increasing) and
  `log_fit_n` (from the log fit of the centroids). It is reported under the
  three gap arms of the calibrated transfer (`none`, `centered`,
  `centered_zscored`); phrases take the centering and scaling of the object
  count captions that fit w_txt. Without a gap correction the phrases fall
  outside the image centroids.
- `decision.json` and `summary.md`, only when the run includes both the
  decision model and `openai` at run and stimulus seed 0. The rule uses the
  N 1..10 arrays only. The summary leads with the decision (kill, hold or
  continue) and lists every failed condition with its detail. The
  thresholds are constants in `src/clipfam/analysis/number.py`.

## Number axis replication

A pre-registered replication tests the same M1 to M6 number-axis pipeline on
five unseen checkpoints spanning three model families (`b16`: ViT-B/16
LAION-400M e32 and OpenAI; `l14`: ViT-L/14 LAION-400M e32 and OpenAI;
`siglip`: SigLIP ViT-B/16 WebLI). Fetch the replication checkpoints and pinned
Hugging Face tokenizer assets for SigLIP, then run the replication:

```bash
uv run --no-sync clipfam fetch --replication
uv run --no-sync clipfam number-replication --device cuda
```

`number-replication` uses the same verified `data/stimuli/` grid (`--stimuli`
for another directory) and supports `--model` (`all` by default or one of the
five replication checkpoints), `--device`, `--seed`, `--run` (default
`number-replication`) and `--batch-size`. It writes `<model>.json` to
`results/number-replication/`, plus `decision.json` and the decision header in
`summary.md` when all five checkpoints run at run and stimulus seed 0. Each
checkpoint is evaluated independently on K1 to K5 and C1 to C3
(`decide_number_model`, without `C4_openai`), then aggregated across families:
**kill** (`RK1`) if fewer than 3 of 5 survive K1 to K5; **continue** if `RK1`,
`RC1_models` (at least 3 of 5 pass K1 to K5 and C1 to C3) and `RC2_families`
(continuing checkpoints span at least 2 of the 3 families) all pass;
otherwise **hold**.

## Real-photograph transfer, diagnostics, and figures

To evaluate zero-leakage transfer of the synthetic-caption number axis to real
photographs (`vikhyatk/CountBenchQA`, 491 images, counts 2 to 10) and evaluate
`AxisCount` reranking across all ten checkpoints (four
families: `b32`, `b16`, `l14`, `siglip`), fetch the pinned CountBenchQA shard
and run `countbench`:

```bash
uv run --no-sync clipfam fetch --countbench
uv run --no-sync clipfam countbench --device cuda
```

`countbench` fits `w_txt` strictly on synthetic `captions.OBJECT_NOUNS`
captions (`N = 1..10`) without touching CountBenchQA images or captions,
reusing existing synthetic caption caches from `number` and
`number-replication`. It writes `<model>.json` to `results/countbench/` with
real-photo transfer (`difference_of_means` primary, `ridge` secondary),
null bands, plural control, a 5-fold stratified image reader (a reference, not an upper bound), and
five zero-label counting methods (`baseline`, `gap_centered`, `axis_log`,
`axis_linear`, and `rerank_log` at pre-registered `alpha = 0.5` plus alpha
grid), with paired 95% bootstrap CIs and random-direction reranking nulls.
When all ten checkpoints run at seed 0, it writes `decision.json` and the
verdict header in `summary.md` (`continue`, `transfer_only`, or `kill`).
`axis_log`, `axis_linear` and `rerank_log` z-score the image projections over
the evaluation images and map them onto evenly spaced candidate counts, so they
use evaluation-set statistics and assume counts spread roughly evenly over 2 to
10 (CountBenchQA has 44 to 60 images per count). The random-direction
reranking null sits above the zero-shot error in every model, so the verdict
of the AxisCount gate (named `CB_repair` in the committed record) rests on the
paired bootstrap interval. The gate name is not a claim: AxisCount is a
transductive result under uniform counts and offers no counting repair.

To run mechanistic diagnostics on cached number-axis embeddings (digit vs word
scale decomposition, difference-of-means vs ridge geometry, and
leave-one-number-out text-reader breakdown) and render the five publication
figures (300-DPI PNG and vector PDF) from committed result JSONs:

```bash
uv run --no-sync clipfam diagnostics --device cuda
uv run --no-sync clipfam figures --out reports/figures
```

`diagnostics` writes `<model>.json` and `summary.md` to `results/diagnostics/`
using `--stimuli` (default `data/stimuli/`) and `--model` (`all` or one of the
ten checkpoints). `figures` reads `results/number/`,
`results/number-replication/`, `results/countbench/`, and
`results/diagnostics/` (override with `--results`) and writes no `results/`
step.

## Phase 3: number-axis generalization

Phase 3 asks whether the frozen caption direction still ranks object counts
on two new real-image benchmarks (`pixmo-test`, `tallyqa-simple`) across 18
checkpoints in 7 lineages, and whether a calibration that reads no test-set
statistic turns that ranking into better counting. Its rule and constants
live in `src/clipfam/analysis/phase3_decision.py`, committed before any new
data was fetched. CountBenchQA is a development set here: it is reported,
never decided on.

```bash
uv run --no-sync clipfam fetch --phase3
```

`fetch --phase3` downloads, cache-first, the eight new checkpoints (SigLIP 2,
MetaCLIP, DFN, EVA-02), the CounterCurate pair (exploratory), the OWLv2 base
detector, the PixMo-Count mirror (test and validation), five TallyQA shards,
the official PixMo table and the CountBenchQA shard, about 18 GB in all. It
then runs two integrity gates and stops with an error, before any embedding,
when either fails:

| Gate | Requirement |
| --- | --- |
| PixMo | All 464 test and 501 validation mirror rows match a row of the official `allenai/pixmo-count` table on `image_sha256`, `count` and `label`, with no duplicates. Only those three columns are read. |
| TallyQA | The scan considers exactly 22,262 simple questions with an answer in 1..10, and the noun-phrase rule keeps at least 93 percent of them. |

`fetch.json` lists the files under `assets` and, under `phase3_integrity`,
the scan counts of each benchmark (with `hash_mismatches`: PixMo rows whose
image bytes differ from the stored hash, which are kept and flagged) and, for
the two PixMo splits, the row check (`rows`, `matched`, `official_rows`). The ten earlier checkpoints come from `fetch --number`,
`fetch --replication` and `fetch --weights --model all`.

```bash
uv run --no-sync clipfam covariates --device cuda
```

`covariates` reruns both gates, then writes `countbench.json`,
`pixmo-test.json` and `tallyqa-simple.json` to `results/phase3-covariates/`
(`--run` changes the folder, `--batch-size` the detector batch, default 4).
The `pixmo-val` calibration pool gets no covariates. Per image hash it
records:

| Field | Meaning |
| --- | --- |
| `det_count` | OWLv2 boxes for the query "a photo of {singular noun phrase}" with score at least 0.2, after NMS at IoU 0.5 |
| `item_area` | Median kept box area over the image area; `null` without a box |
| `total_area` | Share of a 256 by 256 grid covered by the kept boxes |
| `n_objects` | Boxes with objectness at least 0.3 after NMS, whatever the query |
| `mean_gradient`, `jpeg_bpp` | Sobel gradient and JPEG bits per pixel at a longer side of 512 |

The detector fields are keyed by score threshold: `0.2` decides, `0.1` and
`0.3` are the sensitivity analysis. `instrument` holds Spearman(`det_count`,
N): below 0.50 the detector is not a valid instrument on that benchmark, so
T4 is "not assessable" there and counts as not passed.

```bash
uv run --no-sync clipfam stimuli --seed 1 --out data/stimuli-s1
uv run --no-sync clipfam stimuli --seed 2 --out data/stimuli-s2
uv run --no-sync clipfam phase3 --model all --device cuda
```

`phase3` reads the covariates of the default `phase3-covariates` run (it
stops when one is missing), reruns both gates, and measures each checkpoint
into `results/phase3/<model>.json`. `--model` takes one of the 18 decision
checkpoints, one of the two CounterCurate context checkpoints, or `all`
(default). `--stimuli-root` (default `data`) must hold `stimuli`,
`stimuli-s1` and `stimuli-s2`, each with the manifest of its own seed.
`--seed` sets every random stream; only seed 0 feeds the decision, so give
seeds 1 and 2 their own `--run`: a seed other than 0 with the default
`--run phase3` stops with an error before any measurement. The JSON's
`metrics` holds:

| Key | Content |
| --- | --- |
| `settings` | The sample sizes, which must equal the pre-registered ones |
| `direction` | Caption counts of w, `w_AA` and `w_BB`, their cosines and the two held-out text readings |
| `calibrations` | R0 (captions), R1 (stimulus seed 0), R2 (the `pixmo-val` pool) and the R3 draws (k = 4) |
| `synthetic` | Per stimulus seed: rho_T on the dot arrays, its three null bands and R1; the seed aggregation |
| `benchmarks` | Per evaluated benchmark: P1 detail (within-category rho, bands, plural comparison, partial Spearman with its sensitivity, T4) and P2 detail (B1, B2 and B4 metrics; per rung MAE, top-1, paired intervals and the permuted-projection null) |
| `pool_scan` | Scan counts of the `pixmo-val` pool, with its `hash_mismatches` flag count |
| `decision_inputs` | `p1`, `p2` and `p3`: exactly the inputs of `decide_phase3` |

Before any measurement `phase3` allocates one tensor on `--device`; when
that fails (for example `--device cuda` without a usable GPU) it stops with
the error and writes nothing.

A checkpoint whose weights cannot be loaded or embedded does not stop the
run: its JSON holds only `model`, `seed` and `load_failed`
("<ExceptionType>: <message>"), the error is logged, and the next
checkpoint follows. Once every checkpoint has run, the command exits 1 and
names the failed ones; a later run that succeeds replaces the record.
Failures of the machine rather than the checkpoint never become a record
and stop the run with their own error: download failures, analysis errors,
any `OSError` (network, disk, cache) and CUDA out-of-memory errors. A
checkpoint that already has a measured JSON in the same run at the same
seed keeps it: a later load failure is treated as environmental and stops
the run with the original error.

Image embeddings are cached per benchmark and the class embeddings of the
`single` and `ensemble` prompts per benchmark (not the 10 raw texts); the
caption embeddings share the cache of the `number` commands.

After each `phase3` run the command checks `results/phase3/`: once all 18
decision checkpoints have a JSON measured at seed 0 (the two context
checkpoints never count), it applies the pre-registered rule and writes
`decision.json` (`decision`, `transfer`, `repair`, `reasons`, `failed`,
`conditions`, `models`, `failures`, `t4`, `strong_share`, `sign_tests`,
`settings`; `inputs.instrument_rho` holds Spearman(`det_count`, N) per
decision benchmark and `inputs.load_failed` the checkpoints with a
`load_failed` record). A `load_failed` record at seed 0 counts as present
and fails every condition (design section 6); the thresholds stay at 12 of
18 checkpoints and 5 of 7 lineages. Each measured checkpoint stores the
instrument record it read per benchmark (`benchmarks.<bench>.p1.instrument`);
when that differs from the current covariates on a decision benchmark, the
decision stops with "<model> was measured with other covariates on
<bench>; rerun it". `summary.md` opens with the verdict, then the transfer
and repair verdicts, every listed reason, the sign tests and every failed
per-checkpoint test. When the detector is not a valid instrument on a
benchmark, the cause ("instrument invalid, Spearman(det_count, N) = x") is
its own failed condition, apart from checkpoints whose partial Spearman
fails on the axis. While a decision checkpoint is missing or was measured
at another seed there is no verdict, and a `decision.json` left from an
earlier state is removed.

Beside every `decision.json` the command writes `secondary.json`, the
secondary labels of design section 7, which never enter the verdict; like
`decision.json`, it is removed while no decision exists. It counts
per-checkpoint flags over the 18 decision checkpoints on `pixmo-test` and
`tallyqa-simple` only (`countbench` is development only); a `load_failed`
record counts as failing every condition (`load_failed`). `missing` names
absent checkpoints for callers of `secondary_labels`; the command writes
the file only once all 18 are present, so there it is empty. `s1` gives, for `axiscount_nt` and for `axis_only`, the
checkpoints whose `label_efficient` flag is set per benchmark and the label
"axis more label-efficient" when at least 12 of 18 hold it on both. `s2`,
labeled transductive, gives per benchmark "survives the matched baseline"
and "prior-dependent" at 12 of 18 from the per-checkpoint `s2` flags; on
`tallyqa-simple` "prior-dependent" reads its own distribution `tally` only
(`prior_dependent_priors`). `s4` tallies the R5 scale labels of the fixed
direction (`log`, `linear`, `indeterminate`, "magnitude beyond covariates",
and `no_result`) per format and range, since the scale is measured on
captions and has no benchmark; `s5` tallies the "N-dominant" label per
benchmark. Neither has a threshold, and the R3 strata stay in each
checkpoint JSON. `exploratory.countercurate` compares the CounterCurate
fine-tune `b32-laion2b-countercurate` with its base `b32-laion2b-s34b`
(fine-tune minus base) on the synthetic `rho_t` of stimulus seed 0 and, per
evaluated benchmark, on `rho_wc` and the MAE and top-1 of B1, B2, B4,
`axiscount_nt` per rung and T1 (marked transductive). Without a seed-0
measurement of both under the decision's settings and covariates it is
`missing`, naming the checkpoint to rerun, and blocks nothing. `summary.md` adds a
"Secondary (no gate)" section after the decision text with these counts and
S6, the share of checkpoints with `rho_wc` at least 0.50 per benchmark (from
`strong_share`).

Licenses: MetaCLIP weights are CC-BY-NC-4.0 and DFN weights are under the
Apple AMLR license (research use only); the PixMo and TallyQA mirrors declare
no license. The repository commits only result JSON derived from them.

Each checkpoint JSON also holds `methods`, which feeds no verdict.
`methods.context` holds the published Paiss et al. CountBench rows (context
only, never compared). `methods.benchmarks.<bench>` holds, for each evaluated
benchmark, metric rows (top-1, MAE, macro MAE, per-count MAE and
`prior_mae`, the prior-weighted MAE under each prior of `priors`) for
`const_mode` and `const_median` (`references`), B1, B2 and B4
(`baselines`), `axis_only` and `axiscount_nt` per rung R0 to R3
(`rungs`), the R3 axis methods and the ridge probe L1 at k = 1, 2, 4, 8
and 16 labeled pool images per count (100 draws each, from the k-shot
stream, so k = 4 repeats the decision's draws) and on all pool images
(`kshot`, key `all`), the logistic probe L2 on all pool images
(`logistic_probe`), and the prior-aware tier under the benchmark's own count
distribution (`prior_aware`, R0, R1 and R3). `pixmo-test` and `countbench`
are scored under the four priors `uniform`, `small_heavy`, `large_heavy`
and `tally`; `tallyqa-simple` under its own distribution (key `tally`) and
`uniform`. These priors apply to the `baselines`, `rungs`, `kshot` and
`logistic_probe` rows. The `references` and `prior_aware` rows are built
from the benchmark's own count distribution and are scored only under it:
their `prior_mae` is empty on `pixmo-test` and `countbench` and holds only
`tally` (its own distribution) on `tallyqa-simple`. The prior-aware tier
uses the ensemble scores as `s_base`. A k-shot prediction's error is
averaged over draws per item. `sample_efficiency` gives, per k, the paired
image-level interval of the MAE of `axiscount_nt` (and of `axis_only`) at
R3 minus that of the probe, and `label_efficient` when every interval at
k = 1, 2 and 4 lies below 0. That flag is one checkpoint's input to the S1
label; the label itself ("axis more label-efficient": 12 of 18 checkpoints
on both decision benchmarks) is computed across checkpoints in
`secondary.json` (`s1`), and `countbench` is development only. A k that the pool cannot supply
is `null`; on the 501-image pool every k is available.

Each checkpoint JSON also holds two blocks that no verdict reads.
`transductive` has one entry per evaluated benchmark, labeled
`"transductive"`: T1 `axiscount_transductive`, T2 `zs_prior_matched` and T3
`zs_column_z` read statistics of the evaluated items, so they are never a
general training-free counting repair. It gives their metrics on the full
sample, then under each prior (`pixmo-test` and `countbench`: `uniform`,
`small_heavy`, `large_heavy`, `tally`, each over 200 thinned subsamples from
stream 7; `tallyqa-simple`: `uniform` thinned and `tally`, its own
distribution, unthinned) the subsample-averaged top-1 and MAE of T1 to T3 and
of B2 on the same masks, and the paired intervals of T1 - T2 and T1 - B2
(MAE, items pooled over masks, images resampled). `s2` holds the
per-checkpoint flags `survives_matched` and `prior_dependent`, and
`alpha_sweep` the exploratory sweep of T1 over the committed alpha grid.
`countbench_robustness` is exploratory: on all 491 CountBenchQA rows with the
Paiss swap captions it reruns the committed transfer (difference of means) and
counting margins with 1,000 null samples and bootstrap resamples, reusing the
`countbench` command's embedding caches. Its `methods` map names each counting
field: only `baseline` (B0 `zs_swap`) is not transductive; `gap_centered`,
`axis_log`, `axis_linear`, `rerank_log` (T1 with the swap) and every
`alpha_sweep` entry read statistics of the evaluated rows and are labeled
transductive. A countbench shard without the Paiss caption column `text`
stops the run with an error. It never rewrites
`results/countbench/decision.json`.

Each checkpoint JSON also holds two blocks that feed no verdict (secondaries
S4 and S5, and the exploratory noun-overlap split). `confounds` has, per
evaluated benchmark and at detector threshold 0.2: `dominance_ols`, the OLS
of z(p) on z(log N), z(log item_area), z(n_objects), z(mean_gradient),
z(jpeg_bpp) and category indicators, with 1,000 image-level bootstrap
intervals and `n_dominant` ("N-dominant") when |beta_logN| is the largest in
at least 95 percent of resamples; `strata`, the within-category rho inside
terciles of `item_area` and of `n_objects`; `differing_counts`, the share of
images whose items carry different counts (one axis value per image cannot
separate them) and, on those items, the top-1 rate and MAE of exactly
these methods: B1, B2, B4, `axis_only` and `axiscount_nt` at rungs R0 to R3
(R3 at k = 4, averaged over its draws), the ridge probe L1 at k = 4
(`kshot_probe_4`) and on all pool images (`kshot_probe_all`), the logistic
probe L2 (`logistic_probe`), and T1 to T3, whose rows carry
`"transductive": true`; and `noun_overlap`, the within-category rho on
categories named by one of the 16 caption nouns (`object_noun`) and on the
rest (`other`). `differing_counts` does not score the axis methods at k = 1,
2, 8 and 16 or on the full pool, the `prior_aware` rows or the
`references`; its B1, B2 and B4 are the `methods` block's `baselines`
(`zs_single`, `zs_ensemble`, `zs_pool_debiased`). `scale` holds the 1..100 scale on one fixed direction:
`fixed` (directions fit on nouns half A and half B over N in 1..10, read on
the other half over 1..100, with per-format fits and labels on 1..10, 1..100
and 11..100), `full_range` (control a, directions fit over 1..100) and
`image` (control b, per stimulus seed 0, 1 and 2: the dot arrays of every N
on w and on the held-out image direction, with log Sz and log Sp as
covariates). Its `tokens` covariate is the mean token count of the numeral
over its captions under the checkpoint's tokenizer: the bare count where
the numeral opens the caption, and elsewhere the tokens it adds after a
word (tokens of "a N" minus tokens of "a"). For tokenizers that split on
whitespace or add a dummy prefix (CLIP, EVA02, SigLIP) this is the count
of the numeral alone; SigLIP2's tokenizer has no dummy prefix, so a number
word can count fewer tokens inside a caption, and every digit numeral one
more (the word-start marker before a digit is its own token), a shift
within the digits format that the per-format intercept absorbs. `zipf`
comes from `wordfreq`.

## Phase 3 results

The pre-registered run is in `results/phase3/`: the 20 checkpoint JSONs (the
18 decision checkpoints and the two CounterCurate context checkpoints),
`decision.json`, `secondary.json` and `summary.md`. The covariates are in
`results/phase3-covariates/`. Every file was written by code `9638930`
(`git_dirty` false) at seed 0 on `cuda`, a Colab L4 GPU.
`inputs.load_failed` is empty: no checkpoint failed to load. Before the
run, the slow tests ran on the same machine with one test deselected,
`test_phase3_measures_one_checkpoint_on_cuda_with_32_images`. Its 32-image
limit leaves a calibration pool too small for the 5-fold stratified
cross-validation of the logistic probe. That is an artifact of the test's
size, fixed in a separate pull request; the run used the full 501-image
`pixmo-val` pool (`pool_scan.items`).

The decision is **kill**: transfer `not_replicated`, repair `none`. Each
condition, as `decision.json` (`metrics.conditions`) states it:

| Condition | Result | Key numbers |
| --- | --- | --- |
| P1 instrument, `pixmo-test` | fail | Spearman(`det_count`, N) = 0.366, minimum 0.50: T4 is not assessable and counts as not passed |
| P1 count, `pixmo-test` | fail | 0 of 18 checkpoints across 0 of 7 lineages (minimum 12 and 5); T4 not assessable in 18; no other test fails |
| P1 random intercept, `pixmo-test` | pass | mu = 0.067 (se 0.005, df 6), one-sided p = 3.42e-06 |
| P1 instrument, `tallyqa-simple` | fail | Spearman(`det_count`, N) = 0.434, minimum 0.50: T4 is not assessable and counts as not passed |
| P1 count, `tallyqa-simple` | fail | 0 of 18 across 0 of 7; T1 fails in 18, T2 in 18, T3 in 2, T4 not assessable in 18 |
| P1 random intercept, `tallyqa-simple` | fail | mu = -0.385 (se 0.031, df 6), one-sided p = 1 |
| P2 R0 count, `pixmo-test` | fail | 0 of 18 across 0 of 7; C1 fails in 18, C3 in 11 |
| P2 R0 count, `tallyqa-simple` | fail | 0 of 18 across 0 of 7; C1, C2 and C3 fail in 18 |
| P2 R0 Holm | fail | p: `pixmo-test` 0.993, `tallyqa-simple` 1; rung p 1, Holm-adjusted 1 |
| P2 R1 count, `pixmo-test` | fail | 8 of 18 across 6 of 7; C1 fails in 10, C3 in 2 |
| P2 R1 count, `tallyqa-simple` | fail | 0 of 18 across 0 of 7; C1, C2 and C3 fail in 18 |
| P2 R1 Holm | fail | p: `pixmo-test` 0.00162, `tallyqa-simple` 0.997; rung p 0.997, Holm-adjusted 1 |
| P2 R2 count, `pixmo-test` | pass | 17 of 18 across 7 of 7; C1 fails in 1 |
| P2 R2 count, `tallyqa-simple` | fail | 0 of 18 across 0 of 7; C1, C2 and C3 fail in 18 |
| P2 R2 Holm | fail | p: `pixmo-test` 1.86e-05, `tallyqa-simple` 1; rung p 1, Holm-adjusted 1 |
| P2 R3 count, `pixmo-test` | fail | 9 of 18 across 6 of 7; C1 fails in 2, C3 in 9 |
| P2 R3 count, `tallyqa-simple` | fail | 0 of 18 across 0 of 7; C1, C2 and C3 fail in 18 |
| P2 R3 Holm | fail | p: `pixmo-test` 1.67e-05, `tallyqa-simple` 1; rung p 1, Holm-adjusted 1 |
| P3 | pass | 16 of 18 (minimum 12); P3 (c) fails in 2 (`b32-400m-13b`, `siglip2-b16-webli`) |

Why the verdicts follow:

- Transfer is `not_replicated` because P1 fails on `pixmo-test`, so the
  overall decision is kill. On `pixmo-test`, T1 to T3 fail in no
  checkpoint; the failing test is T4, not assessable in all 18 because the
  OWLv2 detector is not a valid instrument there (0.366 below 0.50). The
  rule counts a not-assessable T4 as not passed, so the count condition
  fails. The cause is the instrument, reported apart from the axis tests;
  nothing is re-scored, and the verdict stays kill.
- On `tallyqa-simple` the axis itself fails: `rho_wc` is below 0.30 (T1)
  and not above every null band (T2) in all 18 checkpoints, and the
  random-intercept mu is negative. The instrument is invalid there too
  (0.434).
- Repair is `none`: every rung fails its count condition on
  `tallyqa-simple` (0 of 18) and every rung's Holm-adjusted p is 1, since a
  rung's p is the larger of its two benchmarks' p values. R2 passes its
  count condition on `pixmo-test` alone, which the rule does not accept.
  Under the rule, AxisCount is a transductive result under uniform counts
  and offers no counting repair, and the real-image transfer claim stays
  restricted to CountBenchQA and is described as not replicated.
- P3 passes, but under a kill it changes nothing.

`summary.md` lists every failed per-checkpoint test with its numbers, and
the sign tests on lineage medians (reported, never decisive).

Secondary labels (`secondary.json`, no gate; none enters the verdict):

- S1 "axis more label-efficient": holds for `axiscount_nt` (`pixmo-test` 18
  of 18, `tallyqa-simple` 17 of 18) and for `axis_only` (18 and 18).
- S2, transductive: "survives the matched baseline" holds on `pixmo-test`
  (16 of 18) and not on `tallyqa-simple` (9 of 18); "prior-dependent" holds
  on both (18 and 18; `tally` only on `tallyqa-simple`, A9).
- S3 (prior-shifted and macro MAE) has no label; it is in each checkpoint's
  `methods`.
- S4: the R5 scale labels are `indeterminate` in 18 of 18 checkpoints for
  every digit range and for words over 1..10; words over 1..100 give
  `linear` 1, `indeterminate` 17 and "magnitude beyond covariates" 3; words
  over 11..100 give `log` 3, `indeterminate` 15 and "magnitude beyond
  covariates" 2.
- S5 "N-dominant": `pixmo-test` 4 of 18, `tallyqa-simple` 0 of 18.
- S6, share of checkpoints with `rho_wc` at least 0.50: `pixmo-test` 1.000,
  `tallyqa-simple` 0.000.
- The CounterCurate pair is exploratory (fine-tune minus base in
  `exploratory.countercurate`), with no label.

Disclosures:

- Amendment A11. The first fetch attempt stopped at the TallyQA gate
  (retention 0.0000, below 0.93) before any embedding: the pinned mirror
  stores the question under the "question" key of the user turn, and the
  parser read only "content" or "value". The parser was fixed to also read
  "question", and the run restarted from scratch on code `9638930`. The gate
  values, every threshold, the model set and the verdict rules are
  unchanged.
- Data-integrity gates (A7), from `metrics.phase3_integrity` of
  `results/phase3-fetch/fetch.json`. That record is stored apart because
  `fetch --phase3` rewrites `results/fetch/fetch.json` with only the Phase 3
  assets; the earlier record stays in `results/fetch/`.

  | Benchmark | Record |
  | --- | --- |
  | `tallyqa-simple` | 32,158 rows read; `rows_considered` 22,262 (required: exactly 22,262); 141 dropped by the noun-phrase rule (55 empty phrase, 79 excluded token, 7 too long); retention 0.99367 (1 - 141 / 22,262; minimum 0.93); 628 rows merged into an earlier item and 199 conflicting rows dropped, leaving 21,294 items |
  | `pixmo-test` | 464 of 464 mirror rows `matched` (official table: 540 rows) |
  | `pixmo-val` | 501 of 501 mirror rows `matched` (official table: 540 rows) |

  `matched` counts mirror rows whose stored `image_sha256`, `count` and
  `label` equal a row of the official table; only those three columns are
  read, never the image bytes.
- Every PixMo row in both splits is listed in `hash_mismatches` (464 of 464
  test rows, 501 of 501 validation rows): the SHA-256 of the mirror's image
  bytes differs from the `image_sha256` stored in the same row. By design,
  the scan keeps such a row and flags it. Items are keyed by the hash of the
  bytes actually embedded, so the link to the official table rests on the
  stored hash, count and label, not on the image bytes. The repository does
  not establish why the bytes differ.

## Phase 4: one versus many

Phase 4 asks whether the projection on the frozen caption direction ranks
object counts of 2 to 10 within categories on two fresh, count-balanced
benchmarks, and where images of one object fall. The primary benchmarks are
`coco-fresh` (COCO 2017 images read from the pinned zips) and
`pixmo-points` (PixMo-Points images, pointing annotations only); the
secondary sets `coco-prominent` and `pixmo-mixed` are reported outside the
formal claims. Its rule and constants live in
`src/clipfam/analysis/phase4_decision.py` and
`src/clipfam/phase4_registry.py`, committed before any of its data was
fetched. The run uses the 18 Phase 3 decision checkpoints at seed 0. A
failed gate stops the command with an error and never counts as a failed
claim.

The run sequence, each step resumable:

1. `clipfam phase4-reference` exports the reference directions of the 18
   checkpoints to `results/phase4-reference/` (`directions.npz` and the
   sidecar `directions.json`), which are committed before any Phase 4 data
   is fetched. A checkpoint takes Route A when its Phase 3 caption cache in
   `cache/<checkpoint>/` matches the pinned digest (`verified`), otherwise
   Route B embeds the captions again (`reconstructed`); either way its eight
   scalars must equal those of the committed `results/phase3/<checkpoint>.json`.
   Nothing is written unless all 18 succeed. Options: `--device`,
   `--batch-size`.
2. `clipfam fetch --phase4` reads the pinned tables (COCO annotations,
   Visual Genome image data, PixMo-Count and PixMo-Points, with the reference
   files kept in `data/phase4/reference/`), builds the reference inventory of
   the images Phase 3 embedded and checks that it covers the committed Phase
   3 records, then walks the cells: COCO images by range from the pinned
   zips, PixMo images from their URLs, one request per alias and no retry.
   Image bytes and one record per fetch go to `data/phase4/`, so an
   interrupted fetch resumes without repeating a recorded attempt. It writes
   to `results/phase4-fetch/` the selection log, one manifest per set, the
   reference inventory and the 100 items of the PixMo audit
   (`audit_sample.json`; the rater's judgments go to `audit.json`).
3. After the audit, `clipfam fetch --phase4 --replay` rebuilds every
   manifest from the pinned tables, the committed log and the committed
   inventory, without network access or image bytes, and applies gates G1
   and G4. It removes an earlier `freshness.json` first, and only when both
   gates pass does it write a new one, bound to the hashes of the four
   manifests. `results/phase4-fetch/` is then committed
   and no selection parameter can change.
4. `clipfam phase4 --model all --device cuda` embeds the manifest images of
   every available set per checkpoint, measures it and writes
   `results/phase4/<checkpoint>.json`. Options: `--model` (one of the 18
   checkpoints, default `all`), `--device`, `--run` (default `phase4`),
   `--batch-size`. Once all 18 records exist at seed 0 on the same manifests
   and settings it writes `decision.json`. The earlier `decision.json` and
   `summary.md` are removed before the first record is written, so a
   stopped run or a missing checkpoint leaves no verdict. With a decision,
   `summary.md` opens with the verdict, lists every failed condition with
   its numbers and names every checkpoint whose reference was
   reconstructed (Route B). A stopped run resumes from the per-checkpoint
   and per-set caches; an interrupted fetch resumes from the records in
   `data/phase4/` without repeating a recorded fetch.

`--phase4` refuses every other `fetch` option set away from its default
(`--run`, `--seed`, `--model` and `--device` included) and `--replay` requires `--phase4`. Both are left out of `fetch --help`, so the help of every
earlier command is unchanged.

| Gate | Where | Requirement |
| --- | --- | --- |
| G1 (selection) | `fetch --phase4 --replay`; `phase4` before embedding | The pre-eligible categories and quota tables are reproduced from the pinned tables, each primary manifest has at least 10 categories and exact balance, every covariate is finite, and the replay reproduces every committed manifest byte for byte. |
| G2 (bytes) | `phase4` | The SHA-256 and length of every image at embedding time equal its manifest entry; an embedding cache is keyed by the set, the manifest hash, the ordered byte hashes, the checkpoint pin and the preprocessing identifier. |
| G3 (directions) | `phase4` | The committed reference exists for all 18 checkpoints and each recomputed direction has a cosine of at least `1 - 1e-6` with it. |
| G4 (freshness) | `fetch --phase4 --replay`; `phase4` checks its record | The inventory passed its coverage check, the drop counts of F1 to F6 are recorded, and a recheck finds no manifest image matching F1 to F4 and no two different images across the four manifests that are byte-identical or within difference-hash distance 4. The record states "no detected overlap under F1 to F6". |
| G5 (models) | `phase4` | All 18 checkpoints were measured at seed 0 on both primary benchmarks; `decision.json` is never written from fewer. |

`freshness.json` holds the statement, the coverage result, the drop counts
of F1 to F6 (`phase4` refuses a record that lacks any of them), the table drops per source, the manifest hashes and the image
counts. "No detected overlap" is the limit of what F1 to F6 can show, not a
proof that no image was ever seen in training.

Phase 4 storage and time (planning estimates, on one Colab L4): about 26 to
29 GB of downloads, 3.5 to 6 hours of wall time, and 8 to 14 compute units
for the whole sequence. The URL fetch needs no GPU.

## Phase 4 results

The pre-registered run is in `results/phase4/`: the 18 checkpoint JSONs,
`decision.json` and `summary.md`. The fetch records are in
`results/phase4-fetch/`. Every file was written from a clean Linux checkout
of `41866d2` at seed 0 on `cuda`, a Colab L4 GPU, with the default batch
sizes. The Phase 4 records carry no `git_sha` or `package_versions` field
(unlike `results/phase3/<checkpoint>.json`), so this paragraph is where the
run commit `41866d2` is recorded. All 18 reference directions are
`verified` (Route A); no checkpoint was reconstructed (Route B). Gates G2, G3 and G5 held: every image and
cache key matched its manifest, the smallest cosine between a recomputed
direction and its reference is 1 - 9.5e-13 (minimum `1 - 1e-6`), and all
18 checkpoints have a record on both primary benchmarks.

`b32-openai` was measured by `clipfam phase4 --model all`. That run was
then stopped during the embedding of the second checkpoint, and the other
17 checkpoints were measured by `clipfam phase4 --model <checkpoint>`,
five at a time, so that the run fit the compute cap (memo section 8 plans
parallel workers). The settings and records are the same either way;
`decision.json` and `summary.md` were written by the last invocation, once
all 18 records existed. No checkpoint failed, so none was rerun.

The decision is **kill**: transfer `not_replicated`, one versus many
`partial` (`coco-fresh` `dissociated`, sub-label
`inversion_not_established`; `pixmo-points` `inconclusive`). Neither formal
claim holds (FC1 and FC2 false). Each condition, as `decision.json`
(`conditions`) states it:

| Condition | Result | Key numbers |
| --- | --- | --- |
| P1 count, `coco-fresh` | fail | 1 of 18 checkpoints across 1 of 7 lineages (minimum 12 and 5), `siglip2-b16-webli`; T1 fails in 17, no other test fails |
| P1 random intercept, `coco-fresh` | pass | mu = 0.0544 (se 0.0042, df 6), one-sided p = 6.41e-06 (must be below 0.025) |
| P1 count, `pixmo-points` | fail | 0 of 18 across 0 of 7; T1 fails in 18, T3 in 2 |
| P1 random intercept, `pixmo-points` | pass | mu = 0.0272 (se 0.0029, df 6), one-sided p = 4.29e-05 |
| P2 count, `coco-fresh` | pass | 16 of 18 across 7 of 7; (a) fails in 2 (`b32-openai`, `l14-openai`) |
| P2 margin, `coco-fresh` | pass | 0.55 - A12(p): mu = 0.0524 (se 0.0072, df 6), one-sided p = 0.000175 |
| P2 plural, `coco-fresh` | pass | A12(p_pl) - 0.5: mu = 0.1194 (se 0.0076, df 6), one-sided p = 2.03e-06 |
| P2 D, `coco-fresh` | pass | D: mu = 0.1220 (se 0.0129, df 6), one-sided p = 3.99e-05 |
| P2 inverted count, `coco-fresh` (sub-label) | fail | 3 of 18 (minimum 12) |
| P2 inverted, `coco-fresh` (sub-label) | fail | A12(p) - 0.5: mu = -0.0024 (se 0.0072, df 6), one-sided p for mu < 0 = 0.377 (must be below 0.05) |
| P2 count, `pixmo-points` | fail | 8 of 18 across 5 of 7 (minimum 12 and 5); (b) fails in 7, (c) in 8 |
| P2 margin, `pixmo-points` | pass | mu = 0.0585 (se 0.0045, df 6), one-sided p = 6.19e-06 |
| P2 plural, `pixmo-points` | pass | mu = 0.0416 (se 0.0061, df 6), one-sided p = 0.00025 |
| P2 D, `pixmo-points` | pass | mu = 0.0503 (se 0.0086, df 6), one-sided p = 0.000541 |
| P3 | fail | 0 of 18 stable positive (minimum 12); T1 fails for each of `w`, `w_AA` and `w_BB` in 17 checkpoints on `coco-fresh` and in 18 on `pixmo-points` |

Why the verdicts follow:

- Transfer is `not_replicated` because the count condition of P1 fails on
  both benchmarks, so the overall decision is kill. The failing test is T1:
  `rho_wc(p)` ranges from 0.239 to 0.318 on `coco-fresh` (median 0.263; only
  `siglip2-b16-webli` reaches 0.30) and from 0.124 to 0.200 on
  `pixmo-points` (median 0.151). T2, T4 and T5 fail in no checkpoint on
  either benchmark; T3 fails in 2 on `pixmo-points` (`l14-openai`,
  `eva02-b16-merged2b`). Both random-intercept tests pass, but the rule
  requires the count condition as well. Under the rule, the CountBenchQA
  ordering result did not meet the pre-registered gates on balanced
  ground-truth data.
- One versus many is `partial`. On `coco-fresh` the label is `dissociated`;
  the inversion sub-label is not established (`inversion_not_established`).
  The two inverted lines (`P2_coco-fresh_inverted_count` and
  `P2_coco-fresh_inverted`) test that sub-label only. They are not verdict
  conditions, and their failure changes neither verdict, although
  `summary.md` and `decision.json` (`failed`) list them with the failed
  conditions. On
  `pixmo-points` condition (b) or (c) fails in 10 checkpoints, so the count
  condition is not met (8 of 18) and the label is `inconclusive`. (o) holds
  in no checkpoint on either benchmark. Reported with the label: the lower
  bound of A12(p) is above 0.5 in 3 checkpoints on `coco-fresh` and in 0 on
  `pixmo-points`.
- P3 fails (0 of 18), from T1 alone. As context, all 18 checkpoints have the
  same T1-and-T2 outcome for the three directions on each benchmark (the
  Phase 3 form of the rule). Under a kill it changes nothing.
- With transfer `not_replicated` and one versus many `partial`, the
  statement the memo allows is that neither post hoc account met its gates
  on fresh data. The share of checkpoints with `rho_wc(p)` at least 0.50
  (S5) is 0.0 on both benchmarks.

`summary.md` lists every failed condition with the failing checkpoints;
`decision.json` lists every failed per-checkpoint test with its numbers
(`failures`) and the sign tests on lineage medians (reported, never
decisive).

Fetch and freshness (`results/phase4-fetch/`):

- `clipfam fetch --phase4 --replay` reproduced every manifest and passed
  gates G1 and G4. `freshness.json` states "no detected overlap under F1 to
  F6"; the coverage check passed (19,434 inventory images; 14,341 manifest
  images checked). Drops: F1 51,208, F2 8 (4 COCO, 4 PixMo), F3 0, F4 45,
  F5 0, F6 21.
- Sets, all `available`:

  | Set | Categories | Items | Images |
  | --- | --- | --- | --- |
  | `coco-fresh` | 24 | 7,210 (4,635 ranking, 3,090 boundary) | 6,731 |
  | `pixmo-points` | 10 (the G1 floor; 16 pre-eligible) | 2,716 (1,746 ranking, 1,164 boundary) | 2,600 |
  | `coco-prominent` | 17 | 4,004 (2,574 ranking) | 3,916 |
  | `pixmo-mixed` | 22 | 6,552 (4,212 ranking) | 6,252 |

- The COCO walk reached 11,027 distinct images (memo estimate 11,020).
  PixMo URL fetches succeeded for 8,701 of 14,500 attempts (60.0 percent;
  59.7 percent for `pixmo-points`), most failures being `hash_mismatch`
  (3,033).

The PixMo audit (`audit.json`, exploratory, outside every verdict): one
rater (`agent`), one pass, 100 items: 51 `exact`, 32 `undercount`, 2
`overcount` and 15 `unclear`. The share of `exact` among the items that are
not `unclear` is 51 of 85 (0.60). Per count, from 1 to 10: 5 of 8, 5 of 10,
8 of 10, 4 of 7, 5 of 9, 3 of 6, 2 of 9, 6 of 9, 5 of 9 and 8 of 8. No item
was removed or relabeled because of the audit.

Compute: the fetch ran on a CPU runtime (about 1.5 units); the embedding
and analysis ran on one L4 runtime for 4.4 hours (about 11.9 units at 2.73
units per hour, derived from the usage rate), about 13.4 units in total
against the 20-unit cap.

## Phase 5 step A results

Phase 5 step A, base selection and gate S2 are in `results/phase5-step-a/`
(one record per encoder, `projection.json`, `smoke.json` and
`decision.json`), `results/phase5-s2/siglip2-b16-webli.json` and
`results/phase5-split/` (the dev split and its removals). Every file was
written in one Colab L4 session from a clean Linux checkout of `9649d36` at
seed 0 on `cuda`. An earlier session stopped at its compute cap before its
records were saved, so no record here comes from it.

Two disclosed deviations touch T3 (`pixmo-points` ranking items):

- T3 is scored on 1,728 of its 1,746 items. The 17 images in
  `phase5_run.T3_UNAVAILABLE_IMAGES` (18 items) are served by no source with
  their manifest bytes; every record lists them in `t3_excluded`, and the
  manifest quotas are unchanged.
- During this run the only URL of one more image (`3d2c8deb...`) answered
  HTTP 403 to the package's fetcher. The same URL, fetched from another
  machine with a browser user agent, returned bytes whose sha256 and size
  (915,991) equal the manifest entry, so the image is the same and was used.

Step A measured all 24 G-frozen and both G-tuned encoders; the projection
(9.38 L4 hours) dropped none. No loader parity check failed and no loader
fix was used: the six eligible base candidates passed the 10,000-image check
and the other 18 G-frozen encoders the 1,000-image check. The two G-tuned
encoders, outside every selection, have no parity result.

- **Kill rule: not fired.** The highest T2 among the G-frozen encoders is
  378 of 491 (`siglip2-so400m-384`), below the 394 threshold.
- **C\*: `siglip2-so400m-384`** (T2 378), the highest T2 among the 24
  G-checked encoders. The G-tuned encoders, reported apart, reach 201
  (`vismin-l14`) and 167 (`b32-laion2b-countercurate`). The 201 come from
  a loader with the wrong activation; with the one of the model card the
  weights reach 226 (`results/phase7-stage7f/vismin.json`).
- **Base: `siglip2-b16-webli`.** The rule takes the highest D probe
  `rho_wc` and, within 0.01 of it, the smaller vision tower:

  | Eligible candidate | D probe `rho_wc` | Vision parameters |
  | --- | --- | --- |
  | `siglip2-so400m-224` | 0.3695 | 427.7M |
  | `siglip2-b16-webli` (chosen) | 0.3663 | 92.9M |
  | `siglip2-l16-256-webli` | 0.3662 | 316.0M |
  | `PE-Core-L14-336` | 0.3610 | 317.2M |
  | `siglip2-so400m-384` | 0.3569 | 428.3M |
  | `siglip-b16-webli` | 0.3412 | 92.9M |

  The three OpenAI candidates are not eligible: their MIT license covers the
  repository code, with no license evidence for the weights.
  `decision.json` (`base.rows`) gives the reasons for every encoder.
- **S2: not passed, so B1 and B2 are dropped.** On D_b (1,107 items),
  weighted `rho_wc` is 0.3979 for H_lin, 0.4293 for H_mid and 0.4697 for
  H_nl. The contrast H_nl minus max(H_lin, H_mid) is 0.0404, with a paired
  bootstrap 95% interval of -0.0062 to 0.0863 (10,000 resamples). The gate
  needs at least 0.05 and a lower endpoint above 0, so both parts fail. S2
  gates only B1 and B2; B4a, B4b, CD and DM do not depend on it. The OWLv2
  count reference D_ref reaches a weighted 0.634 on D_b (descriptive, an
  optimistic reference with no decision role).

The dev split (`split.json`): 2,349 dev items (D_a 1,242, D_b 1,107), 19,569
fitting cells and 111,947 training cells from a pool of 116,295 images.

Compute: step A took 5.9 L4 hours (projected 9.38, budget 4, the excess
charged to the cap) and S2 28 minutes. The session ran 8.3 hours and used
22.3 units; all Phase 5 sessions so far used 41.4 units. Step B runs only
after a second owner go.

## Phase 5 step B

`clipfam phase5-step-b --stage <stage>` runs one step-B stage. Run the
stages in this order; each one reads what the earlier ones wrote:

| Stage | What it does | Writes |
| --- | --- | --- |
| `replay` | Streams the pinned CC3M shards in key order (the next shard read in the background, images hashed by `--workers` threads), applies the E and D difference-hash closures and cuts at 200,000, while one background thread saves the COCO training images the counting sampler can draw | `replay.json` |
| `smoke` | On CUDA, first runs the slow bf16 trainer test, which must report one pass; then times each arm for half of a 5-minute run to measure r (optimizer steps per hour) and one D_a evaluation (the D_a images decoded beforehand, untimed), giving the steps per configuration | `smoke.json` |
| `b0` | Scores the frozen base B0: readout s on D_a, D_b, T1 and T3, the Paiss caption swap on T2, the B0 probe (H_lin, ridge on the final embeddings of the S2 fitting set) and the D_a comparator of the futility rule | `b0.json` |
| `train` | Trains B4a and B4b over the 4-configuration grid with the futility rule; keeps each arm's chosen LoRA with its SHA-256 | `B4a.json`, `B4b.json` |
| `eval` | Records family F before any test is read, scores the guards (ImageNet-1k 50,000 and Flickr30k 1k) for B0 and every arm in F, scores each arm on D_b, T1, T3 (1,728 items) and T2, then applies H1 to H4, pass, selection and the tiers | `family.json`, `<model>-guards.json`, `<arm>-endpoints.json`, `decision.json` |
| `cd-dm` | When an arm passes, trains CD and DM (the selected arm's chosen configuration on its original schedule, stopped at its best-D_a step, with the replay captions naming a test category removed), scores both on T1 and adds CD's H2 test and CD minus DM to the decision; otherwise records why it did not run | `CD.json`, `DM.json`, `cd-dm.json` |

Results go to `<results-dir>/phase5-step-b/`; caches, checkpoints, the replay
pool, the LoRA files and the local ImageNet-1k shards go to
`<cache-dir>/step-b/`. A training batch holds 64 counting cells (4 blocks of
16) and 192 replay pairs. It depends only on its step, and one background
thread builds it two steps ahead into pinned memory.

Images are read and decoded ahead of their consumer in 4 worker threads,
in their original order, for the training batches, the D_a evaluations and
the embedding passes; the results equal a sequential pass. The D_a images
are preprocessed once per arm and kept in CPU memory for its evaluations.
The guard images are decoded 64 images ahead in a background thread, and
the ImageNet-1k shards missing from the local cache are downloaded 4 at a
time before a guard run. A base or arm is loaded only
when a record it scores is missing, and its memory is freed (garbage
collected, CUDA cache emptied) as soon as that step ends. The base pins
the records bind are computed from the registry, without loading the base.

Options: `--device` (default `cuda`), `--batch-size` (images per evaluation
forward pass, default 64), `--micro-blocks` and `--micro-replay` (training
micro-batch, defaults 1 and 64), `--grad-checkpointing`, `--workers`
(replay hashing threads, default 8), `--cap-hours`, and the directories
`--results-dir`, `--data-dir`, `--phase4-data-dir` and `--cache-dir` as in
`clipfam phase5`.

Budget. `budget.json` records the measured wall hours of every stage run,
including a run that fails. Before a stage starts, its projection is
checked against what remains of `--cap-hours` (default 22, the owner's
cap), and a stage that would exceed it is refused with exit status 1.
Raising the cap needs the owner's go. A finished stage projects 0, and
projections count images by identifier without reading them. The
projections are: replay 1 h (a fixed estimate); smoke 0.25 h; b0 from the
images it embeds (D_a, D_b, the fitting set, T1, T3, T2) over the smoke
run's images per second; eval 0 when family F is empty, else a third of the
2 h guard budget per guard record still missing (B0 and each arm in F) plus
the D_b, T1, T3 and T2 images of each arm in F without its endpoint record;
train from the unfinished share of each arm's 8 h; and cd-dm 0 when no arm
passes, else the selected arm's best step, less the steps already saved,
over its r for each of CD and DM not yet written.

Resume. Every write is atomic. A stage that is run again keeps each record
written from the same inputs and refuses one written from other inputs;
remove that record to run it again. The smoke and train records bind the
base checkpoint pin, the preprocessing, the trainer settings and the
replay pool, and train refuses a smoke record from other inputs. Training
resumes from the last saved D_a evaluation of each configuration, and the
CD and DM runs resume from their saved state; a checkpoint directory is
bound to its arm, settings, replay pool and base, and a checkpoint from
another run is refused.

The smoke stage runs the slow bf16 CUDA trainer test from the repository
root, whatever the current directory. It can also be run on its own on the
training runtime:

```bash
uv run python -m pytest -q -p no:cacheprovider -m slow tests/test_phase5_train.py::test_gradient_caching_runs_under_bf16_on_cuda
```

## Phase 5 step B results

Phase 5 step B is in `results/phase5-step-b/`: `replay.json`, `smoke.json`,
`b0.json`, the training records `B4a.json` and `B4b.json`, `family.json`,
the guard records `B0-guards.json`, `B4a-guards.json` and `B4b-guards.json`,
the endpoint records `B4a-endpoints.json` and `B4b-endpoints.json`,
`decision.json`, `cd-dm.json` and `budget.json`. Every file was written in
one Colab L4 session from a clean Linux checkout of `82ca81e` at seed 0 on
`cuda`, base `siglip2-b16-webli`. The chosen LoRA files are not committed;
`decision.json` (`inputs.lora`) gives their SHA-256.

The outcome is Tier C. Family F holds both arms; both fail H1 (each gets
fewer T2 items right than the frozen base) and both break both guards, so
no arm passes, no arm is selected, and CD and DM did not run.

Disclosures:

- T3 is scored on 1,728 of its 1,746 items, as in step A. The 17 images in
  `phase5_run.T3_UNAVAILABLE_IMAGES` are listed in `decision.json`
  (`t3_excluded`); no image is substituted.
- The first preparation run on the runtime stopped (exit status 2) because
  one more T3 image (`0ebdd592...`, 25,626 bytes) failed to fetch there; its
  URL also answered HTTP 429 elsewhere. The same URL, fetched later from
  another machine, returned bytes whose sha256 and size equal the manifest
  entry, so the image is the same. It was placed on the runtime and the job
  resumed in place; no exclusion was added.
- Session placement (protocol line 13): step A ran the closures on the COCO
  side only. The replay E closure, the replay D closure and the cut at
  200,000 ran in this session, with the same rules and order. The session's
  split stage rebuilt the dev split and reproduced `split.json` (116,295
  pool images, 2,349 dev items, 111,947 training cells, 19,569 fitting
  cells).
- The B0 probe is fit on the S2 fitting set while the arms see every
  training cell (protocol line 90); a probe fit on fewer cells is, if
  anything, weaker, which favors the arm in delta_p. No H2 or H3 test was
  run here, so the note touches no result.
- An arm reaches family F when futility did not stop it and a configuration
  was chosen on D_a.
- On T2 the context length of 64 tokens truncates 99 of the 4,419 candidate
  captions, across 11 items, for B0 and both arms, as in step A; each
  record also gives the top-1 on the untruncated items.

Replay (`replay.json`). The stream read 40 shards of `pixparse/cc3m-wds` at
`46f3d69f` (`cc3m-train-0000` to `cc3m-train-0039`) in key order and
scanned 201,184 samples. The E closure (difference hash, maximum distance
4) removed 1,173: 897 matching ImageNet-1k val, 244 matching T2, 14
matching the fresh COCO images, 11 matching T3 and 7 matching Flickr30k 1k.
The D closure against the 2,349 dev references removed 11. No image failed
to decode. The cut kept 200,000. The same stage saved the 65,964 COCO
training images the counting sampler can draw.

Smoke (`smoke.json`). The slow bf16 CUDA trainer test passed. Each arm
trained for its 150-second half of the 5-minute run; steps per
configuration are floor(h x r), with h a quarter of the arm's 8 hours less
the configuration's 10 D_a evaluations:

| Arm | Adapters (parameters) | Steps timed | r (steps per hour) | One D_a evaluation | Steps per configuration |
| --- | --- | --- | --- | --- | --- |
| B4a | 48 on 12 vision blocks (2,654,208) | 84 in 151.7 s | 1,993 | 7.0 s | 3,947 |
| B4b | 96 on 12 vision and 12 text blocks (5,308,416) | 59 in 151.2 s | 1,405 | 7.0 s | 2,782 |

B0 (`b0.json`). The frozen base gets 287 of 491 T2 items right (58.5%,
Wilson 95% interval 54.0% to 62.7%), the same count as its step-A record.
Readout s gives a weighted `rho_wc` of 0.3615 on D_a, 0.3520 on D_b, 0.3168
on T1 and 0.1574 on T3. The B0 probe (H_lin, alpha 1.0) gives 0.3994 on
D_a, which is the futility comparator, 0.3979 on D_b, 0.3786 on T1 and
0.2224 on T3.

Training (`B4a.json`, `B4b.json`). Best D_a `rho_wc` (readout s) and its
step for each configuration of the grid; the chosen configuration is the
highest:

| Configuration | B4a best D_a | B4a step | B4b best D_a | B4b step |
| --- | --- | --- | --- | --- |
| 0: lr 1e-4, lambda_ord 0 | 0.4674 | 790 | 0.5483 | 1,948 |
| 1: lr 3e-4, lambda_ord 0 | **0.5105** (chosen) | 1,974 | 0.5747 | 1,391 |
| 2: lr 1e-4, lambda_ord 0.5 | 0.4842 | 1,974 | 0.5564 | 1,391 |
| 3: lr 3e-4, lambda_ord 0.5 | 0.5053 | 2,369 | **0.5835** (chosen) | 1,670 |

Every configuration's best D_a is above the comparator (0.3994), so
futility stopped neither arm.

- **Family F: {B4a, B4b}**, m = 2, recorded in `family.json` before any
  test was read; each arm's tests run at level alpha/m = 0.025.
- **H1 fails for both arms.** Exact McNemar on T2, arm versus B0:

  | Arm | Arm correct | B0 correct | Arm only | B0 only | Two-sided p |
  | --- | --- | --- | --- | --- | --- |
  | B4a | 230 | 287 | 37 | 94 | 6.7e-7 |
  | B4b | 239 | 287 | 52 | 100 | 1.2e-4 |

  Both p-values are below 0.025, but the difference favors B0, and H1
  needs a gain above 0.
- **H2, H3 and H4 were not run.** Within an arm the sequence stops at its
  first failure (protocol line 103); `decision.json` lists them under
  `not_run` for both arms.
- **Both guards fail for both arms** (point estimates, arm versus B0):

  | Model | ImageNet-1k top-1 | Drop (limit 1.0) | Flickr30k R@1 | Drop (limit 2.0) |
  | --- | --- | --- | --- | --- |
  | B0 | 78.488 (39,244 of 50,000) | | 79.16 (3,958 of 5,000) | |
  | B4a | 72.838 (36,419) | 5.650 | 68.56 (3,428) | 10.60 |
  | B4b | 75.540 (37,770) | 2.948 | 71.44 (3,572) | 7.72 |

- **Selection: none.** An arm passes only when H1 and H2 pass and both
  guards hold (protocol line 113); `passing` is empty and `selected` is
  null.
- **CD and DM: not run.** They run only when an arm passes (protocol line
  94), so their hours stay unspent; `cd-dm.json` records `ran: false` with
  that reason. There is no CD minus DM difference, and no generalization
  claim.
- **Tier C** (`tier_reasons`: "no arm passes"). The protocol's Tier C
  reads: "no arm passes, or m = 0. Paper = diagnosis plus benchmark plus
  the step-A, S2 and step-B analysis." The reference table is built only
  for Tier A or B (protocol line 120), so it is not built. The step-A kill
  rule stays not fired (threshold 394 of 491).

Secondary metrics (no decision role). The weighted `rho_wc` rows are point
estimates only; no H2 or H3 test was run on them:

| Metric | B0 | B4a | B4b |
| --- | --- | --- | --- |
| Readout s weighted `rho_wc`, D_b | 0.3520 | 0.4602 | 0.5581 |
| Readout s weighted `rho_wc`, T1 | 0.3168 | 0.4911 | 0.5660 |
| Readout s weighted `rho_wc`, T3 | 0.1574 | 0.2356 | 0.3563 |
| Unweighted `rho_wc`, T1 | 0.3448 | 0.5018 | 0.5699 |
| Unweighted `rho_wc`, T3 | 0.1429 | 0.2451 | 0.3852 |
| `partial_wc`, T1 | 0.2848 | 0.4643 | 0.5383 |
| Count-aware retrieval MRR, T1 | 0.4124 | 0.4282 | 0.4337 |
| T3 transfer subset, weighted | 0.0881 | 0.1524 | 0.2568 |
| T3 transfer subset, unweighted | 0.0849 | 0.1739 | 0.2976 |

The T3 transfer subset covers building, flower, shoe, tree and window.

Compute (`budget.json`). The runner's cap was 20.498 L4 hours: the owner's
22 less the 1.002 setup hours already elapsed and a 0.5-hour margin.

| Stage | Hours | Projected |
| --- | --- | --- |
| replay | 0.27 | 1.00 |
| smoke | 0.12 | 0.25 |
| b0 | 0.10 | 0.04 |
| train | 15.87 | 16.00 |
| eval | 0.60 | 2.02 |
| cd-dm | 0.00 | 0.00 |
| Total | 16.95 | |

The session was created at 09:35 UTC on 2026-12-09; the job ended at 03:33
UTC on 2026-12-10 and the runtime was stopped at 03:45, about 18.2 L4
hours of wall time with setup and preparation. It used 48.36 units (163.38
before, 115.02 after), within the owner's budget of 22 L4 hours and about
60 units. With the 15.4 L4 hours and 41.4 units of the earlier Phase 5
sessions, Phase 5 has used about 33.6 of the 45-hour hard cap and about
89.8 units.

## Phase 7: standard LoRA runs

Two runners train, score and decide the runs of the standard LoRA recipe.
Stage 7C covers SigLIP 2 (`siglip2-gopt-384`), Stage 7E covers OpenAI CLIP
ViT-L/14 (`l14-openai`) and DFN-2B ViT-L/14 (`dfn-l14-dfn2b`). Every GPU
stage takes `--device` (default `cuda`) and `--batch-size` (default 64).

Prepare the data once:

```bash
uv run python -m clipfam.phase6_train_run --stage prepare
uv run python -m clipfam.phase7c_run --stage pixmo-overlap
```

`prepare` builds the counting pools, the replay pool and the development set.
`pixmo-overlap` lists the PixMo-Count images near a training or development
image, which are removed for every model.

Stage 7C, here for one arm (`p7c-std-lora-seed1` to `seed3` and
`p7c-single-neg-seed1` to `seed3`):

```bash
uv run python -m clipfam.phase7c_run --stage base-dev
uv run python -m clipfam.phase7c_run --stage controls --model siglip2-gopt-384
uv run python -m clipfam.phase7_run --stage train-arm --arm p7c-std-lora-seed1
uv run python -m clipfam.phase7_run --stage eval-arm --arm p7c-std-lora-seed1
uv run python -m clipfam.phase7c_run --stage controls --model p7c-std-lora-seed1
uv run python -m clipfam.phase7c_run --stage summary
```

Stage 7E, here for one arm (`p7e-l14-core-seed*`, `p7e-l14-nat-seed*`,
`p7e-l14-norep-seed*` and `p7e-dfn-core-seed*`):

```bash
uv run python -m clipfam.phase7e_run --stage base-eval --base l14-openai
uv run python -m clipfam.phase7e_run --stage controls --model l14-openai
uv run python -m clipfam.phase7e_run --stage train-arm --arm p7e-l14-core-seed1
uv run python -m clipfam.phase7e_run --stage eval-arm --arm p7e-l14-core-seed1
uv run python -m clipfam.phase7e_run --stage controls --model p7e-l14-core-seed1
uv run python -m clipfam.phase7e_run --stage gate
uv run python -m clipfam.phase7e_run --stage summary
```

`eval-arm` must run before `controls` of the same arm. `gate` applies the
stop rule to seed 1 and writes `gate.json`; the other arms were started only
after it said `go`. `summary` runs on a CPU once every arm has its controls,
and writes the control table and `decision.json`. The rules are in
`src/clipfam/analysis/phase7c_decision.py` and `phase7e_decision.py`.

Measured time: on one A100 (40 GB), `train-arm` takes 82 to 84 minutes per
standard LoRA seed on SigLIP 2, including the search over merge weights. The
12 arms and two bases of Stage 7E, with all evaluations, took 18.8 hours on
one L4 (24 GB).

Three later analyses read the stored results on a CPU and write to
`results/phase7-recheck/`:

```bash
uv run python -m clipfam.analysis.phase7_recheck
uv run python -m clipfam.analysis.phase7_paper_checks
uv run python -m clipfam.analysis.phase7_contrasts
```

They need the item scores of Stage 7C (`results/phase7-stage7c/scores/`),
which are written by `controls` and are not tracked.

## Storage and time

The full input set is about 11 GB: 0.4 MB of count and class-list files, 6.1 GB
of weights, 4.9 GB of Let It Wag shards, and 24 MB for CIFAR-100. Counts
and WordNet live in `data/`, and models and image shards use the standard
Hugging Face cache. Allow at least 15 GB of free space for inputs,
download staging, and derived caches, in addition to the installed environment.

These are planning estimates for the RTX 4070 laptop (8 GB), not measured
full-pilot timings. The full run's fits and permutation tests are on the CPU.

| Step | Rough time on the laptop |
| --- | --- |
| Fetch | Typically a few minutes to tens of minutes, depending on bandwidth and cache state |
| Smoke | About a minute or two with inputs cached; includes 300 text concepts, one small Let It Wag sample and 400 CIFAR-100 images |
| Day 1 | Budget 5-25 min for uncached text inference, then tens of minutes for fits and nulls |
| Day 2 | Budget 15-60 min for uncached image inference; CPU fits and nulls can take hours |
| Ladder | Budget a few minutes of inference across the checkpoints, then tens of minutes for fits and nulls |

## Read the output

- `cache/<model>/*.npz` stores embeddings and row identities. Each JSON
  sidecar records the checkpoint, prompt template, package version and
  creation time. The small smoke selection never overwrites a full-data cache.
- `results/<run>/summary.md` links to the step reports. The JSON records the
  inputs, seeds, versions, Git SHA, and whether the working tree was dirty
  when the step was written. Set `CLIPFAM_RESULTS_DIR` to write
  reports elsewhere without moving the data or embedding caches.
- In `seen.json`, start with `integrated_tlemmatized_i0.7` / `photo` /
  `ridge` / `logo`. Compare within-group Spearman with the raw norm control
  and the random band. `has_synset` marks full-name WordNet noun matches,
  and `has_head_synset` marks matches on the last word only. Depth, polysemy,
  and supersense use that fallback when needed. If neither matches, depth
  and polysemy are zero, and the `unknown` supersense does not contribute
  to within-group means. `partial_spearman_n` records the complete rows used
  and an undefined partial correlation is `null`.
- Text caches store raw single-template projections as `raw`. Ensembles
  store `normalized` weights: normalize each prompt, average by concept or
  class, then normalize again. The text ensemble uses the raw photo-template
  norm as its norm control.
- In `known.json`, MCM is the maximum softmax over cosines at temperature 1.
  MSP is the maximum softmax over CLIP-scaled logits. The AUROC table includes
  each alone, norm alone, and each confidence plus norm with and without the
  seen-image, seen-text, or known score. Each outer fold refits the text
  direction without the test classes' concepts. If smoke needs to add
  missing class concepts to the text-only sample for those refits, the
  dataset's `text_refit` entry records the resulting cache and concept count.
- Compare `known_vs_seen_text` with the two fitted cosine bands: the
  class-level permutation null shuffles class accuracies and resamples
  correctness per image; the covariance-matched null refits on the same
  embeddings using Gaussian concept or class targets (Gaussian log-odds for
  correctness). The uniform-vector band is diagnostic only.
  Accuracy includes all sampled images and all class prompts. Let It Wag
  prompts keep the full class label, including the category word. If any class
  has no count match, the report lists its label and excludes its images only
  from the fitted directions and AUROC table.
- In `ladder.json`, compare held-out and within-group Spearman as nominal
  samples seen increase. The checkpoints also differ in training settings,
  so an apparent trend is not on its own causal evidence.

The combined pilot summary uses primary text results and Let It Wag for the
decision; CIFAR-100 is reported separately. **Kill** if within-group Spearman
is below 0.30, does not exceed the absolute norm control, or does not exceed
the text random-direction band. A nonpositive partial Spearman also kills.
On the image side, kill if the best seen-text stack adds less than 0.01 AUROC
over the better of MCM+norm and MSP+norm and its absolute known cosine does
not clear both fitted null bands. **Continue** requires within-group Spearman
of at least 0.50, positive partial Spearman, and either positive alignment
beyond both fitted nulls or dissociation with a known score that improves on
all label-free baselines. An **unclear** decision means the run did not
establish either case.
