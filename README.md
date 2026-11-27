# clip-familiarity

Do CLIP embeddings encode how often a concept appeared during pretraining,
and is that signal the same one that predicts zero-shot correctness?
The text experiment estimates exposure from pretraining counts. The image
experiment tests whether that estimate adds anything beyond confidence and
embedding norm on held-out classes.

## Setup

```bash
uv sync                               # CUDA 13.0 torch (default)
uv sync --group cpu --no-group cu130   # CPU-only alternative
uv run --no-sync pytest                # fast offline tests
```

Run the commands below from the repository root. On an 8 GB RTX 4070 laptop,
start with the default batch sizes. If CUDA runs out of memory, add
`--batch-size 32` to the affected command. Use `--device cpu` on CPU-only
installs. All commands accept `--seed` and `--run`; use a new run name to
keep older results when changing settings.

## Run in order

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
