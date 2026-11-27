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

When ready to run the full pilot, run day 1, inspect its results, then start
day 2. Day 1 evaluates all three count kinds and prompt variants. Use
`--count-kind` and `--template` to run one combination, or
`--grouping supersense` for lexical groups instead of source datasets.

```bash
uv run --no-sync clipfam seen --device cuda --run pilot
uv run --no-sync clipfam known --device cuda --run pilot
uv run --no-sync clipfam ladder --device cuda --run ladder
```

To run both days in one command and get the automatic decision, use
`uv run --no-sync clipfam pilot --device cuda --run pilot` instead of the
separate `seen` and `known` commands. The ladder is separate. To populate
embedding caches without running statistics, use `clipfam embed-text` or
`clipfam embed-images` with the same device and model options. A rerun reuses
matching embedding caches but recomputes its statistical results.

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
  inputs, seeds, versions, and Git SHA. Set `CLIPFAM_RESULTS_DIR` to write
  reports elsewhere without moving the data or embedding caches.
- In `seen.json`, start with `integrated_tlemmatized_i0.7` / `photo` /
  `ridge` / `logo`. Compare within-group Spearman with the raw norm control
  and the random band. WordNet terms with no noun sense use depth zero and
  are grouped under `unknown` when using supersenses.
- In `known.json`, compare `mcm+norm+seen_text` with `mcm+norm`, and
  compare `known_vs_seen_text` with its random and permutation bands.
  Accuracy includes all sampled images and all class prompts. If any class
  has no count match, the report lists its label and excludes its images only
  from the fitted directions and AUROC table.
- In `ladder.json`, compare held-out and within-group Spearman as nominal
  samples seen increase. The checkpoints also differ in training settings,
  so an apparent trend is not on its own causal evidence.

The combined pilot summary uses primary text results and Let It Wag for the
decision; CIFAR-100 is reported separately. **Kill** if within-group Spearman
is below 0.30 or no higher than either the absolute norm control or the
random band, or if the text projection adds less than 0.01 AUROC and its
known cosine is within the random band. **Continue** requires within-group Spearman of at least 0.50 and
either alignment beyond the nulls or clear dissociation with a known score
that improves on the label-free baselines. An **unclear** decision means the
run did not establish either case.
