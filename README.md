# clip-familiarity

Seen versus known in CLIP. A "seen" direction is fit only on concept names and
their LAION-400M pretraining counts (text, no images). A "known" direction is fit
on whether each image is classified correctly zero-shot. The question is whether
the two coincide on held-out concepts, beyond the embedding norm, the maximum
class similarity, centroid proximity, specificity and polysemy.

## Setup

```bash
uv sync            # CUDA 13.0 torch (default)
uv sync --group cpu --no-group cu130   # CPU-only torch
uv run pytest      # fast offline tests
```

The run guide (fetch, embed, seen, known, ladder, pilot, smoke) is added with
the command-line interface.
