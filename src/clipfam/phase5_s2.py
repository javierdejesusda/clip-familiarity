"""Phase 5 gate S2: frozen-readout heads, the D_b contrast and D_ref.

Implements protocol section 4 on the base encoder's cached arrays. Cells are
(image, category, N) triples; one image can carry several cells, so every
head reads its image's rows by image id. Targets are log2 N.
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from typing import Any
from typing import Protocol

import numpy as np
from numpy import typing as npt
from PIL import Image
import torch
from torch import nn

from clipfam import covariates
from clipfam import phase5_registry
from clipfam.analysis import _arrays
from clipfam.analysis import phase3_decision
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

BLOCKS = 3
"""Blocks b1, b2 and b3 whose pooled tokens the heads read."""
RIDGE_KINDS = ("lin", "mid")
"""H_lin reads the final embedding, H_mid the three block means."""
HNL_WIDTH = 512
"""Width of H_nl's projections, attention and MLP hidden layer."""
HNL_QUERIES = 4
"""Learned queries of H_nl; the text query is the fifth."""
HNL_HEADS = 8
"""Attention heads of H_nl."""
HNL_LEARNING_RATES = (1e-3, 3e-4)
"""Learning rates of H_nl, in selection order."""
HNL_EPOCHS = 20
"""Epochs of H_nl; every epoch is scored on D_a."""
HNL_BATCH = 256
"""Cells per H_nl batch."""
HNL_BETAS = (0.9, 0.999)
HNL_WEIGHT_DECAY = 0.01
SEED = 0
TEXT_TEMPLATE = "a photo of {plural}."
"""H_nl's frozen text query."""
HEADS = ("H_lin", "H_mid", "H_nl")
"""The three S2 heads, in contrast order."""
DREF_THRESHOLDS = tuple(round(k / 100, 2) for k in range(1, 100))
"""D_ref score thresholds 0.01 to 0.99 in steps of 0.01, ascending."""


class _CellLike(Protocol):
    @property
    def category(self) -> str: ...

    @property
    def count(self) -> int: ...

    @property
    def image_id(self) -> Any: ...


@dataclasses.dataclass(frozen=True)
class CellTable:
    """Cells of one item set, one row per cell.

    Attributes:
        category: Category of each cell.
        count: Instance count N of each cell.
        image_id: Image identifier of each cell.
    """

    category: npt.NDArray[np.str_]
    count: IntArray
    image_id: npt.NDArray[np.generic]

    def __post_init__(self) -> None:
        """Converts the fields to arrays and checks their lengths.

        Raises:
            ValueError: The fields differ in length or a count is not
                positive.
        """
        category = np.asarray(self.category, dtype=np.str_)
        count = np.asarray(self.count, dtype=np.int64)
        image_id = np.asarray(self.image_id)
        if not len(category) == len(count) == len(image_id):
            raise ValueError("Cell fields must share their length")
        if np.any(count <= 0):
            raise ValueError("Every count N must be positive")
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "image_id", image_id)

    @classmethod
    def of(cls, items: Iterable[_CellLike]) -> "CellTable":
        """Builds the table from cell or dev items, in their order.

        Args:
            items: Objects with category, count and image_id, for example
                phase5_devsplit.CellItem or DevItem.

        Returns:
            One row per item.
        """
        rows = list(items)
        return cls(
            category=np.array([item.category for item in rows], dtype=np.str_),
            count=np.array([item.count for item in rows], dtype=np.int64),
            image_id=np.array([item.image_id for item in rows]),
        )


@dataclasses.dataclass(frozen=True)
class Features:
    """Cached arrays of the base encoder for one image set.

    Any field may be a numpy memmap; the heads read rows in batches.

    Attributes:
        tokens: Pooled patch tokens, float16, shape (images, 3, M, W).
        block_means: Mean of each block's raw patch tokens, shape
            (images, 3, W).
        final: Unit-normalized final image embedding, shape (images, D).
        image_ids: Image identifier of each row, unique.

    Raises:
        ValueError: The shapes are inconsistent or an id repeats.
    """

    tokens: npt.NDArray[Any]
    block_means: npt.NDArray[Any]
    final: npt.NDArray[Any]
    image_ids: npt.NDArray[Any]

    def __post_init__(self) -> None:
        """Checks the array contract."""
        n = len(self.image_ids)
        if self.tokens.ndim != 4 or self.tokens.shape[1] != BLOCKS:
            raise ValueError(
                "Tokens must have shape (n, 3, M, W): three blocks"
            )
        width = self.tokens.shape[3]
        if self.block_means.shape != (n, BLOCKS, width):
            raise ValueError("The block means must have shape (n, 3, W)")
        if (
            self.final.ndim != 2
            or len(self.final) != n
            or len(self.tokens) != n
        ):
            raise ValueError("Every array needs one row per image id")
        if len(np.unique(self.image_ids)) != n:
            raise ValueError("Image ids must be unique")


@dataclasses.dataclass(frozen=True)
class CellSet:
    """Cells of one item set with the feature rows of their images.

    Attributes:
        features: Arrays of the images the cells refer to.
        cells: The cells.
        rows: Feature row of each cell.

    Raises:
        ValueError: A cell image has no feature row.
    """

    features: Features
    cells: CellTable
    rows: npt.NDArray[np.intp] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Looks up the feature row of every cell."""
        index = {
            image: row
            for row, image in enumerate(self.features.image_ids.tolist())
        }
        missing = [i for i in self.cells.image_id.tolist() if i not in index]
        if missing:
            raise ValueError(f"No feature row for images {missing[:5]}")
        rows = np.array(
            [index[i] for i in self.cells.image_id.tolist()], dtype=np.intp
        )
        object.__setattr__(self, "rows", rows)

    @property
    def targets(self) -> FloatArray:
        """The regression target log2 N of each cell."""
        return np.log2(self.cells.count.astype(np.float64))

    def items(self, scores: npt.ArrayLike) -> ps.Items:
        """Returns the cells as ranking items with the given scores.

        Args:
            scores: One score per cell.

        Returns:
            Items with the cells' count, category and image id.
        """
        return ps.Items(
            score=np.asarray(scores, dtype=np.float64),
            count=self.cells.count,
            category=self.cells.category,
            image=self.cells.image_id,
        )


def select_best(values: Sequence[float | None]) -> int:
    """Returns the index of the highest defined D_a value.

    Args:
        values: One D_a `rho_wc` per setting, in the protocol's setting
            order; None where undefined.

    Returns:
        The first index reaching the maximum, so ties go to the earliest
        setting.

    Raises:
        ValueError: Every value is undefined.
    """
    return _chosen(values)[0]


def ridge_path(
    x: npt.ArrayLike, y: npt.ArrayLike, alphas: Sequence[float]
) -> list[tuple[FloatArray, float]]:
    """Fits ridge regressions with an intercept for several alphas.

    One thin SVD of the centered inputs serves every alpha; each fit equals
    sklearn.linear_model.Ridge(alpha, solver="svd").

    Args:
        x: Inputs, shape (cells, dim).
        y: Targets, shape (cells,).
        alphas: Penalties, in order.

    Returns:
        (coefficients, intercept) for each alpha.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_mean = x.mean(axis=0)
    y_mean = float(y.mean())
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    projected = u.T @ (y - y_mean)
    path = []
    for alpha in alphas:
        coef = vt.T @ (s / (s**2 + alpha) * projected)
        path.append((coef, y_mean - float(x_mean @ coef)))
    return path


def lin_inputs(cell_set: CellSet) -> FloatArray:
    """Returns H_lin's input: the unit-normalized final embedding per cell.

    Args:
        cell_set: Cells with their features.

    Returns:
        Shape (cells, D).
    """
    final = np.asarray(cell_set.features.final[cell_set.rows], np.float64)
    return _arrays.unit_rows(final)


def mid_inputs(cell_set: CellSet) -> FloatArray:
    """Returns H_mid's input per cell.

    Args:
        cell_set: Cells with their features.

    Returns:
        The three blocks' mean-pooled tokens, each L2-normalized, then
        concatenated in block order; shape (cells, 3 W).
    """
    means = np.asarray(
        cell_set.features.block_means[cell_set.rows], dtype=np.float64
    )
    return np.concatenate(
        [_arrays.unit_rows(means[:, block]) for block in range(BLOCKS)],
        axis=1,
    )


def _inputs(kind: str, cell_set: CellSet) -> FloatArray:
    if kind == "lin":
        return lin_inputs(cell_set)
    if kind == "mid":
        return mid_inputs(cell_set)
    raise ValueError(f"Unknown ridge kind {kind!r}; use {RIDGE_KINDS}")


@dataclasses.dataclass(frozen=True)
class RidgeFit:
    """A ridge head (H_lin or H_mid) with its D_a-chosen alpha.

    Attributes:
        kind: "lin" or "mid".
        alpha: The chosen penalty from PROBE_ALPHAS.
        curve: D_a `rho_wc` of every alpha in PROBE_ALPHAS order.
        d_a: D_a `rho_wc` at the chosen alpha.
        coef: Coefficients at the chosen alpha.
        intercept: Intercept at the chosen alpha.
    """

    kind: str
    alpha: float
    curve: tuple[float | None, ...]
    d_a: float
    coef: FloatArray
    intercept: float

    def scores(self, cell_set: CellSet) -> FloatArray:
        """Predicts log2 N for every cell of a set.

        Args:
            cell_set: Cells with their features.

        Returns:
            One score per cell.
        """
        return _inputs(self.kind, cell_set) @ self.coef + self.intercept


def fit_ridge(
    kind: str,
    fit: CellSet,
    dev_a: CellSet,
    quotas_a: Mapping[str, int],
) -> RidgeFit:
    """Fits H_lin or H_mid and chooses alpha by D_a `rho_wc`.

    Each alpha of PROBE_ALPHAS is fitted once on the whole fitting set (no
    cross-validation) and scored on D_a; the highest D_a `rho_wc` wins, ties
    going to the smaller alpha.

    Args:
        kind: "lin" (final embedding) or "mid" (block means).
        fit: The S2 fitting set.
        dev_a: The D_a cells.
        quotas_a: The D_a quota map.

    Returns:
        The fitted head.

    Raises:
        ValueError: `kind` is unknown, or every alpha is undefined on D_a.
    """
    x = _inputs(kind, fit)
    x_a = _inputs(kind, dev_a)
    path = ridge_path(x, fit.targets, ps.PROBE_ALPHAS)
    curve = tuple(
        ps.rho_wc(dev_a.items(x_a @ coef + intercept), quotas_a)
        for coef, intercept in path
    )
    best, d_a = _chosen(curve)
    coef, intercept = path[best]
    return RidgeFit(
        kind=kind,
        alpha=ps.PROBE_ALPHAS[best],
        curve=curve,
        d_a=d_a,
        coef=coef,
        intercept=intercept,
    )


def text_query(plural: str) -> str:
    """Returns H_nl's text query for one plural.

    Args:
        plural: The category plural.

    Returns:
        "a photo of {plural}."
    """
    return TEXT_TEMPLATE.format(plural=plural)


def text_queries(
    categories: Iterable[str],
    plurals: Mapping[str, str] = phase5_registry.PLURALS,
) -> dict[str, str]:
    """Returns H_nl's text query of each category.

    Args:
        categories: Category names.
        plurals: Plural of each category; the protocol table PLURALS for
            COCO, T3_PLURALS for T3.

    Returns:
        The query of each category, in the given order.

    Raises:
        KeyError: A category has no plural.
    """
    return {name: text_query(plurals[name]) for name in categories}


class HnlHead(nn.Module):
    """H_nl: category-conditioned attention pooling and a 2-layer MLP.

    Every pooled image token is projected to HNL_WIDTH by a learned linear
    map, then a learned per-block embedding is added (after projection, so
    it lives in the attention width); the frozen text embedding is projected
    to HNL_WIDTH by a second learned map, since its width differs. Four
    learned queries and the projected text query attend over the 3 x M
    tokens in one torch.nn.MultiheadAttention layer (8 heads, no residual,
    layer norm or dropout). The five query outputs, concatenated in that
    order (5 x 512), feed the MLP (512 hidden, GELU) that predicts log2 N.
    Parameters are initialized under torch seed SEED without touching the
    caller's global generator.

    Attributes:
        token_projection: Linear map of image tokens to HNL_WIDTH.
        text_projection: Linear map of the text query to HNL_WIDTH.
        block_embedding: Learned embedding of each block, (3, HNL_WIDTH).
        queries: Learned queries, (HNL_QUERIES, HNL_WIDTH).
        attention: The attention layer, batch first.
        mlp: Linear, GELU, Linear.
    """

    def __init__(self, token_width: int, text_width: int) -> None:
        """Builds the head.

        Args:
            token_width: Width W of the pooled image tokens.
            text_width: Width of the frozen text embedding.
        """
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.token_projection = nn.Linear(token_width, HNL_WIDTH)
            self.text_projection = nn.Linear(text_width, HNL_WIDTH)
            self.block_embedding = nn.Parameter(
                0.02 * torch.randn(BLOCKS, HNL_WIDTH)
            )
            self.queries = nn.Parameter(
                0.02 * torch.randn(HNL_QUERIES, HNL_WIDTH)
            )
            self.attention = nn.MultiheadAttention(
                HNL_WIDTH, HNL_HEADS, batch_first=True
            )
            self.mlp = nn.Sequential(
                nn.Linear((HNL_QUERIES + 1) * HNL_WIDTH, HNL_WIDTH),
                nn.GELU(),
                nn.Linear(HNL_WIDTH, 1),
            )

    def forward(self, tokens: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Predicts log2 N for a batch of cells.

        Args:
            tokens: Pooled tokens, (batch, 3, M, W), float32.
            text: Frozen text embedding of each cell's category,
                (batch, text width).

        Returns:
            The prediction of each cell, (batch,).
        """
        batch = tokens.shape[0]
        keys = self.token_projection(tokens) + self.block_embedding[:, None]
        keys = keys.reshape(batch, -1, HNL_WIDTH)
        queries = torch.cat(
            (
                self.queries.expand(batch, -1, -1),
                self.text_projection(text)[:, None],
            ),
            dim=1,
        )
        pooled, _ = self.attention(queries, keys, keys, need_weights=False)
        prediction: torch.Tensor = self.mlp(pooled.reshape(batch, -1))
        return prediction.squeeze(-1)


def _text_matrix(
    cell_set: CellSet, text: Mapping[str, npt.ArrayLike]
) -> torch.Tensor:
    names = sorted(set(cell_set.cells.category.tolist()))
    missing = [name for name in names if name not in text]
    if missing:
        raise ValueError(f"No text embedding for categories {missing}")
    table = _arrays.unit_rows(
        np.stack([np.asarray(text[name], dtype=np.float64) for name in names])
    )
    index = np.searchsorted(names, cell_set.cells.category)
    return torch.from_numpy(table[index].astype(np.float32))


def _token_batch(
    cell_set: CellSet, cells: npt.NDArray[np.intp], device: torch.device
) -> torch.Tensor:
    tokens = cell_set.features.tokens[cell_set.rows[cells]]
    return torch.from_numpy(np.asarray(tokens, dtype=np.float32)).to(device)


def hnl_scores(
    head: HnlHead,
    cell_set: CellSet,
    text: Mapping[str, npt.ArrayLike],
    device: str | torch.device,
    batch_size: int = HNL_BATCH,
) -> FloatArray:
    """Predicts log2 N with H_nl for every cell of a set.

    Args:
        head: The head, already on `device`.
        cell_set: Cells with their features.
        text: Frozen text embedding of each category (unit-normalized here).
        device: Torch device of the head.
        batch_size: Cells per forward pass; tokens are read per batch.

    Returns:
        One score per cell.

    Raises:
        ValueError: A cell category has no text embedding.
    """
    device = torch.device(device)
    text_x = _text_matrix(cell_set, text)
    was_training = head.training
    head.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(cell_set.rows), batch_size):
            cells = np.arange(
                start, min(start + batch_size, len(cell_set.rows))
            )
            out = head(
                _token_batch(cell_set, cells, device),
                text_x[cells].to(device),
            )
            scores.append(out.double().cpu().numpy())
    head.train(was_training)
    return np.concatenate(scores) if scores else np.empty(0)


@dataclasses.dataclass(frozen=True)
class HnlFit:
    """H_nl with its D_a-chosen learning rate and epoch.

    Attributes:
        head: The head at the chosen learning rate and epoch, in eval mode.
        learning_rate: The chosen learning rate.
        epoch: The chosen epoch, from 1.
        curve: D_a `rho_wc` after every epoch, per learning rate.
        d_a: D_a `rho_wc` of the chosen state.
    """

    head: HnlHead
    learning_rate: float
    epoch: int
    curve: Mapping[float, tuple[float | None, ...]]
    d_a: float


class _Best:
    """The best D_a value offered so far, with a copy of its state."""

    def __init__(self) -> None:
        self.index = -1
        self.value: float | None = None
        self.state: dict[str, torch.Tensor] = {}

    def offer(self, index: int, value: float | None, head: HnlHead) -> None:
        if value is None or (self.value is not None and value <= self.value):
            return
        self.index, self.value = index, value
        self.state = {
            k: v.detach().cpu().clone() for k, v in head.state_dict().items()
        }


def _train_rate(
    fit: CellSet,
    dev_a: CellSet,
    text: Mapping[str, npt.ArrayLike],
    quotas_a: Mapping[str, int],
    learning_rate: float,
    epochs: int,
    device: torch.device,
    best: _Best,
    offset: int,
) -> list[float | None]:
    text_fit = _text_matrix(fit, text)
    head = HnlHead(fit.features.tokens.shape[3], text_fit.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=learning_rate,
        betas=HNL_BETAS,
        weight_decay=HNL_WEIGHT_DECAY,
    )
    targets = torch.from_numpy(fit.targets.astype(np.float32))
    generator = torch.Generator().manual_seed(SEED)
    curve: list[float | None] = []
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(fit.rows), generator=generator).numpy()
        for start in range(0, len(order), HNL_BATCH):
            cells = order[start : start + HNL_BATCH]
            prediction = head(
                _token_batch(fit, cells, device), text_fit[cells].to(device)
            )
            loss = nn.functional.mse_loss(prediction, targets[cells].to(device))
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
        scores = hnl_scores(head, dev_a, text, device)
        curve.append(ps.rho_wc(dev_a.items(scores), quotas_a))
        best.offer(offset + epoch, curve[-1], head)
    return curve


def fit_hnl(
    fit: CellSet,
    dev_a: CellSet,
    text: Mapping[str, npt.ArrayLike],
    quotas_a: Mapping[str, int],
    *,
    device: str | torch.device,
    learning_rates: Sequence[float] = HNL_LEARNING_RATES,
    epochs: int = HNL_EPOCHS,
) -> HnlFit:
    """Trains H_nl and chooses learning rate and epoch jointly on D_a.

    For each learning rate, a fresh head (seed SEED) trains with AdamW at a
    constant rate, MSE on log2 N, HNL_BATCH cells per step (the last batch
    of an epoch may be smaller), cells shuffled each epoch by a torch
    generator seeded with SEED; D_a `rho_wc` is read after every epoch. The
    highest value wins, ties going to the earlier learning rate, then the
    earlier epoch; that epoch's state is kept. Tokens are read per batch
    and converted to float32.

    Args:
        fit: The S2 fitting set.
        dev_a: The D_a cells.
        text: Frozen text embedding of each category.
        quotas_a: The D_a quota map.
        device: Torch device for training.
        learning_rates: Learning rates, in selection order.
        epochs: Epochs per learning rate.

    Returns:
        The chosen head and the D_a curve.

    Raises:
        ValueError: A category has no text embedding, or every epoch is
            undefined on D_a.
    """
    device = torch.device(device)
    best = _Best()
    curve = {
        rate: tuple(
            _train_rate(
                fit,
                dev_a,
                text,
                quotas_a,
                rate,
                epochs,
                device,
                best,
                offset=position * epochs,
            )
        )
        for position, rate in enumerate(learning_rates)
    }
    if best.value is None:
        raise ValueError("Every D_a value is undefined")
    head = HnlHead(fit.features.tokens.shape[3], _text_width(text))
    head.load_state_dict(best.state)
    head.to(device).eval()
    return HnlFit(
        head=head,
        learning_rate=learning_rates[best.index // epochs],
        epoch=best.index % epochs + 1,
        curve=curve,
        d_a=best.value,
    )


def _text_width(text: Mapping[str, npt.ArrayLike]) -> int:
    return int(np.asarray(next(iter(text.values()))).shape[-1])


@dataclasses.dataclass(frozen=True)
class FittedHeads:
    """The three S2 heads with their D_a-chosen settings.

    Attributes:
        lin: H_lin.
        mid: H_mid.
        nl: H_nl.
    """

    lin: RidgeFit
    mid: RidgeFit
    nl: HnlFit


def fit_heads(
    fit: CellSet,
    dev_a: CellSet,
    text: Mapping[str, npt.ArrayLike],
    quotas_a: Mapping[str, int],
    *,
    device: str | torch.device,
    epochs: int = HNL_EPOCHS,
) -> FittedHeads:
    """Fits H_lin, H_mid and H_nl and chooses their settings on D_a.

    Args:
        fit: The S2 fitting set.
        dev_a: The D_a cells.
        text: Frozen text embedding of each category.
        quotas_a: The D_a quota map.
        device: Torch device for H_nl.
        epochs: H_nl epochs per learning rate.

    Returns:
        The three fitted heads.
    """
    return FittedHeads(
        lin=fit_ridge("lin", fit, dev_a, quotas_a),
        mid=fit_ridge("mid", fit, dev_a, quotas_a),
        nl=fit_hnl(fit, dev_a, text, quotas_a, device=device, epochs=epochs),
    )


def head_scores(
    heads: FittedHeads,
    cell_set: CellSet,
    text: Mapping[str, npt.ArrayLike],
    *,
    device: str | torch.device,
) -> dict[str, FloatArray]:
    """Scores every cell of a set with the three heads.

    Args:
        heads: The fitted heads.
        cell_set: Cells with their features (D_b, T1, T3 or any set).
        text: Frozen text embedding of each category of the set.
        device: Torch device of H_nl.

    Returns:
        The scores of each head, keyed by HEADS.
    """
    return {
        "H_lin": heads.lin.scores(cell_set),
        "H_mid": heads.mid.scores(cell_set),
        "H_nl": hnl_scores(heads.nl.head, cell_set, text, device),
    }


def describe(
    heads: FittedHeads,
    cell_set: CellSet,
    text: Mapping[str, npt.ArrayLike],
    quotas: Mapping[str, int],
    *,
    device: str | torch.device,
) -> dict[str, pm.RhoWc]:
    """Computes the descriptive `rho_wc` of the three heads on one set.

    Args:
        heads: The fitted heads.
        cell_set: The items, for example T1 or T3, as cells.
        text: Frozen text embedding of each category of the set.
        quotas: The set's quota map (manifest quotas for T1 and T3).
        device: Torch device of H_nl.

    Returns:
        Weighted and unweighted `rho_wc` of each head.
    """
    scores = head_scores(heads, cell_set, text, device=device)
    return {
        name: pm.rho_wc_report(cell_set.items(value), quotas)
        for name, value in scores.items()
    }


def gate_difference(
    lin: ps.Items,
    mid: ps.Items,
    nl: ps.Items,
    quotas: Mapping[str, int],
) -> float | None:
    """Returns rho_wc(H_nl) - max(rho_wc(H_lin), rho_wc(H_mid)).

    Args:
        lin: H_lin's items.
        mid: H_mid's items.
        nl: H_nl's items.
        quotas: The D_b quota map.

    Returns:
        The S2 difference, None when any of the three is undefined.
    """
    lin_value = ps.rho_wc(lin, quotas)
    mid_value = ps.rho_wc(mid, quotas)
    nl_value = ps.rho_wc(nl, quotas)
    if lin_value is None or mid_value is None or nl_value is None:
        return None
    return nl_value - max(lin_value, mid_value)


@dataclasses.dataclass(frozen=True)
class S2Gate:
    """The S2 contrast on D_b; the decision rule is applied elsewhere.

    Attributes:
        values: D_b `rho_wc` of each head.
        contrast: The paired bootstrap contrast of gate_difference.
    """

    values: Mapping[str, pm.RhoWc]
    contrast: pm.Contrast


def s2_contrast(
    scores: Mapping[str, npt.ArrayLike],
    cells: CellTable,
    quotas_b: Mapping[str, int],
    replicates: int = pm.PHASE5_RESAMPLES,
) -> S2Gate:
    """Computes the S2 contrast on D_b with its paired bootstrap.

    The rows come from set_draws over D_b's distinct images in ascending id
    order (default_rng([0, 5])); every replicate recomputes all three
    `rho_wc` values.

    Args:
        scores: D_b scores of each of HEADS.
        cells: The D_b cells, in score order.
        quotas_b: The D_b quota map.
        replicates: Bootstrap replicates.

    Returns:
        The per-head D_b values and the contrast with its 95% interval.

    Raises:
        ValueError: A head's scores are missing.
    """
    missing = [name for name in HEADS if name not in scores]
    if missing:
        raise ValueError(f"Missing scores for {missing}")
    items = [
        ps.Items(
            score=np.asarray(scores[name], dtype=np.float64),
            count=cells.count,
            category=cells.category,
            image=cells.image_id,
        )
        for name in HEADS
    ]
    contrast = pm.paired_contrast(
        lambda lin, mid, nl: gate_difference(lin, mid, nl, quotas_b),
        pm.set_draws(cells.image_id, replicates),
        *items,
    )
    return S2Gate(
        values={
            name: pm.rho_wc_report(value, quotas_b)
            for name, value in zip(HEADS, items, strict=True)
        },
        contrast=contrast,
    )


def kept_scores(raw: covariates.RawDetections) -> FloatArray:
    """Returns the scores of the boxes NMS keeps at the lowest threshold.

    Greedy NMS decides each box from higher-scored boxes only, so the boxes
    kept at a threshold t are exactly these kept boxes with score >= t:
    counting them reproduces covariates.summarize_detections(det_score=t)
    .det_count (clipped boxes, empty boxes dropped, NMS_IOU) at every t of
    DREF_THRESHOLDS.

    Args:
        raw: OWLv2 outputs for one item and its category query.

    Returns:
        Kept scores in descending order.
    """
    boxes = covariates._clipped(raw.boxes, raw.width, raw.height)
    proper = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    scores = raw.scores[proper]
    kept = covariates._nms_count(
        boxes[proper], scores, DREF_THRESHOLDS[0], phase3_decision.NMS_IOU
    )
    return np.sort(scores[kept])[::-1]


class Detector(Protocol):
    """The detection interface of covariates.OwlDetector."""

    def detect(
        self,
        images: Sequence[Image.Image],
        queries: Sequence[str],
        *,
        batch_size: int = 8,
    ) -> list[covariates.RawDetections]:
        """Runs the detector with one query per image."""
        ...


def detect_kept(
    detector: Detector,
    images: Sequence[Image.Image],
    categories: Sequence[str],
    *,
    batch_size: int = 8,
) -> list[FloatArray]:
    """Runs OWLv2 on D items and keeps the cacheable NMS scores.

    The GPU step of D_ref: each item's image is queried with
    covariates.detector_query of its category.

    Args:
        detector: A covariates.OwlDetector on the pinned DETECTOR_FILES.
        images: The image of each item.
        categories: The category of each item, same order.
        batch_size: Images per forward pass.

    Returns:
        kept_scores of each item.

    Raises:
        ValueError: The numbers of images and categories differ.
    """
    if len(images) != len(categories):
        raise ValueError("Need exactly one category per image")
    queries = [covariates.detector_query(name) for name in categories]
    raw = detector.detect(images, queries, batch_size=batch_size)
    return [kept_scores(item) for item in raw]


def dref_counts(kept: Sequence[FloatArray], threshold: float) -> IntArray:
    """Counts the kept boxes at or above a threshold for every item.

    Args:
        kept: kept_scores of each item.
        threshold: Minimum score, inclusive.

    Returns:
        The D_ref count of each item.
    """
    return np.array(
        [int(np.count_nonzero(k >= threshold)) for k in kept], dtype=np.int64
    )


def dref_rho(
    kept: Sequence[FloatArray],
    cells: CellTable,
    quotas: Mapping[str, int],
    threshold: float,
) -> pm.RhoWc:
    """Scores the D_ref count as the item score on one set.

    Args:
        kept: kept_scores of each cell.
        cells: The cells, same order.
        quotas: The set's quota map.
        threshold: The score threshold.

    Returns:
        `rho_wc` of the counts, weighted and unweighted.
    """
    items = ps.Items(
        score=dref_counts(kept, threshold).astype(np.float64),
        count=cells.count,
        category=cells.category,
        image=cells.image_id,
    )
    return pm.rho_wc_report(items, quotas)


@dataclasses.dataclass(frozen=True)
class DrefFit:
    """The D_ref threshold tuned on D_a.

    Attributes:
        threshold: The chosen threshold.
        curve: D_a `rho_wc` at every threshold of DREF_THRESHOLDS.
        d_a: D_a `rho_wc` at the chosen threshold.
    """

    threshold: float
    curve: tuple[float | None, ...]
    d_a: float


def tune_dref(
    kept_a: Sequence[FloatArray],
    cells_a: CellTable,
    quotas_a: Mapping[str, int],
) -> DrefFit:
    """Tunes the D_ref threshold by D_a `rho_wc` of the count.

    Args:
        kept_a: kept_scores of each D_a cell.
        cells_a: The D_a cells, same order.
        quotas_a: The D_a quota map.

    Returns:
        The highest D_a value over DREF_THRESHOLDS, ties going to the lower
        threshold.

    Raises:
        ValueError: Every threshold is undefined on D_a.
    """
    curve = tuple(
        dref_rho(kept_a, cells_a, quotas_a, t).weighted for t in DREF_THRESHOLDS
    )
    best, d_a = _chosen(curve)
    return DrefFit(threshold=DREF_THRESHOLDS[best], curve=curve, d_a=d_a)


def _chosen(values: Sequence[float | None]) -> tuple[int, float]:
    best: tuple[int, float] | None = None
    for index, value in enumerate(values):
        if value is not None and (best is None or value > best[1]):
            best = (index, value)
    if best is None:
        raise ValueError("Every D_a value is undefined")
    return best


def s2_record(
    heads: FittedHeads,
    gate: S2Gate,
    descriptive: Mapping[str, Mapping[str, pm.RhoWc]],
    dref: DrefFit,
    dref_b: pm.RhoWc,
) -> dict[str, Any]:
    """Builds the JSON-ready S2 result record.

    Args:
        heads: The fitted heads.
        gate: The D_b contrast.
        descriptive: Head values per descriptive set, for example T1, T3.
        dref: The D_a-tuned D_ref threshold.
        dref_b: D_ref on D_b.

    Returns:
        Chosen settings and D_a curves, D_a and D_b values per head, the
        contrast with its interval, the descriptive values and D_ref.
    """
    return {
        "heads": {
            "H_lin": _ridge_record(heads.lin),
            "H_mid": _ridge_record(heads.mid),
            "H_nl": {
                "learning_rate": heads.nl.learning_rate,
                "epoch": heads.nl.epoch,
                "d_a": heads.nl.d_a,
                "d_a_curve": {
                    str(lr): list(values)
                    for lr, values in heads.nl.curve.items()
                },
            },
        },
        "d_b": {
            name: dataclasses.asdict(value)
            for name, value in gate.values.items()
        },
        "contrast": {
            "point": gate.contrast.point,
            "interval": dataclasses.asdict(gate.contrast.interval),
            "level": pm.CONTRAST_LEVEL,
            "replicates": len(gate.contrast.replicates),
        },
        "descriptive": {
            set_name: {
                name: dataclasses.asdict(value)
                for name, value in values.items()
            }
            for set_name, values in descriptive.items()
        },
        "d_ref": {
            "threshold": dref.threshold,
            "d_a": dref.d_a,
            "d_a_curve": list(dref.curve),
            "d_b": dataclasses.asdict(dref_b),
        },
    }


def _ridge_record(fit: RidgeFit) -> dict[str, Any]:
    return {
        "alpha": fit.alpha,
        "d_a": fit.d_a,
        "d_a_curve": list(fit.curve),
    }
