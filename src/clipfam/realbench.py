"""Streams the Phase 3 real counting benchmarks and builds their prompts.

Each benchmark is read in two streaming passes with pyarrow `iter_batches`,
which decodes one row group at a time, so memory is bounded by the largest
row group, not by the shard. A scan (`scan_countbench`, `scan_pixmo`,
`scan_tallyqa`) turns the rows into `phase3_registry.CountItem` objects and
keeps no image bytes; `iter_images` then yields each distinct image once,
with its SHA-256 identity, so items that share an image share one
embedding. The noun-phrase rule, the singular form and the prompt texts
follow sections 3.2 and 3.3 of the Phase 3 design.

Item order is deterministic: shards in the order given (pass them in the
order of `phase3_registry.PHASE3_DATASET_FILES`), then rows in shard order;
a merged TallyQA item sits at the position of its first row.
"""

from collections.abc import Iterator
from collections.abc import Sequence
from collections.abc import Set
import dataclasses
import json
import pathlib
import re
from typing import Any

from pyarrow import parquet

from clipfam import captions
from clipfam import countbench
from clipfam import features
from clipfam import phase3_registry

STOP = frozenset(
    {
        "are",
        "is",
        "were",
        "was",
        "do",
        "does",
        "did",
        "can",
        "could",
        "have",
        "has",
        "had",
        "will",
        "would",
        "should",
        "in",
        "on",
        "at",
        "of",
        "that",
        "who",
        "which",
        "with",
        "shown",
        "pictured",
        "visible",
        "appear",
        "appears",
        "there",
        "here",
        "you",
        "we",
        "they",
        "it",
    }
)
"""Tokens that end a noun phrase."""
EXCLUDED_TOKENS = frozenset({"the", "a", "an", "s", "t", "or", "not"})
"""Tokens whose presence in a noun phrase drops the item."""
MAX_PHRASE_TOKENS = 3
"""Longest noun phrase kept, in tokens."""
DROP_REASONS = ("not_how_many", "empty_phrase", "too_long", "excluded_token")
"""Drop conditions of the rule, in the order they are checked."""
DEFAULT_NLTK_DIR = "data/nltk_data"
"""WordNet directory, the same default as `features.wordnet_features`."""

REAL_TEMPLATES: tuple[str, ...] = captions.COUNT_TEMPLATES[:5]
"""Templates of the `ensemble` prompts."""
SINGLE_TEMPLATE = "a photo of {n} {noun}"
"""Template of the `single` prompt, always in word format."""
PROMPT_STYLES = ("single", "ensemble")
"""Prompt styles built here; `swap` stays in `countbench`."""

COUNTBENCH_IMAGE_COLUMN = "image"
COUNTBENCH_QUESTION_COLUMN = "question"
COUNTBENCH_COUNT_COLUMN = "number"
PIXMO_IMAGE_COLUMN = "image"
PIXMO_HASH_COLUMN = "image_sha256"
PIXMO_COUNT_COLUMN = "count"
PIXMO_LABEL_COLUMN = "label"
TALLYQA_IMAGE_COLUMN = "media"
"""A list of images per row; exactly one is required."""
TALLYQA_MESSAGES_COLUMN = "messages"
"""Chat-style string holding the question; its layout is not verified."""
TALLYQA_ANSWER_COLUMN = "answer"
TALLYQA_SIMPLE_COLUMN = "is_simple"
TALLYQA_EXPECTED_CONSIDERED = 22_262
"""Simple TallyQA questions with an answer in 1..10 (design section 2.1).

A data-integrity gate for the mirror, not an analysis threshold.
"""
TALLYQA_MIN_RETENTION = 0.93
"""Lowest share of those questions the rule may drop to (sections 2.1, 11).

A data-integrity gate for the question extraction, not an analysis
threshold.
"""

_IMAGE_COLUMNS = {
    "countbench": COUNTBENCH_IMAGE_COLUMN,
    "pixmo-test": PIXMO_IMAGE_COLUMN,
    "pixmo-val": PIXMO_IMAGE_COLUMN,
    "tallyqa-simple": TALLYQA_IMAGE_COLUMN,
}
_NON_LETTERS = re.compile("[^a-z ]")
_PLACEHOLDER = re.compile("<[^<>]*>")
_DIGITS = re.compile("[0-9]+")
_USER_ROLES = frozenset({"user", "human"})


@dataclasses.dataclass(frozen=True)
class BenchmarkScan:
    """Items of one benchmark and how many rows each step kept.

    Attributes:
        benchmark: Benchmark key in `phase3_registry.CANDIDATE_COUNTS`.
        items: Items in the documented deterministic order.
        rows_read: Rows in all shards.
        rows_considered: Rows that reached the noun-phrase rule (or, for
            PixMo, that became items): for TallyQA, rows with `is_simple`
            true and an answer in 1..10.
        dropped: `(reason, rows)` for every entry of DROP_REASONS, in order.
        rows_merged: Rows folded into an earlier item with the same image
            and noun phrase and the same answer.
        rows_conflicting: Rows dropped because rows with the same image and
            noun phrase gave different answers.
        hash_mismatches: Indices into `items` whose computed image hash
            differs from the hash stored in the row (PixMo only).
    """

    benchmark: str
    items: tuple[phase3_registry.CountItem, ...]
    rows_read: int
    rows_considered: int
    dropped: tuple[tuple[str, int], ...]
    rows_merged: int
    rows_conflicting: int
    hash_mismatches: tuple[int, ...]

    @property
    def dropped_count(self) -> int:
        """Rows dropped by the noun-phrase rule."""
        return sum(rows for _, rows in self.dropped)

    @property
    def retention(self) -> float:
        """Share of considered rows the rule kept, or 0.0 with none."""
        if not self.rows_considered:
            return 0.0
        return 1.0 - self.dropped_count / self.rows_considered

    def summary(self) -> dict[str, str | int | float]:
        """Returns the counts to write to the result JSON, without items.

        Returns:
            Flat mapping of the benchmark key, item count, row counts, the
            dropped count overall and per reason, retention and the number
            of hash mismatches.
        """
        summary: dict[str, str | int | float] = {
            "benchmark": self.benchmark,
            "items": len(self.items),
            "rows_read": self.rows_read,
            "rows_considered": self.rows_considered,
            "dropped": self.dropped_count,
        }
        for reason, rows in self.dropped:
            summary[f"dropped_{reason}"] = rows
        summary["retention"] = self.retention
        summary["rows_merged"] = self.rows_merged
        summary["rows_conflicting"] = self.rows_conflicting
        summary["hash_mismatches"] = len(self.hash_mismatches)
        return summary


@dataclasses.dataclass(frozen=True)
class PromptSet:
    """Class prompt texts of one style for a set of noun phrases.

    Attributes:
        style: One of PROMPT_STYLES.
        noun_phrases: Distinct noun phrases, sorted.
        counts: Candidate counts in the order given.
        texts: `texts[p][k]` holds the texts of `noun_phrases[p]` at
            `counts[k]`: one text for `single`, ten for `ensemble`.
    """

    style: str
    noun_phrases: tuple[str, ...]
    counts: tuple[int, ...]
    texts: tuple[tuple[tuple[str, ...], ...], ...]


def noun_phrase(question: str) -> tuple[str | None, str | None]:
    """Applies the noun-phrase rule to a counting question.

    The question is lowercased, every character outside a-z and space
    becomes a space, and spaces are collapsed. The phrase is the run of
    tokens after the leading "how many" up to, not including, the first
    token in STOP or the end of the question.

    Args:
        question: Question text.

    Returns:
        `(phrase, None)` when the item is kept, otherwise `(None, reason)`
        with the first failing entry of DROP_REASONS.
    """
    tokens = _NON_LETTERS.sub(" ", question.lower()).split()
    if tokens[:2] != ["how", "many"]:
        return None, "not_how_many"
    phrase: list[str] = []
    for token in tokens[2:]:
        if token in STOP:
            break
        phrase.append(token)
    if not phrase:
        return None, "empty_phrase"
    if len(phrase) > MAX_PHRASE_TOKENS:
        return None, "too_long"
    if EXCLUDED_TOKENS.intersection(phrase):
        return None, "excluded_token"
    return " ".join(phrase), None


def _load_wordnet(data_dir: str | pathlib.Path) -> Any:
    return features._load_wordnet(pathlib.Path(data_dir))


def _singular_token(token: str, wordnet: Any) -> str:
    if token == "people":
        return "person"
    singular = wordnet.morphy(token, "n")
    return str(singular) if singular else token


def _singular(phrase: str, wordnet: Any) -> str:
    *head, last = phrase.split(" ")
    return " ".join([*head, _singular_token(last, wordnet)])


def singular_phrase(
    phrase: str, *, data_dir: str | pathlib.Path = DEFAULT_NLTK_DIR
) -> str:
    """Returns a noun phrase with its last token in singular form.

    The last token becomes "person" if it is "people", otherwise WordNet's
    `morphy(token, "n")` when that returns a value, otherwise it is kept.

    Args:
        phrase: Noun phrase with single spaces between tokens.
        data_dir: WordNet directory for `features._load_wordnet`.

    Returns:
        The phrase with the singular last token.
    """
    return _singular(phrase, _load_wordnet(data_dir))


def tallyqa_question(messages: str) -> str:
    """Extracts the question from a TallyQA mirror `messages` value.

    The pinned mirror stores a JSON list with one user turn whose text is
    under "question" (amendment A11). A JSON list of turns is read from its
    first user turn (role or "from" equal to user or human, ignoring case),
    else its first turn; the turn text is its "content", "value" or
    "question", or the joined "text" parts of a list. A value that is not
    JSON is used as it is.
    Markup such as "<image>" is removed, and the text ends at its first "?"
    (kept), the end of the question, so trailing instructions are cut.

    Args:
        messages: Raw value of TALLYQA_MESSAGES_COLUMN.

    Returns:
        The question text, stripped.
    """
    try:
        decoded: Any = json.loads(messages)
    except json.JSONDecodeError:
        decoded = messages
    if isinstance(decoded, list) and decoded:
        turns = [turn for turn in decoded if isinstance(turn, dict)]
        users = [
            turn
            for turn in turns
            if str(turn.get("role", turn.get("from", ""))).lower()
            in _USER_ROLES
        ]
        turn = (users or turns or [{}])[0]
        decoded = turn.get(
            "content", turn.get("value", turn.get("question", ""))
        )
    if isinstance(decoded, list):
        decoded = " ".join(
            str(part["text"])
            for part in decoded
            if isinstance(part, dict) and "text" in part
        )
    text = _PLACEHOLDER.sub(" ", str(decoded))
    question, mark, _ = text.partition("?")
    return (question + mark).strip()


def verify_tallyqa_scan(scan: BenchmarkScan) -> None:
    """Checks a TallyQA scan against the row facts of the design.

    Args:
        scan: Result of `scan_tallyqa` over all pinned shards.

    Raises:
        ValueError: `rows_considered` differs from
            TALLYQA_EXPECTED_CONSIDERED, or retention is below
            TALLYQA_MIN_RETENTION, which means the shards or the question
            extraction do not match the mirror the design read.
    """
    if scan.rows_considered != TALLYQA_EXPECTED_CONSIDERED:
        raise ValueError(
            f"TallyQA rows considered {scan.rows_considered}, expected "
            f"{TALLYQA_EXPECTED_CONSIDERED}"
        )
    if scan.retention < TALLYQA_MIN_RETENTION:
        raise ValueError(
            f"TallyQA retention {scan.retention:.4f} is below "
            f"{TALLYQA_MIN_RETENTION}"
        )


def _check_batch_size(batch_size: int) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")


def _iter_rows(
    paths: Sequence[str | pathlib.Path],
    columns: Sequence[str],
    batch_size: int,
) -> Iterator[tuple[Any, ...]]:
    _check_batch_size(batch_size)
    for path in paths:
        with parquet.ParquetFile(path) as source:
            for batch in source.iter_batches(
                batch_size=batch_size, columns=list(columns)
            ):
                values = [batch.column(name).to_pylist() for name in columns]
                yield from zip(*values, strict=True)


def _first_image_bytes(value: Any) -> bytes | None:
    if isinstance(value, list):
        value = value[0] if value else None
    payload = value.get("bytes") if isinstance(value, dict) else None
    return payload if isinstance(payload, bytes) else None


def _image_bytes(value: Any) -> bytes:
    if isinstance(value, list) and len(value) != 1:
        raise ValueError(
            f"Row must embed exactly one image, found {len(value)}"
        )
    payload = _first_image_bytes(value)
    if payload is None:
        raise ValueError("Parquet image is missing embedded bytes")
    return payload


def _no_drops() -> dict[str, int]:
    return dict.fromkeys(DROP_REASONS, 0)


def scan_countbench(
    path: str | pathlib.Path,
    *,
    batch_size: int = 64,
    data_dir: str | pathlib.Path = DEFAULT_NLTK_DIR,
) -> BenchmarkScan:
    """Builds one CountBenchQA item per row that passes the rule.

    The category is the singular form of the last token of the noun phrase.

    Args:
        path: Local CountBenchQA parquet file.
        batch_size: Rows per Arrow batch.
        data_dir: WordNet directory for the singular form.

    Returns:
        The scan of benchmark "countbench".

    Raises:
        ValueError: Invalid batch size, a count outside
            `countbench.COUNTBENCH_COUNTS`, or missing image bytes.
    """
    wordnet = _load_wordnet(data_dir)
    dropped = _no_drops()
    items: list[phase3_registry.CountItem] = []
    rows_read = 0
    columns = (
        COUNTBENCH_IMAGE_COLUMN,
        COUNTBENCH_QUESTION_COLUMN,
        COUNTBENCH_COUNT_COLUMN,
    )
    for image, question, count in _iter_rows([path], columns, batch_size):
        rows_read += 1
        if count not in countbench.COUNTBENCH_COUNTS:
            raise ValueError(f"Unsupported CountBench count: {count!r}")
        phrase, reason = noun_phrase(str(question))
        if phrase is None:
            dropped[str(reason)] += 1
            continue
        items.append(
            phase3_registry.CountItem(
                phase3_registry.image_sha256(_image_bytes(image)),
                phrase,
                count,
                _singular_token(phrase.split(" ")[-1], wordnet),
                "countbench",
            )
        )
    return BenchmarkScan(
        "countbench",
        tuple(items),
        rows_read,
        rows_read,
        tuple(dropped.items()),
        0,
        0,
        (),
    )


def scan_pixmo(
    paths: Sequence[str | pathlib.Path],
    benchmark: str,
    *,
    batch_size: int = 16,
) -> BenchmarkScan:
    """Builds one PixMo-Count item per row of the mirror.

    The noun phrase is the label with "/" replaced by " or ", otherwise
    verbatim; the category is the label. A row whose computed image hash
    differs from its stored `image_sha256` is kept and flagged.

    Args:
        paths: Local mirror shards of one split, in pinned order.
        benchmark: "pixmo-test" or "pixmo-val".
        batch_size: Rows per Arrow batch.

    Returns:
        The scan, with `hash_mismatches` listing the flagged items.

    Raises:
        ValueError: Not a PixMo key, invalid batch size, a count outside the
            candidate counts, an empty label, or missing image bytes.
    """
    if benchmark not in ("pixmo-test", "pixmo-val"):
        raise ValueError(f"Not a PixMo benchmark key: {benchmark}")
    items: list[phase3_registry.CountItem] = []
    mismatches: list[int] = []
    columns = (
        PIXMO_IMAGE_COLUMN,
        PIXMO_HASH_COLUMN,
        PIXMO_COUNT_COLUMN,
        PIXMO_LABEL_COLUMN,
    )
    for image, stored, count, label in _iter_rows(paths, columns, batch_size):
        digest = phase3_registry.image_sha256(_image_bytes(image))
        if digest != stored:
            mismatches.append(len(items))
        items.append(
            phase3_registry.CountItem(
                digest, label.replace("/", " or "), count, label, benchmark
            )
        )
    return BenchmarkScan(
        benchmark,
        tuple(items),
        len(items),
        len(items),
        tuple(_no_drops().items()),
        0,
        0,
        tuple(mismatches),
    )


def _tallyqa_count(answer: Any, is_simple: Any) -> int | None:
    text = str(answer).strip()
    if is_simple is not True or not _DIGITS.fullmatch(text):
        return None
    count = int(text)
    return (
        count
        if count in phase3_registry.CANDIDATE_COUNTS["tallyqa-simple"]
        else None
    )


def scan_tallyqa(
    paths: Sequence[str | pathlib.Path],
    *,
    batch_size: int = 64,
    data_dir: str | pathlib.Path = DEFAULT_NLTK_DIR,
) -> BenchmarkScan:
    """Builds the merged TallyQA simple items.

    Rows enter when `is_simple` is true and the answer is an integer in
    1..10. Rows with the same (image hash, noun phrase) are merged into one
    item at the first row's position; if their answers differ, all of them
    are dropped. The category is the singular form of the last token.

    Args:
        paths: Local mirror shards, in pinned order.
        batch_size: Rows per Arrow batch.
        data_dir: WordNet directory for the singular form.

    Returns:
        The scan of benchmark "tallyqa-simple".

    Raises:
        ValueError: Invalid batch size, or a kept row without exactly one
            embedded image.
    """
    wordnet = _load_wordnet(data_dir)
    dropped = _no_drops()
    answers: dict[tuple[str, str], list[int]] = {}
    rows_read = 0
    rows_considered = 0
    columns = (
        TALLYQA_IMAGE_COLUMN,
        TALLYQA_MESSAGES_COLUMN,
        TALLYQA_ANSWER_COLUMN,
        TALLYQA_SIMPLE_COLUMN,
    )
    for media, messages, answer, is_simple in _iter_rows(
        paths, columns, batch_size
    ):
        rows_read += 1
        count = _tallyqa_count(answer, is_simple)
        if count is None:
            continue
        rows_considered += 1
        phrase, reason = noun_phrase(tallyqa_question(str(messages)))
        if phrase is None:
            dropped[str(reason)] += 1
            continue
        key = (phase3_registry.image_sha256(_image_bytes(media)), phrase)
        answers.setdefault(key, []).append(count)
    items: list[phase3_registry.CountItem] = []
    rows_merged = 0
    rows_conflicting = 0
    for (digest, phrase), counts in answers.items():
        if len(set(counts)) > 1:
            rows_conflicting += len(counts)
            continue
        rows_merged += len(counts) - 1
        items.append(
            phase3_registry.CountItem(
                digest,
                phrase,
                counts[0],
                _singular_token(phrase.split(" ")[-1], wordnet),
                "tallyqa-simple",
            )
        )
    return BenchmarkScan(
        "tallyqa-simple",
        tuple(items),
        rows_read,
        rows_considered,
        tuple(dropped.items()),
        rows_merged,
        rows_conflicting,
        (),
    )


def iter_images(
    paths: Sequence[str | pathlib.Path],
    benchmark: str,
    *,
    wanted: Set[str] | None = None,
    batch_size: int = 16,
) -> Iterator[tuple[str, bytes]]:
    """Streams each distinct embedded image of a benchmark once.

    Args:
        paths: Local shards of the benchmark, in pinned order.
        benchmark: Benchmark key; selects the image column.
        wanted: Image hashes to yield; None yields every image. Rows whose
            first image is not wanted are skipped before validation.
        batch_size: Rows per Arrow batch.

    Yields:
        `(image_sha256, image_bytes)` in first-occurrence order.

    Raises:
        ValueError: Unknown benchmark key, invalid batch size, or a wanted
            row without exactly one embedded image.
    """
    if benchmark not in _IMAGE_COLUMNS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    seen: set[str] = set()
    for (image,) in _iter_rows(paths, (_IMAGE_COLUMNS[benchmark],), batch_size):
        first = _first_image_bytes(image)
        digest = "" if first is None else phase3_registry.image_sha256(first)
        if digest in seen or (wanted is not None and digest not in wanted):
            continue
        payload = _image_bytes(image)
        seen.add(digest)
        yield digest, payload


def _check_style(style: str) -> None:
    if style not in PROMPT_STYLES:
        raise ValueError(f"Unknown prompt style: {style}")


def _prompts(noun: str, k: int, style: str) -> tuple[str, ...]:
    if style == "single":
        return (
            SINGLE_TEMPLATE.format(n=captions.numeral(k, "word"), noun=noun),
        )
    texts = []
    for number_format in captions.FORMATS:
        for template in REAL_TEMPLATES:
            filled = (
                template.replace("there are", "there is")
                if k == 1
                else template
            )
            texts.append(
                filled.format(n=captions.numeral(k, number_format), noun=noun)
            )
    return tuple(texts)


def class_prompts(
    phrase: str,
    k: int,
    style: str,
    *,
    data_dir: str | pathlib.Path = DEFAULT_NLTK_DIR,
) -> tuple[str, ...]:
    """Builds the prompt texts of one class (noun phrase, count).

    At k = 1 the noun phrase is singular and "there are" becomes
    "there is", as in `captions.count_captions`. `single` is
    SINGLE_TEMPLATE in word format. `ensemble` has ten texts: formats in
    `captions.FORMATS` order (digit, then word), each with REAL_TEMPLATES
    in order.

    Args:
        phrase: Plural noun phrase.
        k: Candidate count, 1 to 100.
        style: One of PROMPT_STYLES.
        data_dir: WordNet directory, read only when k is 1.

    Returns:
        One text for `single`, ten for `ensemble`.

    Raises:
        ValueError: Unknown style.
    """
    _check_style(style)
    noun = singular_phrase(phrase, data_dir=data_dir) if k == 1 else phrase
    return _prompts(noun, k, style)


def build_prompts(
    phrases: Sequence[str],
    counts: Sequence[int],
    style: str,
    *,
    data_dir: str | pathlib.Path = DEFAULT_NLTK_DIR,
) -> PromptSet:
    """Builds the class prompts of every distinct noun phrase and count.

    Args:
        phrases: Noun phrases, with repeats allowed.
        counts: Candidate counts, such as
            `phase3_registry.CANDIDATE_COUNTS[benchmark]`.
        style: One of PROMPT_STYLES.
        data_dir: WordNet directory, read once and only when 1 is a count.

    Returns:
        The prompt set, phrases sorted and counts in the order given.

    Raises:
        ValueError: Unknown style.
    """
    _check_style(style)
    distinct = tuple(sorted(set(phrases)))
    wordnet = _load_wordnet(data_dir) if 1 in counts else None
    texts = tuple(
        tuple(
            _prompts(_singular(phrase, wordnet) if k == 1 else phrase, k, style)
            for k in counts
        )
        for phrase in distinct
    )
    return PromptSet(style, distinct, tuple(counts), texts)
