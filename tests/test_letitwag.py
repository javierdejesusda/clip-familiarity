import io
from itertools import islice
import json

from PIL import Image
import pyarrow as pa
from pyarrow import parquet
import pytest

from clipfam import concepts
from clipfam import fetch
from clipfam import letitwag


def _shard(path, rows):
    with io.BytesIO() as buffer:
        Image.new("L", (4, 3), 33).save(buffer, format="PNG")
        png = buffer.getvalue()
    table = pa.table(
        {
            "image": [{"bytes": png, "path": None} for _ in rows],
            "label": rows,
        }
    )
    schema = {"info": {"features": {"label": {"names": ["bird", "fish"]}}}}
    parquet.write_table(
        table.replace_schema_metadata({b"huggingface": json.dumps(schema)}),
        path,
    )


def test_reader_decodes_images_and_caps_classes_across_shards(tmp_path):
    paths = [tmp_path / "first.parquet", tmp_path / "second.parquet"]
    _shard(paths[0], [0, 0])
    _shard(paths[1], [0, 1])
    rows = list(letitwag.iter_image_rows(paths, per_class_cap=1, batch_size=1))
    assert [row.label for row in rows] == [0, 1]
    assert [row.label_name for row in rows] == ["bird", "fish"]
    assert all(
        row.image.mode == "RGB" and row.image.size == (4, 3) for row in rows
    )
    assert rows[0].image.getpixel((0, 0)) == (33, 33, 33)
    assert letitwag.shard_class_names(paths[0]) == ("bird", "fish")


def test_reader_only_opens_selected_shards(tmp_path):
    valid = tmp_path / "valid.parquet"
    _shard(valid, [1])
    rows = letitwag.iter_image_rows(
        [tmp_path / "unopened.parquet", valid], shard_indices=[1]
    )
    assert [row.label for row in rows] == [1]


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
def test_real_wag_shard_and_labels():
    (path,) = fetch.fetch_image_shards("let-it-wag", [0])
    names = letitwag.shard_class_names(path)
    rows = list(islice(letitwag.iter_image_rows([path]), 50))
    counts_dir = fetch.fetch_counts()[0].parent
    table, _ = concepts.load_counts(counts_dir, "rampp0.7")
    mapping, report = concepts.map_let_it_wag_labels(names, table)
    print(
        f"Let It Wag: {path.stat().st_size} bytes, {len(rows)} rows, "
        f"{len(names)} classes, {report}"
    )
    assert len(rows) == 50
    assert len(names) == len(mapping) == 290
    assert report["unmatched"] == []
    assert all(row.image.mode == "RGB" for row in rows)


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
def test_real_cifar100_test_shard():
    (path,) = fetch.fetch_image_shards("cifar100")
    names = letitwag.shard_class_names(path)
    row = next(letitwag.iter_image_rows([path]))
    print(f"CIFAR-100 test: {path.stat().st_size} bytes, {len(names)} classes")
    assert len(names) == 100
    assert row.image.size == (32, 32)
    assert row.label_name == names[row.label]


def test_cifar_layout_uses_img_and_fine_labels(tmp_path):
    input_path = tmp_path / "wag.parquet"
    path = tmp_path / "cifar.parquet"
    _shard(input_path, [1])
    table = parquet.read_table(input_path)
    schema = json.loads(table.schema.metadata[b"huggingface"])
    table = table.rename_columns(["img", "fine_label"])
    fields = schema["info"]["features"]
    fields["fine_label"] = fields.pop("label")
    table = table.append_column("coarse_label", pa.array([0]))
    parquet.write_table(
        table.replace_schema_metadata({b"huggingface": json.dumps(schema)}),
        path,
    )
    (row,) = letitwag.iter_image_rows([path])
    assert row.image.size == (4, 3)
    assert row.label == 1
    assert row.label_name == "fish"
