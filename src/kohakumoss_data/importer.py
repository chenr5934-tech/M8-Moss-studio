"""Import any source into the native `moss_shard` format (shards + catalog.db)."""

import gc
import os
import shutil
import tempfile
import uuid

from kohakumoss_data.format.catalog import write_catalog
from kohakumoss_data.format.shard import SHARD_BYTES, ShardWriter, codec_of
from kohakumoss_data.seeds import content_hash


def _swap_into_place(stage: str, out_dir: str) -> None:
    """Replace `out_dir` with the fully written `stage` directory."""
    if not os.path.exists(out_dir):
        os.replace(stage, out_dir)
        return
    backup = f"{out_dir}.old-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    os.replace(out_dir, backup)
    try:
        os.replace(stage, out_dir)
    except BaseException:
        os.replace(backup, out_dir)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def import_source(source, out_dir: str, shard_bytes: int = SHARD_BYTES) -> int:
    """Copy every image of `source` into `out_dir`; rows keep their metadata, gain
    `shard:index` locators and a content hash. Returns the image count. The import is
    staged beside `out_dir` and swapped in only after all shards and the catalog exist."""
    out_dir = os.path.abspath(out_dir)
    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    stage = tempfile.mkdtemp(
        prefix=os.path.basename(out_dir) + ".import-", dir=parent
    )
    try:
        writer = ShardWriter(stage, shard_bytes)
        rows = []
        try:
            for row in source.scan():
                data = source.open(row.locator)
                digest = content_hash(data)
                row.extra = {**row.extra, "hash": digest, "origin": row.locator}
                row.locator = writer.add(
                    data,
                    min(row.w, 65535),
                    min(row.h, 65535),
                    codec_of(row.extra["origin"]),
                    row.has_alpha,
                    int(digest[:16], 16),
                )
                rows.append(row)
        finally:
            writer.close()
        count = write_catalog(os.path.join(stage, "catalog.db"), rows)
        gc.collect()  # release catalog handles before the directory rename
        _swap_into_place(stage, out_dir)
        return count
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
