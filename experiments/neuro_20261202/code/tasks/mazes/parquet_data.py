"""Load the released 39x39 routes through CTM's existing maze preprocessing."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from data.custom_datasets import MazeImageFolder

COLUMNS = ["image", "solution_path"]


def decode(row):
    with Image.open(BytesIO(row["image"]["bytes"])) as image:
        return np.asarray(image.convert("RGB"))


class MazeParquet(MazeImageFolder):
    def __init__(self, path, which_set, maze_route_length, expand_range):
        if maze_route_length != 100:
            raise ValueError("Released 39x39 parquet contains 100 actions per maze")
        self.which_set = which_set
        self.augment_p = 0.5
        self.expand_range = expand_range
        table = pq.read_table(path, columns=COLUMNS)
        self.preloaded_samples = np.empty((len(table), 39, 39, 3), dtype=np.float32)
        for index, row in enumerate(table.column("image")):
            self.preloaded_samples[index] = decode({"image": row.as_py()}) / 255.0
        self.all_paths = np.asarray(table.column("solution_path").to_pylist(), dtype=np.int64)
        if self.all_paths.shape != (len(table), 100) or not ((0 <= self.all_paths) & (self.all_paths < 5)).all():
            raise ValueError(f"Invalid route labels in {path}")
        print(f"Loaded {len(table)} released 39x39 mazes from {path}", flush=True)


def prepare(run):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "official_maze_eval"))
    from evaluate import COLORS, route_outcomes

    source = run / "official_train.parquet"
    digest = sha256(source.read_bytes()).hexdigest()
    assert digest == "8f6d5c537cfa93d86aac7bf77bb5534149154d9ab6338f7cedddf6d6c5c758f2"
    table = pq.read_table(source, columns=COLUMNS)
    assert len(table) == 45000
    order = np.random.default_rng(412).permutation(len(table))
    for split, indices in (("train", order[1000:]), ("test", order[:1000])):
        path = run / "data" / "large" / f"{split}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not path.exists()
        part = table.take(np.sort(indices))
        reached = 0
        for batch in part.to_batches(max_chunksize=256):
            rows = batch.to_pylist()
            images = np.stack([decode(row) for row in rows])
            actions = np.asarray([row["solution_path"] for row in rows], dtype=np.int64)
            assert images.shape == (len(rows), 39, 39, 3)
            assert (images[..., None, :] == COLORS).all(-1).any(-1).all()
            assert actions.shape == (len(rows), 100) and ((0 <= actions) & (actions < 5)).all()
            solved, illegal = route_outcomes(images, actions)
            assert not illegal.any() and (solved | (actions != 4).all(1)).all()
            reached += int(solved.sum())
        pq.write_table(part, path)
        print(f"{split}: {len(part)} legal routes, {reached} reach goal within 100 actions", flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
