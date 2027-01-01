"""
Benchmark throughput (images/sec) of the transformer data augmentation pipeline.

Usage:
    poetry run python -m training.transformer.benchmark_augmentation
    poetry run python -m training.transformer.benchmark_augmentation --num-images 200 --breakdown
    poetry run python -m training.transformer.benchmark_augmentation --workers 12 --num-images 1000
    poetry run python -m training.transformer.benchmark_augmentation --mode full --num-images 200
"""

import argparse
import multiprocessing
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from homr.staff_parsing import add_image_into_tr_omr_canvas
from homr.type_definitions import NDArray
from training.omr_datasets.convert_grandstaff import grandstaff_train_index
from training.omr_datasets.convert_lieder import lieder_train_index
from training.omr_datasets.convert_pdmx import pdmx_train_index
from training.omr_datasets.photo_index import photos_train_index
from training.transformer import image_utils
from training.transformer.image_utils import (
    distort_image,
    prepare_for_tensor,
    random_staff_crop,
    read_crop_info,
    read_image_to_ndarray,
)

GIT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_INDICES = [
    lieder_train_index,
    grandstaff_train_index,
    pdmx_train_index,
    photos_train_index,
]


def _resolve_image_path(raw_path: str) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str(GIT_ROOT / path)


def _sample_image_paths(index_paths: list[str], count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    per_index_lists: list[list[str]] = []
    for index_path in index_paths:
        with open(index_path) as f:
            entries = [line.strip().split(",")[0] for line in f if line.strip()]
        if entries:
            per_index_lists.append(entries)

    if not per_index_lists:
        raise ValueError("No image entries found in the provided index files.")

    # Sample evenly across datasets (matching equal dataset weights in train.py)
    sampled: list[str] = []
    base_share, remainder = divmod(count, len(per_index_lists))
    for i, entries in enumerate(per_index_lists):
        target = base_share + (1 if i < remainder else 0)
        pool = entries.copy()
        rng.shuffle(pool)
        picked: list[str] = []
        idx = 0
        while len(picked) < target and idx < len(pool):
            resolved = _resolve_image_path(pool[idx])
            idx += 1
            if os.path.exists(resolved):
                picked.append(resolved)
        if not picked:
            continue
        while len(picked) < target:
            picked.append(rng.choice(picked))
        sampled.extend(picked)

    if not sampled:
        raise ValueError("None of the sampled image paths exist on disk.")

    rng.shuffle(sampled)
    return sampled[:count]


def _preload_cropped_images(paths: list[str], seed: int) -> list[NDArray]:
    random.seed(seed)
    np.random.seed(seed)
    images: list[NDArray] = []
    for path in paths:
        img = read_image_to_ndarray(path)
        crop_info = read_crop_info(path)
        if crop_info is not None:
            img = random_staff_crop(img, crop_info)
        images.append(img)
    return images


def _run_full_prepare(path: str) -> NDArray:
    img = read_image_to_ndarray(path)
    crop_info = read_crop_info(path)
    if crop_info is not None:
        img = random_staff_crop(img, crop_info)
    img = distort_image(img, allow_occlusions=True)
    img = add_image_into_tr_omr_canvas(img)
    return prepare_for_tensor(img)


_worker_items: list[Any] = []
_worker_warmup_items: list[Any] = []


def _worker_warmup(args: tuple[str, int]) -> int:
    mode, seed = args
    random.seed(seed)
    np.random.seed(seed)
    for item in _worker_warmup_items:
        if mode == "augment":
            distort_image(item, allow_occlusions=True)
        else:
            _run_full_prepare(item)
    return len(_worker_warmup_items)


def _worker_run(args: tuple[str, list[int], int]) -> int:
    mode, indices, seed = args
    random.seed(seed)
    np.random.seed(seed)
    for idx in indices:
        item = _worker_items[idx]
        if mode == "augment":
            distort_image(item, allow_occlusions=True)
        else:
            _run_full_prepare(item)
    return len(indices)


def _chunk_indices(n_items: int, n_chunks: int) -> list[list[int]]:
    all_indices = list(range(n_items))
    return [all_indices[i::n_chunks] for i in range(n_chunks) if all_indices[i::n_chunks]]


def _run_single_process(
    mode: str,
    warmup_items: list[Any],
    bench_items: list[Any],
    seed: int,
    breakdown: bool,
) -> tuple[float, list[float], dict[str, float]]:
    random.seed(seed)
    np.random.seed(seed)

    for item in warmup_items:
        if mode == "augment":
            distort_image(item, allow_occlusions=True)
        else:
            _run_full_prepare(item)

    stage_totals: dict[str, float] = {}
    originals: dict[str, Any] = {}
    orig_geo: Any = None

    if breakdown:
        # Ensure geometric transform pipeline is initialized before wrapping it
        if True not in image_utils._geometric_transforms:
            image_utils._geometric_transforms[True] = image_utils._make_geometric_transforms(True)

        wrapped_names = [
            "warp_image_randomly",
            "_find_ink",
            "apply_ink_color_shift",
            "apply_background_augmentation",
            "apply_text_injection",
            "apply_augraphy",
            "apply_clahe",
            "_enforce_min_staff_contrast",
        ]
        for name in wrapped_names:
            stage_totals[name] = 0.0
            fn = getattr(image_utils, name)
            originals[name] = fn

            def _make_wrapper(stage_name: str, orig_fn: Any) -> Any:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    t0 = time.perf_counter()
                    res = orig_fn(*args, **kwargs)
                    stage_totals[stage_name] += time.perf_counter() - t0
                    return res

                return _wrapped

            setattr(image_utils, name, _make_wrapper(name, fn))

        stage_totals["geometric_transforms"] = 0.0
        orig_geo = image_utils._geometric_transforms[True]

        def _wrapped_geo(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            res = orig_geo(*args, **kwargs)
            stage_totals["geometric_transforms"] += time.perf_counter() - t0
            return res

        image_utils._geometric_transforms[True] = _wrapped_geo

    per_image_times: list[float] = []
    try:
        random.seed(seed + 1)
        np.random.seed(seed + 1)
        start = time.perf_counter()
        for item in bench_items:
            t0 = time.perf_counter()
            if mode == "augment":
                distort_image(item, allow_occlusions=True)
            else:
                _run_full_prepare(item)
            per_image_times.append(time.perf_counter() - t0)
        elapsed = time.perf_counter() - start
    finally:
        if breakdown:
            for name, orig_fn in originals.items():
                setattr(image_utils, name, orig_fn)
            if orig_geo is not None:
                image_utils._geometric_transforms[True] = orig_geo

    return elapsed, per_image_times, stage_totals


def _run_multi_process(
    mode: str,
    warmup_items: list[Any],
    bench_items: list[Any],
    workers: int,
    seed: int,
) -> float:
    global _worker_items, _worker_warmup_items  # noqa: PLW0603
    _worker_warmup_items = warmup_items
    _worker_items = bench_items

    warmup_tasks = [(mode, seed + i) for i in range(workers)]
    bench_tasks = [
        (mode, chunk, seed + 1000 + i)
        for i, chunk in enumerate(_chunk_indices(len(bench_items), workers))
    ]
    ctx = multiprocessing.get_context("fork")
    try:
        with ctx.Pool(processes=workers) as pool:
            if warmup_items:
                pool.map(_worker_warmup, warmup_tasks)
            start = time.perf_counter()
            pool.map(_worker_run, bench_tasks)
            elapsed = time.perf_counter() - start
    finally:
        _worker_items = []
        _worker_warmup_items = []
    return elapsed


def _format_report(
    mode: str,
    num_images: int,
    workers: int,
    elapsed: float,
    per_image_times: list[float],
    stage_totals: dict[str, float],
) -> str:
    img_per_sec = num_images / elapsed if elapsed > 0 else float("inf")
    lines = [
        f"Mode:        {mode}",
        f"Images:      {num_images}",
        f"Workers:     {workers}",
        f"Elapsed:     {elapsed:.2f} s",
        f"Throughput:  {img_per_sec:.2f} images/sec",
    ]
    if per_image_times:
        ms = [t * 1000.0 for t in per_image_times]
        ms_sorted = sorted(ms)
        p95_idx = min(len(ms_sorted) - 1, int(0.95 * len(ms_sorted)))
        lines.append(
            f"Per image:   mean={statistics.mean(ms):.2f} ms  "
            f"median={statistics.median(ms):.2f} ms  "
            f"p95={ms_sorted[p95_idx]:.2f} ms"
        )
    if stage_totals:
        lines.append("")
        lines.append("Stage breakdown (distort_image):")
        accounted = sum(stage_totals.values())
        other = max(0.0, elapsed - accounted)
        rows = sorted(stage_totals.items(), key=lambda kv: kv[1], reverse=True)
        rows.append(("other", other))
        for name, total_s in rows:
            avg_ms = (total_s / num_images) * 1000.0
            pct = (total_s / elapsed * 100.0) if elapsed > 0 else 0.0
            lines.append(f"  {name:<32s} {avg_ms:7.2f} ms/img  ({pct:5.1f}%)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark transformer data augmentation throughput (images/sec)."
    )
    parser.add_argument(
        "--index",
        action="append",
        dest="indices",
        help="Dataset index file(s) to sample from (repeatable). Defaults to available train sets.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=400,
        help="Number of images to benchmark (default: 200).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of warmup images per worker before timing (default: 10).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of worker processes (default: 1; train.py uses 12).",
    )
    parser.add_argument(
        "--mode",
        choices=["augment", "full"],
        default="augment",
        help=(
            "'augment' times distort_image on preloaded images; "
            "'full' times disk read, crop, distort_image, canvas, and grayscale."
        ),
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Print per-stage timing breakdown (only with --workers 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling and augmentation (default: 42).",
    )
    args = parser.parse_args()

    if args.breakdown and args.workers != 1:
        parser.error("--breakdown is only supported with --workers 1.")

    if args.indices:
        index_paths = args.indices
    else:
        index_paths = [p for p in DEFAULT_INDICES if os.path.exists(p)]
        if not index_paths:
            parser.error("No default training index files found. Pass --index <path/to/index.txt>.")

    total_needed = args.warmup + args.num_images
    paths = _sample_image_paths(index_paths, total_needed, seed=args.seed)
    warmup_paths = paths[: args.warmup]
    bench_paths = paths[args.warmup :]

    if args.mode == "augment":
        warmup_items: list[Any] = _preload_cropped_images(warmup_paths, seed=args.seed)
        bench_items: list[Any] = _preload_cropped_images(bench_paths, seed=args.seed + 100)
    else:
        warmup_items = warmup_paths
        bench_items = bench_paths

    if args.workers == 1:
        elapsed, per_image_times, stage_totals = _run_single_process(
            args.mode,
            warmup_items,
            bench_items,
            seed=args.seed,
            breakdown=args.breakdown,
        )
    else:
        elapsed = _run_multi_process(
            args.mode,
            warmup_items,
            bench_items,
            workers=args.workers,
            seed=args.seed,
        )
        per_image_times = []
        stage_totals = {}

    report = _format_report(
        mode=args.mode,
        num_images=len(bench_items),
        workers=args.workers,
        elapsed=elapsed,
        per_image_times=per_image_times,
        stage_totals=stage_totals,
    )
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
