#!/usr/bin/env python
# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Crop global latent hindcasts to a regional forecast grid (see global_latent_store.py).

Reads the hindcast runs (`<root>/<year>/lat*/validation_chkpt*_rank*.zip` + MANIFEST.json), keeps
the global tokens under the regional forecast grid (its cells' ancestors at the global level) and
writes them into a calendar-indexed zarr store. Incremental: inits already written are skipped,
runs whose zips are incomplete are skipped, so it can be re-run as more hindcasts arrive.

    python scripts/extract_global_latent_crop.py extract --out STORE --roots ROOT [ROOT ...]
    python scripts/extract_global_latent_crop.py stats --out STORE  # channel stats, lead error

Several roots may hold the same init (e.g. v1 and v2 of a year): the first one wins.
"""

import argparse
import glob
import json
import logging
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import zarr
from numpy.typing import NDArray

from weathergen.datasets.global_latent_store import slot_of

logger = logging.getLogger("extract_global_latent_crop")

ICON_ZARR = "/e/project1/weatherai/rradev/mch-realch1-fdb-1km-2005-2025-1h-pl13-v2.0.zarr"
DATA_PATHS = ["/e/data1/slmet/ml_training"]


def crop_cell_ids(icon_zarr: str, fe_level: int, rings: int, level: int) -> NDArray:
    """Global-level ancestors of the forecast grid {from_data: ICON, rings} at fe_level."""
    from weathergen.datasets.healpix_grid import resolve_region_cells

    info = {"type": "anemoi", "name": "ICON", "filenames": [icon_zarr]}
    region = {"from_data": True, "rings": rings}
    grid_f = resolve_region_cells(fe_level, region, info, DATA_PATHS)
    return np.unique(grid_f >> (2 * (fe_level - level))).astype(np.int64)


def markers_dir(out: str) -> pathlib.Path:
    return pathlib.Path(str(out).rstrip("/") + ".markers")


def create_store(args) -> None:
    out = args.out
    if os.path.exists(os.path.join(out, "zarr.json")):
        group = zarr.open_group(out, mode="r")
        logger.info(f"store exists: {out} {group['latents'].shape}")
        return

    cells = crop_cell_ids(args.icon_zarr, args.fe_level, args.rings, args.level)
    epoch = np.datetime64(args.epoch, "s")
    end = np.datetime64(args.end, "s")
    step = np.timedelta64(args.step_hours, "h")
    num_slots = int((end - epoch) // step) + 1
    logger.info(f"creating {out}: {num_slots} slots, {args.num_leads} leads, {cells.size} cells")

    group = zarr.open_group(out, mode="w")
    group.attrs.update(
        {
            "epoch": str(epoch),
            "step_seconds": int(step / np.timedelta64(1, "s")),
            "level": args.level,
            "num_leads": args.num_leads,
            "source_model": args.source_model,
            "forecast_grid": {
                "fe_level": args.fe_level,
                "from_data": args.icon_zarr,
                "rings": args.rings,
            },
            "convention": "nested ids, tokenizer convention (phi = lon + 180)",
            "lead_k": "state k of init b covers [b + k*step, b + (k+1)*step); k=0 = encoded input",
        }
    )
    group.create_array(
        "latents",
        shape=(num_slots, args.num_leads, cells.size, args.dim),
        chunks=(1, args.num_leads, cells.size, args.dim),
        dtype="float16",
        fill_value=0,
    )
    group.create_array(
        "registers",
        shape=(num_slots, args.num_leads, args.num_registers, args.dim),
        chunks=(1, args.num_leads, args.num_registers, args.dim),
        dtype="float16",
        fill_value=0,
    )
    group.create_array(
        "available", shape=(num_slots,), chunks=(num_slots,), dtype="bool", fill_value=False
    )
    group.create_array("cell_ids", shape=cells.shape, dtype="int64")
    group["cell_ids"][:] = cells


def complete_zips(run_dir: pathlib.Path) -> list[tuple[str, list[str]]]:
    """(zip path, inits) of a run whose zips are all present with the MANIFEST's byte sizes."""
    # runs still being copied may be unreadable (mode 700) or incomplete
    try:
        manifest = json.loads((run_dir / "MANIFEST.json").read_text())
        zips = {n: f for n, f in manifest.get("files", {}).items() if n.endswith(".zip")}
        if not zips or any((run_dir / n).stat().st_size != f["bytes"] for n, f in zips.items()):
            return []
    except (OSError, json.JSONDecodeError):
        return []
    inits = manifest.get("inits", {})
    return [(str(run_dir / name), list(inits.get(name, []))) for name in sorted(zips)]


def extract_zip(
    zip_path: str, out: str, cells: NDArray, num_leads: int, step_s: int, epoch: str
) -> list[str]:
    """Write all inits of one zip that are not yet in the store; return the written inits."""
    store = zarr.open_group(out, mode="r+")
    zstore = zarr.storage.ZipStore(zip_path, mode="r")
    src = zarr.open_group(zstore, mode="r")
    step = np.timedelta64(step_s, "s")
    marks = markers_dir(out)
    written = []
    for sample in sorted(src.group_keys(), key=int):
        interval = src[f"{sample}/latent/0/prediction"].attrs["source_interval"]
        init = np.datetime64(interval["start"], "s")
        slot = int(slot_of([init], np.datetime64(epoch, "s"), step)[0])
        if slot < 0 or slot >= store["latents"].shape[0]:
            continue
        marker = marks / f"{slot:06d}.json"
        if marker.exists():
            continue

        latents = np.empty((num_leads, cells.size, store["latents"].shape[-1]), dtype=np.float16)
        registers = np.empty(store["registers"].shape[1:], dtype=np.float16)
        for k in range(num_leads):
            grp = src[f"{sample}/latent/{k}"]
            valid = grp["valid_interval"][:].astype("datetime64[s]")
            expected = np.array([init + k * step, init + (k + 1) * step])
            assert np.array_equal(valid, expected), f"{zip_path} {sample} k={k}: {valid}"
            data = grp["prediction/data"].get_orthogonal_selection((cells, slice(None), 0))
            regs = grp["register_tokens"][:]
            assert np.isfinite(data).all() and np.abs(data).max() < 6.0e4, (zip_path, sample, k)
            latents[k] = data
            registers[k] = regs

        store["latents"][slot] = latents
        store["registers"][slot] = registers
        marker.write_text(json.dumps({"init": str(init), "zip": zip_path, "sample": sample}))
        written.append(str(init))
    zstore.close()
    return written


def finalize(out: str) -> int:
    """Rebuild ``available`` from the markers; return the number of available slots."""
    store = zarr.open_group(out, mode="r+")
    available = np.zeros(store["available"].shape, dtype=bool)
    for marker in markers_dir(out).glob("*.json"):
        available[int(marker.stem)] = True
    store["available"][:] = available
    return int(available.sum())


def run_extract(args) -> None:
    create_store(args)
    markers_dir(args.out).mkdir(exist_ok=True)
    store = zarr.open_group(args.out, mode="r")
    cells = np.asarray(store["cell_ids"][:])
    num_leads = store["latents"].shape[1]
    attrs = store.attrs
    expected = crop_cell_ids(args.icon_zarr, args.fe_level, args.rings, args.level)
    assert np.array_equal(cells, expected), "store cell_ids differ from the requested grid"

    tasks, seen = [], set()
    for root in args.roots:
        for run_dir in sorted(glob.glob(os.path.join(root, "*", "lat*"))):
            for zip_path, inits in complete_zips(pathlib.Path(run_dir)):
                new = [i for i in inits if i not in seen]
                seen.update(inits)
                if new:
                    tasks.append(zip_path)
    if args.limit:
        tasks = tasks[: args.limit]
    logger.info(f"{len(tasks)} zips to process with {args.workers} workers")

    t0, n_done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                extract_zip,
                z,
                args.out,
                cells,
                num_leads,
                int(attrs["step_seconds"]),
                attrs["epoch"],
            ): z
            for z in tasks
        }
        for i, fut in enumerate(as_completed(futures)):
            n_done += len(fut.result())
            if i % 50 == 0 or i + 1 == len(futures):
                rate = n_done / max(time.time() - t0, 1e-6)
                logger.info(
                    f"{i + 1}/{len(futures)} zips, {n_done} inits written, {rate:.2f} inits/s"
                )
    logger.info(f"available slots: {finalize(args.out)}")


def run_stats(args) -> None:
    """Per-channel mean/std over training slots (all leads), and the global latent forecast error
    per lead (standardised RMS of state(b, k) - state(b + k*step, 0))."""
    logger.info(f"available slots: {finalize(args.out)}")
    store = zarr.open_group(args.out, mode="r+")
    available = np.asarray(store["available"][:])
    epoch = np.datetime64(store.attrs["epoch"], "s")
    step = np.timedelta64(int(store.attrs["step_seconds"]), "s")
    lo = int(slot_of([np.datetime64(args.stats_start, "s")], epoch, step)[0])
    hi = int(slot_of([np.datetime64(args.stats_end, "s")], epoch, step)[0])
    slots = np.flatnonzero(available[lo : hi + 1]) + lo
    rng = np.random.default_rng(0)
    if slots.size > args.stats_samples:
        slots = np.sort(rng.choice(slots, args.stats_samples, replace=False))
    logger.info(f"stats over {slots.size} slots in [{args.stats_start}, {args.stats_end}]")

    dim = store["latents"].shape[-1]
    s1, s2, n = np.zeros(dim), np.zeros(dim), 0
    for slot in slots:
        x = np.asarray(store["latents"][slot], dtype=np.float64).reshape(-1, dim)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += x.shape[0]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean * mean, 1e-12))
    for name, arr in (("chan_mean", mean), ("chan_std", std)):
        if name not in store:
            store.create_array(name, shape=(dim,), dtype="float32")
        store[name][:] = arr.astype(np.float32)
    store.attrs["stats_range"] = [args.stats_start, args.stats_end]
    store.attrs["stats_num_slots"] = int(slots.size)
    logger.info(
        f"chan_mean range [{mean.min():.2f}, {mean.max():.2f}], "
        f"chan_std range [{std.min():.3f}, {std.max():.3f}]"
    )

    # Lead error in standardised units. Reference for valid time b + k*step: the shortest forecast
    # of that time, lead 1 of init b + (k-1)*step (forecast and encoded states, k >= 1 vs k = 0,
    # are distributed differently, so k = 0 is not a fair reference). k = 0 is reported as the
    # gap between the encoded state and the 6 h forecast of the same window.
    num_leads = store["latents"].shape[1]
    err = np.zeros(num_leads)
    cnt = np.zeros(num_leads)

    def standardised(slot, lead):
        return (np.asarray(store["latents"][slot, lead], dtype=np.float32) - mean) / std

    for slot in slots[: args.error_samples]:
        for k in range(num_leads):
            ref_slot = slot + k - 1
            if 0 <= ref_slot < available.size and available[ref_slot]:
                diff = standardised(slot, k) - standardised(ref_slot, 1)
                err[k] += float(np.sqrt(np.mean(diff**2)))
                cnt[k] += 1
    rms = np.where(cnt > 0, err / np.maximum(cnt, 1), np.nan)
    hours = int(step / np.timedelta64(1, "h"))
    report = {
        f"+{k * hours}h": (None if np.isnan(r) else round(float(r), 4)) for k, r in enumerate(rms)
    }
    report_path = str(args.out).rstrip("/") + ".lead_error.json"
    pathlib.Path(report_path).write_text(
        json.dumps(
            {"reference": "lead 1 of init b + (k-1)*step", "counts": cnt.tolist(), "rms": report},
            indent=1,
        )
    )
    logger.info(
        f"lead error (standardised RMS vs the 6 h forecast of the same time) -> {report_path}"
    )
    for k in list(range(0, 5)) + list(range(8, num_leads, 4)):
        logger.info(f"  +{k * hours:4d} h  {rms[k]:.3f}  (n={int(cnt[k])})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["extract", "stats"])
    parser.add_argument("--out", required=True, help="zarr store directory")
    parser.add_argument(
        "--roots", nargs="*", default=[], help="hindcast roots (<root>/<year>/lat*)"
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="process at most this many zips")
    parser.add_argument("--icon-zarr", default=ICON_ZARR)
    parser.add_argument("--fe-level", type=int, default=8)
    parser.add_argument("--rings", type=int, default=16)
    parser.add_argument("--level", type=int, default=5, help="HEALPix level of the global latents")
    parser.add_argument("--epoch", default="2016-01-01T00:00:00")
    parser.add_argument("--end", default="2024-12-31T18:00:00")
    parser.add_argument("--step-hours", type=int, default=6)
    parser.add_argument("--num-leads", type=int, default=41)
    parser.add_argument("--num-registers", type=int, default=64)
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--source-model", default="sdnbfpve (sdnbfpve_latest.chkpt)")
    parser.add_argument("--stats-start", default="2016-01-01T00:00:00")
    parser.add_argument("--stats-end", default="2022-12-31T18:00:00")
    parser.add_argument("--stats-samples", type=int, default=400)
    parser.add_argument("--error-samples", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "extract":
        assert args.roots, "extract needs --roots"
        run_extract(args)
    else:
        run_stats(args)


if __name__ == "__main__":
    main()
