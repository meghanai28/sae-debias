"""Command line for the LLM pilot. Outputs go to src/LLM/runs/ wherever you run it from.

    python -m LLM.run extract --smoke        # ~1,000 bios: checks access, speed and memory
    python -m LLM.run experiment --smoke     # tiny experiment on the smoke cache
    caffeinate -i python -m LLM.run extract  # full pool (~17k bios): the overnight step
    python -m LLM.run experiment             # 8 seeds on the cache (layer 22), minutes per seed
    python -m LLM.run experiment --layer 12
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import typer

from LLM.data import DEFAULT_TASK, TASKS, Pool, build_pool, group_names, seed_splits

app = typer.Typer(help="LLM pilot: SAE-based group inference on Gemma-2-2B (Bias in Bios).",
                  no_args_is_help=True)
RUNS = Path(__file__).resolve().parent / "runs"
SMOKE_POOL = dict(pool_aligned=300, pool_conflicting=80, test_per_cell=60)
SMOKE_EXPERIMENT = dict(n_train=150, n_cal=100, train_corr=0.9)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _parse_ints(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def _tag(smoke: bool, task: str) -> str:
    base = "smoke" if smoke else "full"
    return base if task == DEFAULT_TASK else f"{base}_{task}"


def _cache_dir(smoke: bool, task: str = DEFAULT_TASK) -> Path:
    return RUNS / "cache" / _tag(smoke, task)


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise typer.BadParameter(f"unknown task {task!r}; choose from {list(TASKS)}")


@app.command()
def extract(
    layers: str = typer.Option("12,22", help="Residual layers to read (Gemma Scope has 16k SAEs at every layer)."),
    smoke: bool = typer.Option(False, help="Small pool (~1,000 bios) to check access, speed and memory."),
    task: str = typer.Option(DEFAULT_TASK, help="Profession pair (data.TASKS)."),
    batch_size: int = 16,
    max_tokens: int = 256,
    dtype: str = typer.Option("bfloat16", help="bfloat16 or float32 (not float16: Gemma 2 can overflow)."),
    device: str = "auto",
    pool_aligned: int = typer.Option(7000, help="Bios per aligned cell (male class 0, female class 1)."),
    pool_conflicting: int = typer.Option(600, help="Bios per conflicting cell (female class 0, male class 1)."),
    test_per_cell: int = 1000,
    sae_width: str = "16k",
    target_l0: int = 100,
    chunk_size: int = 512,
    model_id: str = "google/gemma-2-2b",
) -> None:
    """Run the pool of bios through Gemma once and cache pooled residuals and SAE codes."""
    from sae_debias.core.device import environment_info, pick_device
    from LLM.gemma import extract as run_extract, load_gemma, load_gemma_scope

    if smoke:
        pool_aligned, pool_conflicting, test_per_cell = (SMOKE_POOL[k] for k in
                                                         ("pool_aligned", "pool_conflicting", "test_per_cell"))
    layer_list = sorted(set(_parse_ints(layers)))
    _check_task(task)
    cache = _cache_dir(smoke, task)
    cache.mkdir(parents=True, exist_ok=True)
    pool = build_pool(pool_aligned, pool_conflicting, test_per_cell, task=task)
    settings = {"task": task, "model_id": model_id, "layers": layer_list, "sae_width": sae_width, "target_l0": target_l0,
                "max_tokens": max_tokens, "dtype": dtype, "pool_fingerprint": pool.fingerprint()}
    cfg_path = cache / "extract_config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != settings:
        raise typer.BadParameter(f"{cache} was built with other settings ({cfg_path}); delete it to rebuild")
    cfg_path.write_text(json.dumps(settings, indent=2))
    np.savez(cache / "pool.npz", y=pool.y, a=pool.a, part=pool.part, hf_row=pool.hf_row)
    _log(f"[extract] pool: {len(pool)} bios {pool.counts()}")

    device = pick_device(device)
    t0 = time.time()
    _log(f"[extract] loading {model_id} ({dtype}) on {device} ...")
    base, tokenizer = load_gemma(model_id, max_layer=max(layer_list), dtype=dtype, device=device)
    saes, sae_info = {}, {}
    for L in layer_list:
        saes[L], sae_info[L] = load_gemma_scope(L, sae_width, target_l0)
        np.save(cache / f"W_dec_L{L}.npy", saes[L].W_dec.numpy())
        _log(f"[extract] layer {L}: Gemma Scope width {sae_width}, average L0 {sae_info[L]['average_l0']}")
    run_extract(pool.texts, base, tokenizer, saes, cache, batch_size=batch_size, max_tokens=max_tokens,
                chunk_size=chunk_size, device=device, log=_log)
    meta = {**settings, "sae": {str(L): v for L, v in sae_info.items()}, "pool_counts": pool.counts(),
            "environment": environment_info(device), "seconds": round(time.time() - t0, 1)}
    (cache / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"[extract] done in {meta['seconds'] / 60:.1f} min; health: {(cache / 'health.json').read_text()}")


@app.command()
def experiment(
    layer: int = 22,
    seeds: str = "0-7",
    smoke: bool = typer.Option(False, help="Use the smoke cache with small splits."),
    task: str = typer.Option(DEFAULT_TASK, help="Profession pair (data.TASKS)."),
    n_train: int = typer.Option(4000, help="ERM training bios per class."),
    n_cal: int = typer.Option(2000, help="Calibration bios per class (halved into score/stop)."),
    train_corr: float = typer.Option(0.98, help="Aligned fraction in training and calibration."),
    group_codes: str = typer.Option("mean", help="Pooled SAE codes the grouping rules read: mean or max."),
    knn: int = 10,
    mad_k: float = 8.0,
    erm_c: float = 1.0,
    force: bool = typer.Option(False, help="Redo seeds whose results already exist."),
) -> None:
    """Every method for each seed, on the cached features; then write summary.md."""
    from LLM.gemma import load_cache
    from LLM.methods import Config, run_seed
    from LLM.summary import write_summary

    if smoke:
        n_train, n_cal, train_corr = (SMOKE_EXPERIMENT[k] for k in ("n_train", "n_cal", "train_corr"))
    _check_task(task)
    cache = _cache_dir(smoke, task)
    if not (cache / "meta.json").exists():
        raise typer.BadParameter(f"no finished cache in {cache}; run `extract{' --smoke' if smoke else ''}` first")
    meta = json.loads((cache / "meta.json").read_text())
    if layer not in meta["layers"]:
        raise typer.BadParameter(f"layer {layer} not cached (have {meta['layers']})")
    p = np.load(cache / "pool.npz")
    pool = Pool(texts=[], y=p["y"], a=p["a"], part=p["part"], hf_row=p["hf_row"], task=task)
    feats = load_cache(cache, layer, codes=sorted({"mean", group_codes}))
    W_dec = np.load(cache / f"W_dec_L{layer}.npy")
    health = json.loads((cache / "health.json").read_text())[f"layer_{layer}"]
    cfg = Config(knn=knn, mad_k=mad_k, erm_c=erm_c, group_codes=group_codes)
    out = RUNS / "results" / f"{_tag(smoke, task)}_L{layer}_corr{train_corr}_{group_codes}"
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {"task": task, "class_names": list(TASKS[task][2]), "group_names": list(group_names(task)),
               "layer": layer, "n_train": n_train, "n_cal": n_cal, "train_corr": train_corr,
               "group_codes": group_codes, "methods": asdict(cfg), "sae": meta["sae"][str(layer)],
               "health": health, "pool_fingerprint": meta["pool_fingerprint"],
               "environment": meta["environment"]}
    for seed in _parse_ints(seeds):
        path = out / f"seed{seed}.json"
        if path.exists() and not force:
            _log(f"[experiment] seed {seed}: exists, skipping (--force to redo)")
            continue
        t0 = time.time()
        _log(f"[experiment] seed {seed} ...")
        splits = seed_splits(pool, seed, n_train=n_train, n_cal=n_cal, train_corr=train_corr)
        res = run_seed(feats, W_dec, pool.y, pool.a, splits, cfg, seed, log=_log,
                       group_names=group_names(task))
        path.write_text(json.dumps({"seed": seed, "config": run_cfg, **res}, indent=1))
        _log(f"[experiment] seed {seed} done in {time.time() - t0:.0f}s")
    _log(f"[experiment] summary: {write_summary(out)}")


@app.command()
def latents(
    layer: int = 22,
    seeds: str = "0-7",
    smoke: bool = typer.Option(False, help="Use the smoke cache with small splits."),
    task: str = typer.Option(DEFAULT_TASK, help="Profession pair (data.TASKS)."),
    n_train: int = 4000,
    n_cal: int = 2000,
    train_corr: float = 0.98,
    erm_c: float = 1.0,
) -> None:
    """Label-free latent selection: do label-free scores find the gender latents? (writes latents.md)"""
    from LLM.gemma import load_cache
    from LLM.latents import run_latent_check, write_latent_summary
    from LLM.methods import Config

    if smoke:
        n_train, n_cal, train_corr = (SMOKE_EXPERIMENT[k] for k in ("n_train", "n_cal", "train_corr"))
    _check_task(task)
    cache = _cache_dir(smoke, task)
    if not (cache / "meta.json").exists():
        raise typer.BadParameter(f"no finished cache in {cache}; run `extract{' --smoke' if smoke else ''}` first")
    p = np.load(cache / "pool.npz")
    pool = Pool(texts=[], y=p["y"], a=p["a"], part=p["part"], hf_row=p["hf_row"], task=task)
    feats = load_cache(cache, layer, codes=("mean",))
    W_dec = np.load(cache / f"W_dec_L{layer}.npy")
    out = RUNS / "results" / f"{_tag(smoke, task)}_L{layer}_corr{train_corr}_mean"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in _parse_ints(seeds):
        t0 = time.time()
        splits = seed_splits(pool, seed, n_train=n_train, n_cal=n_cal, train_corr=train_corr)
        res = run_latent_check(feats, W_dec, pool.y, pool.a, splits, Config(erm_c=erm_c), seed,
                               group_names=group_names(task))
        (out / f"latents_seed{seed}.json").write_text(json.dumps(res, indent=1))
        results.append(res)
        _log(f"[latents] seed {seed}: gender latents {res['gender_top'][:2]} rank "
             + ", ".join(f"{n} {res['ranks'][n]}" for n in res["ranks"]) + f" ({time.time() - t0:.0f}s)")
    write_latent_summary(results, out / "latents.md", layer)
    _log(f"[latents] summary: {out / 'latents.md'}")


@app.command("phase1-latents")
def phase1_latents(
    seeds: str = "0-7",
    device: str = "auto",
    epochs: int = typer.Option(20, help="ERM epochs (Phase 1 default)."),
    sae_epochs: int = typer.Option(30, help="SAE epochs (Phase 1 default)."),
) -> None:
    """The decision score on Phase 1 Colored MNIST (trains the Phase 1 ERM CNN and SAE per seed)."""
    from LLM.latents import write_latent_summary
    from LLM.phase1_latents import run_phase1_seed

    out = RUNS / "results" / "phase1_colored_mnist"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in _parse_ints(seeds):
        path = out / f"latents_seed{seed}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
            _log(f"[phase1-latents] seed {seed}: exists, reusing")
            continue
        t0 = time.time()
        res = run_phase1_seed(seed, device=device, epochs=epochs, sae_epochs=sae_epochs)
        path.write_text(json.dumps(res, indent=1))
        results.append(res)
        _log(f"[phase1-latents] seed {seed}: ERM WGA {res['erm']['wga']:.3f}; color latents rank "
             + ", ".join(f"{n} {res['ranks'][n]}" for n in res["ranks"]) + f" ({time.time() - t0:.0f}s)")
    write_latent_summary(results, out / "latents.md", layer=0, concept="color",
                         title="Phase 1 Colored MNIST, CNN hidden layer (512-latent Top-k SAE)")
    _log(f"[phase1-latents] summary: {out / 'latents.md'}")


@app.command()
def summarize(results_dir: str = typer.Argument(..., help="A folder under src/LLM/runs/results/.")) -> None:
    """Rewrite summary.md and rows.csv from the seed*.json in a results folder."""
    from LLM.summary import write_summary
    _log(str(write_summary(Path(results_dir))))


if __name__ == "__main__":
    app()
