"""Gemma-2-2B activations and Gemma Scope SAE codes, computed once and cached.

Model: google/gemma-2-2b (Gemma Team, 2024), frozen. Gated on Hugging Face: request access on the
model page, then run `hf auth login` once on this machine.

SAEs: google/gemma-scope-2b-pt-res (Lieberum et al., 2024), JumpReLU (Rajamanoharan et al., 2024):
    f(x)  = JumpReLU_theta(x W_enc + b_enc),   JumpReLU_theta(z) = z * 1[z > theta]
    x_hat = f W_dec + b_dec
Gemma Scope scaled inputs during training and folded the scale into the released weights, so raw
residual activations go in. Each layer/width comes in several sparsity levels; we take the one
whose average L0 is closest to `target_l0` (default 100).

Site: the residual stream after block `layer` (zero-indexed), i.e. the output of
`model.layers[layer]`, which is what Gemma Scope's `layer_{L}` residual SAEs read. Blocks after
the deepest requested layer are dropped, and the unembedding never runs.

Per bio and layer the cache holds:
    resid_L{L}.npy       [n, d]  float32  residual mean-pooled over tokens (BOS and padding excluded,
                                          as in Gemma Scope's training data)
    codes_mean_L{L}.npy  [n, m]  float16  per-token SAE codes, mean-pooled over the same tokens
    codes_max_L{L}.npy   [n, m]  float16  per-token SAE codes, max-pooled
Pooling is linear, so mean_t(h_t) = mean_t(f_t) W_dec + b_dec + mean_t(err_t): removing latent j
from every token and then pooling equals resid - codes_mean[:, j] * W_dec[j]. Edits on the cache
are exact (methods.ablate_latents).

Work is saved in chunks as it finishes, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

MODEL_ID = "google/gemma-2-2b"
SAE_REPO = "google/gemma-scope-2b-pt-res"


class JumpReLUSAE(nn.Module):
    def __init__(self, W_enc, W_dec, b_enc, b_dec, threshold) -> None:
        super().__init__()
        for name, t in (("W_enc", W_enc), ("W_dec", W_dec), ("b_enc", b_enc), ("b_dec", b_dec),
                        ("threshold", threshold)):
            self.register_buffer(name, torch.as_tensor(np.asarray(t), dtype=torch.float32))

    @property
    def d_in(self) -> int:
        return self.W_enc.shape[0]

    @property
    def d_sae(self) -> int:
        return self.W_enc.shape[1]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec


def available_l0(layer: int, width: str = "16k") -> List[int]:
    from huggingface_hub import list_repo_files
    prefix = f"layer_{layer}/width_{width}/average_l0_"
    found = {int(f[len(prefix):].split("/")[0]) for f in list_repo_files(SAE_REPO) if f.startswith(prefix)}
    if not found:
        raise ValueError(f"no Gemma Scope SAE for layer {layer}, width {width} in {SAE_REPO}")
    return sorted(found)


def load_gemma_scope(layer: int, width: str = "16k", target_l0: int = 100) -> Tuple[JumpReLUSAE, dict]:
    from huggingface_hub import hf_hub_download
    l0s = available_l0(layer, width)
    pick = min(l0s, key=lambda v: (abs(v - target_l0), v))
    path = hf_hub_download(SAE_REPO, f"layer_{layer}/width_{width}/average_l0_{pick}/params.npz")
    p = np.load(path)
    sae = JumpReLUSAE(p["W_enc"], p["W_dec"], p["b_enc"], p["b_dec"], p["threshold"])
    return sae, {"repo": SAE_REPO, "layer": layer, "width": width, "average_l0": pick,
                 "available_l0": l0s, "d_in": sae.d_in, "d_sae": sae.d_sae}


def load_gemma(model_id: str = MODEL_ID, *, max_layer: int, dtype: str = "bfloat16", device: str = "cpu"):
    """The decoder stack (no unembedding), cut after `max_layer`, and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype),
                                              attn_implementation="eager")
    base = lm.model
    base.layers = base.layers[: max_layer + 1]
    return base.to(device).eval(), tokenizer


def _cached_ok(out_dir: Path, layers: Sequence[int]) -> bool:
    names = [f"{k}_L{L}.npy" for L in layers for k in ("resid", "codes_mean", "codes_max")]
    return (out_dir / "health.json").exists() and all((out_dir / n).exists() for n in names)


@torch.no_grad()
def extract(texts: Sequence[str], base: nn.Module, tokenizer, saes: Dict[int, JumpReLUSAE], out_dir,
            *, batch_size: int = 16, max_tokens: int = 256, chunk_size: int = 512, device: str = "cpu",
            log: Callable[[str], None] = print) -> Path:
    """Run every text through `base` once; cache pooled residuals and pooled SAE codes per layer."""
    out_dir = Path(out_dir)
    layers = sorted(saes)
    if _cached_ok(out_dir, layers):
        log(f"[extract] cache complete in {out_dir}, nothing to do")
        return out_dir
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    ids = tokenizer(list(texts), truncation=True, max_length=max_tokens)["input_ids"]
    lengths = np.array([len(x) for x in ids])
    order = np.argsort(-lengths, kind="stable")      # longest first: memory problems show up at once
    bos, pad = tokenizer.bos_token_id, (tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    n, n_chunks = len(ids), -(-len(ids) // chunk_size)
    for L, sae in saes.items():
        saes[L] = sae.to(device)

    captured: Dict[int, torch.Tensor] = {}

    def hook(layer):
        def fn(module, inputs, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output
        return fn

    hooks = [base.layers[L].register_forward_hook(hook(L)) for L in layers]
    t0, session_tokens = time.time(), 0          # this session only (resumed chunks cost no time)
    todo_tokens = int(lengths.sum())
    try:
        for c in range(n_chunks):
            path = chunks_dir / f"chunk_{c:05d}.npz"
            rows = order[c * chunk_size:(c + 1) * chunk_size]
            if path.exists():
                todo_tokens -= int(lengths[rows].sum())
                continue
            store = {k: [] for L in layers for k in (f"resid_L{L}", f"cm_L{L}", f"cx_L{L}")}
            health = {L: {"sum_x": torch.zeros(saes[L].d_in, dtype=torch.float64), "sum_sq": 0.0,
                          "sum_err": 0.0, "n_tok": 0, "l0": 0.0} for L in layers}
            for b in range(0, len(rows), batch_size):
                br = rows[b:b + batch_size]
                T = int(lengths[br].max())
                input_ids = torch.full((len(br), T), pad, dtype=torch.long)
                attn = torch.zeros((len(br), T), dtype=torch.long)
                for i, r in enumerate(br):
                    input_ids[i, :lengths[r]] = torch.as_tensor(ids[r])
                    attn[i, :lengths[r]] = 1
                if bos is not None and not bool((input_ids[:, 0] == bos).all()):
                    raise RuntimeError("expected every sequence to start with BOS")
                captured.clear()
                base(input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False)
                valid = attn.bool().to(device)
                valid[:, 0] = False                                    # drop BOS
                nv = valid.sum(1, keepdim=True).clamp_min(1)
                for L in layers:
                    h = captured[L].float()                            # [B, T, d]
                    f = saes[L].encode(h) * valid[..., None]           # [B, T, m]
                    store[f"resid_L{L}"].append(((h * valid[..., None]).sum(1) / nv).cpu().numpy())
                    store[f"cm_L{L}"].append((f.sum(1) / nv).cpu().numpy().astype(np.float16))
                    store[f"cx_L{L}"].append(f.max(1).values.cpu().numpy().astype(np.float16))
                    hv, fv = h[valid], f[valid]
                    hs = health[L]
                    # per-batch sums in float32 on the device (MPS has no float64), totals in float64 on CPU
                    hs["sum_x"] += hv.sum(0).cpu().double()
                    hs["sum_sq"] += float((hv ** 2).sum().item())
                    hs["sum_err"] += float(((hv - saes[L].decode(fv)) ** 2).sum().item())
                    hs["n_tok"] += int(hv.shape[0])
                    hs["l0"] += float((fv > 0).sum())
                captured.clear()
            arrays = {k: np.concatenate(v) for k, v in store.items()}
            for L in layers:
                hs = health[L]
                arrays[f"hsumx_L{L}"] = hs["sum_x"].numpy()
                arrays[f"hscal_L{L}"] = np.array([hs["sum_sq"], hs["sum_err"], hs["n_tok"], hs["l0"]])
            tmp = chunks_dir / f"chunk_{c:05d}.tmp.npz"
            np.savez(tmp, rows=rows, **arrays)
            tmp.rename(path)
            chunk_tokens = int(lengths[rows].sum())
            session_tokens += chunk_tokens
            todo_tokens -= chunk_tokens
            rate = session_tokens / max(time.time() - t0, 1e-9)
            log(f"[extract] chunk {c + 1}/{n_chunks} done, {rate:,.0f} tok/s, "
                f"about {todo_tokens / max(rate, 1e-9) / 60:.1f} min left")
    finally:
        for h in hooks:
            h.remove()

    _assemble(out_dir, chunks_dir, n_chunks, n, layers, {L: saes[L].d_sae for L in layers},
              {L: saes[L].d_in for L in layers})
    log(f"[extract] cache written to {out_dir}")
    return out_dir


def _assemble(out_dir: Path, chunks_dir: Path, n_chunks: int, n: int, layers, d_sae, d_in) -> None:
    """Chunks (in length order) -> one array per quantity, rows in the original text order."""
    outs = {}
    for L in layers:
        outs[f"resid_L{L}"] = np.lib.format.open_memmap(out_dir / f"resid_L{L}.npy", "w+", np.float32, (n, d_in[L]))
        outs[f"cm_L{L}"] = np.lib.format.open_memmap(out_dir / f"codes_mean_L{L}.npy", "w+", np.float16, (n, d_sae[L]))
        outs[f"cx_L{L}"] = np.lib.format.open_memmap(out_dir / f"codes_max_L{L}.npy", "w+", np.float16, (n, d_sae[L]))
    acc = {L: {"sum_x": np.zeros(d_in[L]), "scal": np.zeros(4)} for L in layers}
    for c in range(n_chunks):
        with np.load(chunks_dir / f"chunk_{c:05d}.npz") as z:
            rows = z["rows"]
            for key, arr in outs.items():
                arr[rows] = z[key]
            for L in layers:
                acc[L]["sum_x"] += z[f"hsumx_L{L}"]
                acc[L]["scal"] += z[f"hscal_L{L}"]
    for arr in outs.values():
        arr.flush()
    health = {}
    for L in layers:
        sum_sq, sum_err, n_tok, l0 = acc[L]["scal"]
        total_var = sum_sq - float(acc[L]["sum_x"] @ acc[L]["sum_x"]) / max(n_tok, 1)
        health[f"layer_{L}"] = {"fve": 1.0 - sum_err / max(total_var, 1e-12), "mean_l0": l0 / max(n_tok, 1),
                                "n_tokens": int(n_tok)}
    (out_dir / "health.json").write_text(json.dumps(health, indent=2))


def load_cache(cache_dir, layer: int, codes: Sequence[str] = ("mean", "max")) -> Dict[str, np.ndarray]:
    """Memory-mapped arrays of one layer (rows = pool order)."""
    cache_dir = Path(cache_dir)
    out = {"resid": np.load(cache_dir / f"resid_L{layer}.npy", mmap_mode="r")}
    for kind in codes:
        out[f"codes_{kind}"] = np.load(cache_dir / f"codes_{kind}_L{layer}.npy", mmap_mode="r")
    return out
