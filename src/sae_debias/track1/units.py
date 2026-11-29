"""Track 1 pruning units across layers, with one global index.

Units are conv1 channels, conv2 channels and hidden neurons (see models.cnn.ShortcutCNN).
For a tuple of `layers`, global index i runs over the units of each layer in that order, so
scores from several layers can be ranked together and the top-k set can span layers.
With layers=("hidden",) the global index is just the hidden-neuron index (original behavior).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

LAYERS = ("conv1", "conv2", "hidden")


def parse_layers(spec: str) -> Tuple[str, ...]:
    """'conv1,conv2,hidden' -> ('conv1', 'conv2', 'hidden'), in network order, validated."""
    items = {s.strip() for s in spec.split(",") if s.strip()}
    bad = items - set(LAYERS)
    if bad or not items:
        raise ValueError(f"layers must be a non-empty subset of {LAYERS}, got {spec!r}")
    return tuple(layer for layer in LAYERS if layer in items)


def unit_table(model, layers: Sequence[str]) -> List[Tuple[str, int]]:
    sizes = model.layer_sizes()
    return [(layer, i) for layer in layers for i in range(sizes[layer])]


def total_units(model, layers: Sequence[str]) -> int:
    sizes = model.layer_sizes()
    return sum(sizes[layer] for layer in layers)


def apply_pruned(model, pruned: Sequence[int], layers: Sequence[str]) -> None:
    """Mask exactly the units with these global indices (all other units of every layer kept)."""
    model.clear_masks()
    if len(pruned) == 0:
        return
    table = unit_table(model, layers)
    sizes = model.layer_sizes()
    by_layer: Dict[str, set] = {}
    for i in pruned:
        layer, idx = table[int(i)]
        by_layer.setdefault(layer, set()).add(idx)
    for layer, idxs in by_layer.items():
        model.set_unit_mask(layer, [j for j in range(sizes[layer]) if j not in idxs])


def describe(model, pruned: Sequence[int], layers: Sequence[str]) -> Dict:
    """Readable record of a pruned set: unit names and how many units per layer."""
    table = unit_table(model, layers)
    names = [f"{table[int(i)][0]}:{table[int(i)][1]}" for i in pruned]
    per_layer = {layer: 0 for layer in layers}
    for i in pruned:
        per_layer[table[int(i)][0]] += 1
    return {"pruned_units": names, "pruned_per_layer": per_layer}
