from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn


@dataclass
class LayerCache:
    k: torch.Tensor
    v: torch.Tensor


def max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    return (left - right).abs().max().item()


def format_matrix(
    matrix: torch.Tensor,
    row_name: str = "row",
    col_name: str = "col",
) -> str:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D tensor, got shape {tuple(matrix.shape)}")

    header = [f"{row_name:>10}"] + [f"{col_name}{idx:>2}" for idx in range(matrix.size(1))]
    lines = [" | ".join(f"{field:>12}" for field in header)]
    for row_idx, row in enumerate(matrix, start=1):
        fields = [f"{row_idx:>12}"] + [f"{value.item():>12.2e}" for value in row]
        lines.append(" | ".join(fields))
    return "\n".join(lines)


def format_vector(vector: torch.Tensor, name: str = "step") -> str:
    if vector.ndim != 1:
        raise ValueError(f"Expected a 1D tensor, got shape {tuple(vector.shape)}")

    lines = [f"{name:>10} | {'max_abs_diff':>12}"]
    for idx, value in enumerate(vector, start=1):
        lines.append(f"{idx:>10} | {value.item():>12.2e}")
    return "\n".join(lines)


def cache_shapes(caches: Sequence[LayerCache]) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    return [(tuple(cache.k.shape), tuple(cache.v.shape)) for cache in caches]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.n_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _, seq_len, _ = x.shape

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        attn_scores = attn_scores.masked_fill(causal_mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        out = self.out_proj(self._merge_heads(attn_output))

        debug: Dict[str, torch.Tensor] = {}
        if return_debug:
            debug = {
                "q": q,
                "k": k,
                "v": v,
                "attn_weights": attn_weights,
            }
        return out, debug

    def step(
        self,
        x_t: torch.Tensor,
        cache: Optional[LayerCache],
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, LayerCache, Dict[str, torch.Tensor]]:
        q_t = self._split_heads(self.q_proj(x_t))
        k_t = self._split_heads(self.k_proj(x_t))
        v_t = self._split_heads(self.v_proj(x_t))

        if cache is None:
            k_all = k_t
            v_all = v_t
        else:
            k_all = torch.cat([cache.k, k_t], dim=2)
            v_all = torch.cat([cache.v, v_t], dim=2)

        attn_scores = torch.matmul(q_t, k_all.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v_all)
        out = self.out_proj(self._merge_heads(attn_output))

        new_cache = LayerCache(k=k_all, v=v_all)
        debug: Dict[str, torch.Tensor] = {}
        if return_debug:
            debug = {
                "q": q_t,
                "k": k_all,
                "v": v_all,
                "attn_weights": attn_weights,
            }
        return out, new_cache, debug


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | Dict[str, torch.Tensor]]]:
        attn_input = self.ln1(x)
        attn_out, attn_debug = self.attn(attn_input, return_debug=return_debug)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))

        debug: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {}
        if return_debug:
            debug = {
                "attn": attn_debug,
                "post_block": x,
            }
        return x, debug

    def step(
        self,
        x_t: torch.Tensor,
        cache: Optional[LayerCache],
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, LayerCache, Dict[str, torch.Tensor | Dict[str, torch.Tensor]]]:
        attn_input = self.ln1(x_t)
        attn_out, new_cache, attn_debug = self.attn.step(
            attn_input,
            cache=cache,
            return_debug=return_debug,
        )
        x_t = x_t + attn_out
        x_t = x_t + self.mlp(self.ln2(x_t))

        debug: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {}
        if return_debug:
            debug = {
                "attn": attn_debug,
                "post_block": x_t,
            }
        return x_t, new_cache, debug


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        mlp_hidden: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)
        return self.token_emb(token_ids) + self.pos_emb(positions)

    def forward(
        self,
        token_ids: torch.Tensor,
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, List[Dict[str, torch.Tensor]] | torch.Tensor]]:
        x = self._embed(token_ids)
        layer_debug: List[Dict[str, torch.Tensor]] = []

        for block in self.blocks:
            x, block_debug = block(x, return_debug=return_debug)
            if return_debug:
                layer_debug.append(block_debug)  # type: ignore[arg-type]

        final_hidden = self.ln_f(x)
        logits = self.lm_head(final_hidden)

        debug: Dict[str, List[Dict[str, torch.Tensor]] | torch.Tensor] = {}
        if return_debug:
            debug = {
                "layers": layer_debug,
                "final_hidden": final_hidden,
            }
        return logits, debug

    def empty_caches(self) -> List[Optional[LayerCache]]:
        return [None for _ in self.blocks]

    def step(
        self,
        token_t: torch.Tensor,
        position: int,
        caches: Sequence[Optional[LayerCache]],
        return_debug: bool = False,
    ) -> Tuple[
        torch.Tensor,
        List[LayerCache],
        Dict[str, List[Dict[str, torch.Tensor]] | torch.Tensor],
    ]:
        if token_t.shape[1] != 1:
            raise ValueError(f"Expected a single token step, got shape {tuple(token_t.shape)}")
        if len(caches) != len(self.blocks):
            raise ValueError("Expected one cache entry per transformer block")

        batch_size = token_t.shape[0]
        positions = torch.full(
            (batch_size, 1),
            fill_value=position,
            device=token_t.device,
            dtype=torch.long,
        )
        x_t = self.token_emb(token_t) + self.pos_emb(positions)

        new_caches: List[LayerCache] = []
        layer_debug: List[Dict[str, torch.Tensor]] = []

        for block, cache in zip(self.blocks, caches):
            x_t, new_cache, block_debug = block.step(
                x_t,
                cache=cache,
                return_debug=return_debug,
            )
            new_caches.append(new_cache)
            if return_debug:
                layer_debug.append(block_debug)  # type: ignore[arg-type]

        final_hidden = self.ln_f(x_t)
        logits = self.lm_head(final_hidden)

        debug: Dict[str, List[Dict[str, torch.Tensor]] | torch.Tensor] = {}
        if return_debug:
            debug = {
                "layers": layer_debug,
                "final_hidden": final_hidden,
            }
        return logits, new_caches, debug


def make_demo_model(seed: int = 7, device: str = "cpu") -> TinyTransformer:
    torch.manual_seed(seed)
    model = TinyTransformer(
        vocab_size=32,
        d_model=24,
        n_heads=4,
        n_layers=3,
        mlp_hidden=48,
        max_seq_len=32,
    )
    model = model.to(device=device, dtype=torch.float64)
    model.eval()
    return model


def demo_tokens(device: str = "cpu") -> torch.Tensor:
    return torch.tensor([[1, 5, 7, 2, 9, 4]], dtype=torch.long, device=device)


@torch.no_grad()
def prefix_invariance_report(model: TinyTransformer, tokens: torch.Tensor) -> torch.Tensor:
    num_layers = len(model.blocks)
    seq_len = tokens.shape[1]
    diffs = torch.zeros(seq_len, num_layers, dtype=torch.float64, device=tokens.device)

    _, full_debug = model(tokens, return_debug=True)
    full_layers = full_debug["layers"]  # type: ignore[index]

    for prefix_len in range(1, seq_len + 1):
        _, prefix_debug = model(tokens[:, :prefix_len], return_debug=True)
        prefix_layers = prefix_debug["layers"]  # type: ignore[index]
        for layer_idx in range(num_layers):
            prefix_hidden = prefix_layers[layer_idx]["post_block"]
            full_hidden = full_layers[layer_idx]["post_block"][:, :prefix_len, :]
            diffs[prefix_len - 1, layer_idx] = max_abs_diff(prefix_hidden, full_hidden)

    return diffs.cpu()


@torch.no_grad()
def cache_vs_full_report(
    model: TinyTransformer,
    tokens: torch.Tensor,
) -> Dict[str, torch.Tensor | List[LayerCache]]:
    num_layers = len(model.blocks)
    seq_len = tokens.shape[1]

    logit_diffs = torch.zeros(seq_len, dtype=torch.float64, device=tokens.device)
    hidden_diffs = torch.zeros(seq_len, dtype=torch.float64, device=tokens.device)
    cache_diffs = torch.zeros(seq_len, num_layers, dtype=torch.float64, device=tokens.device)
    cached_logits: List[torch.Tensor] = []

    caches = model.empty_caches()
    for position in range(seq_len):
        token_t = tokens[:, position : position + 1]
        step_logits, caches, step_debug = model.step(
            token_t,
            position=position,
            caches=caches,
            return_debug=True,
        )

        full_logits, full_debug = model(tokens[:, : position + 1], return_debug=True)
        full_last_logits = full_logits[:, -1:, :]
        full_last_hidden = full_debug["final_hidden"][:, -1:, :]  # type: ignore[index]

        logit_diffs[position] = max_abs_diff(step_logits, full_last_logits)
        hidden_diffs[position] = max_abs_diff(
            step_debug["final_hidden"],  # type: ignore[index]
            full_last_hidden,
        )

        full_layers = full_debug["layers"]  # type: ignore[index]
        for layer_idx in range(num_layers):
            full_k = full_layers[layer_idx]["attn"]["k"]
            full_v = full_layers[layer_idx]["attn"]["v"]
            cache_k = caches[layer_idx].k
            cache_v = caches[layer_idx].v
            cache_diffs[position, layer_idx] = max(
                max_abs_diff(cache_k, full_k),
                max_abs_diff(cache_v, full_v),
            )

        cached_logits.append(step_logits)

    return {
        "logit_diffs": logit_diffs.cpu(),
        "hidden_diffs": hidden_diffs.cpu(),
        "cache_diffs": cache_diffs.cpu(),
        "cached_logits": torch.cat(cached_logits, dim=1).cpu(),
        "final_caches": caches,  # type: ignore[return-value]
    }


def main() -> None:
    model = make_demo_model()
    tokens = demo_tokens()

    prefix_diffs = prefix_invariance_report(model, tokens)
    cache_report = cache_vs_full_report(model, tokens)

    print("tokens:", tokens.tolist())
    print()
    print("Prefix invariance check")
    print(format_matrix(prefix_diffs, row_name="prefix", col_name="layer"))
    print(f"overall max: {prefix_diffs.max().item():.2e}")
    print()
    print("Incremental cache vs full recompute (last-token logits)")
    print(format_vector(cache_report["logit_diffs"], name="step"))  # type: ignore[arg-type]
    print(f"overall max: {cache_report['logit_diffs'].max().item():.2e}")
    print()
    print("Incremental cache vs full recompute (last-token hidden)")
    print(format_vector(cache_report["hidden_diffs"], name="step"))  # type: ignore[arg-type]
    print(f"overall max: {cache_report['hidden_diffs'].max().item():.2e}")
    print()
    print("Per-step cache tensor equality against full recompute")
    print(format_matrix(cache_report["cache_diffs"], row_name="step", col_name="layer"))  # type: ignore[arg-type]
    print(f"overall max: {cache_report['cache_diffs'].max().item():.2e}")
    print()
    print("Final cache shapes:", cache_shapes(cache_report["final_caches"]))  # type: ignore[arg-type]

    tolerance = 1e-10
    assert prefix_diffs.max().item() < tolerance
    assert cache_report["logit_diffs"].max().item() < tolerance  # type: ignore[index]
    assert cache_report["hidden_diffs"].max().item() < tolerance  # type: ignore[index]
    assert cache_report["cache_diffs"].max().item() < tolerance  # type: ignore[index]
    print("All checks passed.")


if __name__ == "__main__":
    main()
