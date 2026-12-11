"""Load Qwen3-0.6B and generate text using only PyTorch + tokenizers library.

No dependency on the `transformers` package.
"""

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

MODEL_PATH = Path("/home/vishpat/models/Qwen3-0.6B/")


# ── helpers ────────────────────────────────────────────────────────────

def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Load all tensors from a single safetensors file."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    tensors: dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        data_start = 8 + header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
            dtype = dtype_map[meta["dtype"]]
            shape = meta["shape"]
            offsets = meta["data_offsets"]
            start, end = offsets[0], offsets[1]
            f.seek(data_start + start)
            raw = f.read(end - start)
            tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
            tensors[key] = tensor
    return tensors


# ── model architecture ─────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 1000000.0):
    """Precompute RoPE cosine/sine tables matching HF format: [max_seq, head_dim]."""
    # HF: inv_freq = theta ** -(arange(0, head_dim, 2) / head_dim)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)  # [max_seq, head_dim//2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq, head_dim] — each freq duplicated
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0):
    """Apply RoPE to [batch, heads, seq_len, head_dim].

    cos, sin: [max_seq_len, head_dim] precomputed tables.
    Uses the HF rotate_half convention (split at half dimension).
    """
    seq_len = x.shape[2]
    cos_slice = cos[offset : offset + seq_len].to(x.device, x.dtype)  # [seq, head_dim]
    sin_slice = sin[offset : offset + seq_len].to(x.device, x.dtype)

    # Broadcast: [1, 1, seq, head_dim]
    cos_slice = cos_slice.unsqueeze(0).unsqueeze(0)
    sin_slice = sin_slice.unsqueeze(0).unsqueeze(0)

    # rotate_half: split at half dimension, negate second half, swap
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)

    return (x * cos_slice) + (rotated * sin_slice)


class Qwen3Attention(nn.Module):
    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size

        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        offset: int = 0,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # QK normalization (per-head RMSNorm)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE
        q = apply_rope(q, cos, sin, offset)
        k = apply_rope(k, cos, sin, offset)

        # KV cache
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)
        new_cache = (k, v)

        # GQA: expand KV heads to match Q heads
        ratio = self.num_q_heads // self.num_kv_heads
        k = k.repeat_interleave(ratio, dim=1)
        v = v.repeat_interleave(ratio, dim=1)

        # Scaled dot-product attention
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None))
        attn_out = attn_out.transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(attn_out), new_cache


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, head_dim: int, intermediate_size: int):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = Qwen3Attention(hidden_size, num_q_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = Qwen3MLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        offset: int = 0,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        residual = x
        x = self.input_layernorm(x)
        attn_out, new_cache = self.self_attn(x, cos, sin, offset, kv_cache)
        x = residual + attn_out

        residual = x
        x = self.post_attention_layernorm(x)
        x = residual + self.mlp(x)
        return x, new_cache


class Qwen3Model(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden_size = config["hidden_size"]
        vocab_size = config["vocab_size"]
        num_layers = config["num_hidden_layers"]
        num_q_heads = config["num_attention_heads"]
        num_kv_heads = config["num_key_value_heads"]
        head_dim = config["head_dim"]
        intermediate_size = config["intermediate_size"]
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads

        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(hidden_size, num_q_heads, num_kv_heads, head_dim, intermediate_size)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(hidden_size)

        # Precompute RoPE
        max_seq = config["max_position_embeddings"]
        theta = config.get("rope_theta", 1000000.0)
        cos, sin = precompute_rope_freqs(head_dim, max_seq, theta)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, input_ids: torch.Tensor, kv_caches: Optional[list] = None, offset: int = 0):
        x = self.embed_tokens(input_ids)
        new_caches: list = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, self.rope_cos, self.rope_sin, offset, cache)
            new_caches.append(new_cache)
        x = self.norm(x)
        return x, new_caches


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.model = Qwen3Model(config)
        if config.get("tie_word_embeddings", False):
            self.lm_head = self.model.embed_tokens  # tied weights
        else:
            self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

    def forward(self, input_ids: torch.Tensor, kv_caches=None, offset=0):
        hidden, new_caches = self.model(input_ids, kv_caches, offset)
        if isinstance(self.lm_head, nn.Embedding):
            logits = F.linear(hidden, self.lm_head.weight)
        else:
            logits = self.lm_head(hidden)
        return logits, new_caches


# ── weight loading ─────────────────────────────────────────────────────

def load_model(config: dict, weights: dict[str, torch.Tensor]) -> Qwen3ForCausalLM:
    model = Qwen3ForCausalLM(config)

    # Map safetensor keys → model parameters
    key_map = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.norm.weight": "model.norm.weight",
    }
    # lm_head.weight is tied, already set

    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}."
        key_map[f"{prefix}input_layernorm.weight"] = f"model.layers.{i}.input_layernorm.weight"
        key_map[f"{prefix}post_attention_layernorm.weight"] = f"model.layers.{i}.post_attention_layernorm.weight"
        key_map[f"{prefix}self_attn.q_proj.weight"] = f"model.layers.{i}.self_attn.q_proj.weight"
        key_map[f"{prefix}self_attn.k_proj.weight"] = f"model.layers.{i}.self_attn.k_proj.weight"
        key_map[f"{prefix}self_attn.v_proj.weight"] = f"model.layers.{i}.self_attn.v_proj.weight"
        key_map[f"{prefix}self_attn.o_proj.weight"] = f"model.layers.{i}.self_attn.o_proj.weight"
        key_map[f"{prefix}self_attn.q_norm.weight"] = f"model.layers.{i}.self_attn.q_norm.weight"
        key_map[f"{prefix}self_attn.k_norm.weight"] = f"model.layers.{i}.self_attn.k_norm.weight"
        key_map[f"{prefix}mlp.gate_proj.weight"] = f"model.layers.{i}.mlp.gate_proj.weight"
        key_map[f"{prefix}mlp.up_proj.weight"] = f"model.layers.{i}.mlp.up_proj.weight"
        key_map[f"{prefix}mlp.down_proj.weight"] = f"model.layers.{i}.mlp.down_proj.weight"

    state_dict = {}
    for src_key, dst_key in key_map.items():
        state_dict[dst_key] = weights[src_key]

    # Handle tied embeddings: lm_head is embed_tokens weight, already loaded
    model.load_state_dict(state_dict, strict=False, assign=True)
    return model


# ── generation ─────────────────────────────────────────────────────────

@torch.inference_mode()
def generate(
    model: Qwen3ForCausalLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    device: str = "cuda",
) -> str:
    # Build chat prompt (Qwen3 format, non-thinking)
    bos_id = tokenizer.token_to_id("<|endoftext|>")
    im_end_id = tokenizer.token_to_id("<|im_end|>")

    # Encode the full formatted prompt
    prompt_text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    eos_ids = {im_end_id, bos_id}

    model.eval()

    # Prefill
    logits, kv_caches = model(input_tensor)
    next_logits = logits[:, -1, :]

    generated_tokens: list[int] = []

    for _ in range(max_new_tokens):
        # Temperature scaling
        if temperature > 0:
            next_logits = next_logits / temperature

        # Top-K filtering
        if top_k > 0:
            topk_vals, topk_idx = torch.topk(next_logits, min(top_k, next_logits.size(-1)), dim=-1)
            mask = torch.full_like(next_logits, float("-inf"))
            mask.scatter_(-1, topk_idx, topk_vals)
            next_logits = mask

        # Top-P (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_idx = next_logits.sort(dim=-1, descending=True)
            cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            cutoff = cumprobs > top_p
            cutoff[..., 1:] = cutoff[..., :-1].clone()
            cutoff[..., 0] = False
            next_logits = next_logits.scatter(-1, sorted_idx, sorted_logits.masked_fill(cutoff, float("-inf")))

        # Sample
        probs = next_logits.softmax(dim=-1)
        next_token = torch.multinomial(probs, 1).item()

        if next_token in eos_ids:
            break

        generated_tokens.append(next_token)

        # Forward one token with KV cache
        token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        logits, kv_caches = model(token_tensor, kv_caches=kv_caches, offset=input_tensor.size(1) + len(generated_tokens) - 1)
        next_logits = logits[:, -1, :]

    reply = tokenizer.decode(generated_tokens, skip_special_tokens=False)
    # Strip any trailing <|im_end|> that might be included
    reply = reply.replace("<|im_end|>", "").strip()
    return reply


# ── main ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with Qwen3-0.6B using pure PyTorch.")
    parser.add_argument("prompt", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    # Load config
    config = json.loads((MODEL_PATH / "config.json").read_text())

    # Load weights
    print("Loading model weights …")
    weights = load_safetensors(MODEL_PATH / "model.safetensors")

    # Build model
    model = load_model(config, weights)
    model = model.to(device=device, dtype=dtype)
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(MODEL_PATH / "tokenizer.json"))

    print(f"Prompt: {args.prompt}")
    print("─" * 60)
    reply = generate(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        device=device,
    )
    print(reply)


if __name__ == "__main__":
    main()
