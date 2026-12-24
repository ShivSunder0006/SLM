"""EdgeLM decoder: Llama-compatible, with HF-identical parameter names.

State-dict keys equal HF ``LlamaForCausalLM``:
``model.embed_tokens``, ``model.layers.{i}.{input_layernorm,self_attn.{q,k,v,o}_proj,
post_attention_layernorm,mlp.{gate,up,down}_proj}``, ``model.norm``, ``lm_head``.

Precision: the model never calls ``.half()``. Under ``torch.autocast(fp16)`` the matmuls run in
FP16 while the residual stream, RMSNorm and the loss stay FP32.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from edgelm.model.attention import Attention
from edgelm.model.feedforward import SwiGLU
from edgelm.model.normalization import RMSNorm
from edgelm.model.rope import RotaryEmbedding
from edgelm.utils.config import ModelConfig

IGNORE_INDEX = -100


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.self_attn = Attention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, naive: bool = False
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, naive=naive)
        return x + self.mlp(self.post_attention_layernorm(x))


class EdgeLMBackbone(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.rotary = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)

    def forward(self, input_ids: torch.Tensor, naive: bool = False) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        # cos/sin in the hidden-state dtype, as HF does (FP32 under autocast)
        cos, sin = self.rotary(input_ids.shape[1], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, naive=naive)
        return self.norm(x)


class EdgeLMForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = EdgeLMBackbone(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight  # parameter sharing, not a copy

    @property
    def is_tied(self) -> bool:
        return self.lm_head.weight is self.model.embed_tokens.weight

    def _init_weights(self) -> None:
        std = self.config.init_std
        resid_std = std / math.sqrt(2 * self.config.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_resid = name.endswith(("self_attn.o_proj", "mlp.down_proj"))
                nn.init.normal_(module.weight, mean=0.0, std=resid_std if is_resid else std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        naive: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.model(input_ids, naive=naive)
        logits = self.lm_head(hidden)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss
