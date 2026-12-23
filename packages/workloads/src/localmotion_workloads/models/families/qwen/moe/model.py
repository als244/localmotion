"""Qwen MoE text models, independent of any planner or training backend."""

import mlops
import torch
from torch import nn

from localmotion_workloads.models.decoder.heads import (
    auxiliary_share,
    target_logprobs,
    token_features,
    token_outputs,
)
from localmotion_workloads.models.decoder.packing import packed_metadata
from localmotion_workloads.models.decoder.rotary import RotaryEmbedding
from localmotion_workloads.models.moe import close_experts, expert_construction

from .attention import Attention, GatedDeltaNet, rms_norm
from .experts import MoE
from .initialization import Embedding, Head


class Block(nn.Module):
    def __init__(self, config, index, expert_factory):
        super().__init__()
        self.kind = config.layer_kind(index)
        self.attn_norm = rms_norm(config.d_model, config)
        self.mixer = Attention(config) if self.kind == "full" else GatedDeltaNet(config)
        self.ffn_norm = rms_norm(config.d_model, config)
        self.moe = MoE(config, index, expert_factory=expert_factory)

    def forward(
        self,
        hidden,
        packing,
        rotary,
        cumulative,
        chunk_indices,
        *,
        tokens=None,
        router_mask=None,
    ):
        normalized = self.attn_norm(hidden)
        if self.kind == "full":
            update = self.mixer(normalized, packing, rotary)
        else:
            update = self.mixer(
                normalized,
                cumulative,
                chunk_indices,
                context_size=packing.context_size,
                context_rank=packing.context_rank,
            )
        hidden = hidden + update
        return self.moe(self.ffn_norm(hidden), hidden, router_mask=router_mask)


class QwenMoE(nn.Module):
    """Published text architecture with local MLOps or EP routed experts.

    Select ``expert_backend="quack"`` (default) or ``"te"`` for EP experts.
    For EP, supply ``ep_group`` and either ``token_capacity`` or a caller-owned
    ``buffer``. One model-owned buffer is reused across every block, including
    the expert publication banks. ``expert_parameters()`` identifies rank-unique
    parameters; all others are replicas. Communication resources are released
    by ``close()``. CPU/meta construction without EP needs no GPU dependencies.
    Alternatively, ``expert_factory`` supplies independently owned leaf modules,
    such as portable Quack layers with resources initialized by the caller.
    """

    SUPPORTS_PACKED = True
    block_class = Block

    @staticmethod
    def output_mixer(config):
        return rms_norm(config.d_model, config)

    def embed_tokens(self, tokens, **images):
        hidden = mlops.embedding(tokens, self.embed.weight)
        if images:
            from localmotion_workloads.inputs.vision.tower import inject

            hidden = inject(self, hidden, **images)
        return hidden

    def __init__(
        self,
        config,
        *,
        ep_group=None,
        token_capacity=None,
        buffer=None,
        device=None,
        parameter_device=None,
        dtype=None,
        router_dtype=None,
        compute_precision="bf16",
        weight_grad_dtype=torch.bfloat16,
        activation_transport="bf16",
        expert_backend="quack",
        expert_factory=None,
    ):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList()
        with expert_construction(
            config,
            renormalize_topk=True,
            ep_group=ep_group,
            token_capacity=token_capacity,
            buffer=buffer,
            device=device,
            parameter_device=parameter_device,
            dtype=dtype,
            router_dtype=router_dtype,
            compute_precision=compute_precision,
            weight_grad_dtype=weight_grad_dtype,
            activation_transport=activation_transport,
            expert_backend=expert_backend,
            expert_factory=expert_factory,
        ) as experts:
            self.embed = Embedding(
                config.vocab_size, config.d_model, std=config.initializer_range
            )
            self.rotary = RotaryEmbedding(
                config.rotary_width, base=config.rope_base, capacity=config.max_seq_len
            )
            for index in range(config.n_layers):
                self.blocks.append(self.block_class(config, index, experts))
            self.final_norm = self.output_mixer(config)
            self.lm_head = Head(
                config.d_model, config.vocab_size, std=config.initializer_range
            )
        # Only plain metadata is retained; runtime handles on the leaf layers
        # own the communication resources and remain safe to copy for capture.
        self._owns_buffer = ep_group is not None and buffer is None

    def expert_parameters(self):
        for block in self.blocks:
            if block.moe.expert_parallel:
                yield from block.moe.experts.expert_parameters()

    def close(self):
        owns_buffer, self._owns_buffer = self._owns_buffer, False
        close_experts(
            (block.moe.experts for block in self.blocks if block.moe.expert_parallel),
            destroy_buffer=owns_buffer,
        )

    def hidden(
        self,
        tokens,
        sequence_lengths=None,
        *,
        return_metrics=False,
        router_mask=None,
        detach_metrics=True,
        mrope=None,
        **images,
    ):
        c = self.config
        packing = packed_metadata(tokens, sequence_lengths, capacity=c.max_seq_len)
        cumulative, chunks = None, None
        if c.full_attention_interval > 1:
            cumulative, chunks = packing.linear_metadata(tokens, sequence_lengths)
        hidden = self.embed_tokens(tokens, **images)
        rotary = self.rotary
        if mrope is not None:
            from localmotion_workloads.inputs.vision.tower import packed_rotary

            rotary = packed_rotary(rotary, mrope, packing=packing)
        counts, probabilities = [], []
        for block in self.blocks:
            hidden, count, probability = block(
                hidden,
                packing,
                rotary,
                cumulative,
                chunks,
                tokens=tokens,
                router_mask=router_mask,
            )
            counts.append(count)
            probabilities.append(probability)
        # Start the output stage before collecting statistics from all routers.
        normalized = self.final_norm(hidden)
        counts = torch.stack(counts)
        probabilities = torch.stack(probabilities)
        # Same balancing definition as concatenating all layers' router logits:
        # E * sum_e(mean assignment frequency_e * mean router probability_e).
        total = (
            tokens.numel() if router_mask is None else router_mask.sum().clamp_min(1)
        ) * c.n_layers
        # HF sums assignment fractions over the K choices (it does not divide
        # those counts by K); a balanced router therefore has auxiliary ~= K.
        frequency = counts.sum(0).float() / total
        auxiliary = c.n_experts * (frequency * probabilities.sum(0) / total).sum()
        result = normalized, auxiliary
        if return_metrics:
            return (
                *result,
                {
                    "expert_counts": counts,
                    "probability_sum": probabilities.detach()
                    if detach_metrics
                    else probabilities,
                },
            )
        return result

    def forward(self, tokens, sequence_lengths=None):
        hidden, _ = self.hidden(tokens, sequence_lengths)
        return self.lm_head(hidden)

    def target_logprobs(
        self, tokens, targets, sequence_lengths=None, *, head_chunk_size=None
    ):
        """FP32 target logprobs for weighted token and policy objectives.

        This exposes the token distribution. The existing ``loss`` method owns
        the separately weighted router-balancing term and retains its semantics.
        """
        hidden, _ = self.hidden(tokens, sequence_lengths)
        return target_logprobs(
            hidden, self.lm_head, targets, chunk_size=head_chunk_size
        )

    token_features = token_features
    token_outputs = token_outputs

    def loss(
        self,
        tokens,
        targets,
        *,
        seq_lens=None,
        reduction="mean",
        aux_coef=None,
        head_chunk_size=None,
        return_metrics=False,
    ):
        hidden, auxiliary = self.hidden(tokens, seq_lens)
        kwargs = {} if head_chunk_size is None else {"chunk_size": head_chunk_size}
        head = self.lm_head.loss(hidden, targets, reduction=reduction, **kwargs)
        coefficient = self.config.router_aux_loss_coef if aux_coef is None else aux_coef
        loss = head + coefficient * auxiliary_share(auxiliary, targets, reduction)
        if not return_metrics:
            return loss
        trained = targets.ne(-100).sum()
        return loss, {
            "ce_sum": head.detach() if reduction == "sum" else head.detach() * trained,
            "auxiliary_sum": auxiliary.detach() * trained,
            "trained_tokens": trained,
        }


class Qwen3MoE(QwenMoE):
    """Qwen3 GQA decoder with routed experts in every block."""

    def __init__(self, config=None, **options):
        from ..qwen3moe.config import Config

        super().__init__(Config() if config is None else config, **options)


class Qwen35MoE(QwenMoE):
    """Qwen3.5 hybrid DeltaNet/GQA decoder with routed and shared experts."""

    def __init__(self, config=None, **options):
        from ..qwen35moe.config import Config

        super().__init__(Config() if config is None else config, **options)
