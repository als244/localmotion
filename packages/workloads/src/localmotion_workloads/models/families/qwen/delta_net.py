"""The Gated DeltaNet sequence mixer on mlops operations, shared by the dense
Qwen 3.5 model and the Qwen mixture families."""

from __future__ import annotations

import mlops
import torch
import torch.nn as nn

from localmotion_workloads.models.decoder.norms import GatedRMSNorm


class GatedDeltaNet(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.A_log = nn.Parameter(torch.empty(config.lin_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.empty(config.lin_v_heads, dtype=torch.float32)
        )
        self.config = config
        self.w_qkvz = nn.Linear(config.d_model, config.qkvz_width, bias=False)
        self.w_qkvz.lora_splits = (
            config.linear_key_width,
            config.linear_key_width,
            config.linear_value_width,
            config.linear_value_width,
        )
        self.w_ba = nn.Linear(config.d_model, 2 * config.lin_v_heads, bias=False)
        self.conv = nn.Conv1d(
            config.convolution_width,
            config.convolution_width,
            config.lin_conv_kernel,
            groups=config.convolution_width,
            bias=False,
        )
        self.lin_norm = GatedRMSNorm(
            config.lin_v_head_dim, epsilon=getattr(config, "norm_epsilon", 1e-5)
        )
        self.w_out = nn.Linear(config.linear_value_width, config.d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the parameters this module owns, in place."""

        with torch.no_grad():
            self.A_log.zero_()
            self.dt_bias.zero_()

    def forward(
        self,
        hidden: torch.Tensor,
        cumulative: torch.Tensor,
        chunk_indices: torch.Tensor,
        *,
        context_size: int = 1,
        context_rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        config = self.config
        batch, sequence, _width = hidden.shape
        qkvz = self.w_qkvz(hidden)
        controls = self.w_ba(hidden)
        projected = qkvz[..., : config.convolution_width]
        conv_weight, a_log, dt_bias = self.conv.weight, self.A_log, self.dt_bias
        key_heads = config.lin_k_heads // context_size
        value_heads = config.lin_v_heads // context_size
        key_width = key_heads * config.lin_k_head_dim
        rows = batch * sequence * context_size
        if context_size > 1:
            from mlops.context_parallel import exchange_projections, head_slice

            # A single all-to-all sends each head's Q/K/V and both controls
            # to the same peer. The output gate stays with the token owner.
            widths = (
                config.linear_key_width,
                config.linear_key_width,
                config.linear_value_width,
            )
            projected = exchange_projections(
                (
                    *projected.flatten(0, 1).split(widths, -1),
                    *controls.flatten(0, 1).chunk(2, -1),
                ),
                size=context_size,
                name="context",
            )
            projected, controls = projected.split(
                (config.convolution_width // context_size, 2 * value_heads), dim=-1
            )
            projected = projected.unsqueeze(0).contiguous()
            conv_weight = torch.cat(
                [
                    head_slice(t, context_rank, size=context_size)
                    for t in conv_weight.split(widths)
                ]
            )
            a_log = head_slice(a_log, context_rank, size=context_size)
            dt_bias = head_slice(dt_bias, context_rank, size=context_size)
        convolved = mlops.causal_conv_silu(
            projected,
            conv_weight,
            cumulative,
            chunk_indices,
        )
        query = mlops.l2_norm(
            convolved[..., :key_width].reshape(rows, key_heads, config.lin_k_head_dim)
        )
        key = mlops.l2_norm(
            convolved[..., key_width : 2 * key_width].reshape(
                rows, key_heads, config.lin_k_head_dim
            )
        )
        value = convolved[..., 2 * key_width :].reshape(
            rows, value_heads, config.lin_v_head_dim
        )
        beta = torch.sigmoid(controls[..., :value_heads].float()).to(hidden.dtype)
        decay = controls[..., value_heads:]
        mixed = mlops.linear_attention(
            query,
            key,
            value,
            beta.reshape(rows, value_heads),
            decay.reshape(rows, value_heads),
            a_log,
            dt_bias,
            cumulative,
            chunk_indices,
        )
        if context_size > 1:
            from mlops.context_parallel import heads_to_rows

            mixed = heads_to_rows(mixed, size=context_size, name="context")
        mixed = mixed.reshape(
            batch, sequence, config.lin_v_heads, config.lin_v_head_dim
        )
        gate = qkvz[..., config.convolution_width :].view_as(mixed)
        normalized = self.lin_norm(mixed, gate)
        return self.w_out(normalized.reshape(batch, sequence, -1))
