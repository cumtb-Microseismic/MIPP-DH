from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Preserve checkpoint names and pre-norm math on legacy torch builds.
# Prefer the native encoder when the batch-first, pre-norm API is available.
import copy
import inspect
_NATIVE_ENCODER = {"norm_first", "batch_first"}.issubset(
    inspect.signature(nn.TransformerEncoderLayer.__init__).parameters
)


class _LegacyPreNorm(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        x = self.norm1(src).transpose(0, 1)
        x = self.self_attn(x, x, x, key_padding_mask=src_key_padding_mask,
                           need_weights=False)[0].transpose(0, 1)
        src = src + self.dropout1(x)
        x = self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(src)))))
        return src + self.dropout2(x)


class _LegacyStack(nn.Module):
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, src, src_key_padding_mask=None):
        for block in self.layers:
            src = block(src, src_key_padding_mask=src_key_padding_mask)
        return src


def encoder_layer(d_model, nhead, dim_feedforward, dropout, activation, batch_first, norm_first):
    if _NATIVE_ENCODER:
        return nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward,
            dropout=dropout, activation=activation, batch_first=batch_first, norm_first=norm_first)
    if activation != "gelu" or not (norm_first and batch_first):
        raise ValueError("The legacy adapter requires batch-first pre-norm GELU layers")
    return _LegacyPreNorm(d_model, nhead, dim_feedforward, dropout)


def encoder_stack(layer, num_layers):
    if isinstance(layer, _LegacyPreNorm):
        return _LegacyStack(layer, num_layers)
    return nn.TransformerEncoder(layer, num_layers=num_layers)


def _groups(channels: int) -> int:
    for group in (8, 4, 2):
        if channels % group == 0:
            return group
    return 1


def match_length(x: torch.Tensor, target_len: int) -> torch.Tensor:
    length = x.size(-1)
    if length == target_len:
        return x
    if length > target_len:
        start = (length - target_len) // 2
        return x[..., start:start + target_len]
    left = (target_len - length) // 2
    right = target_len - length - left
    return F.pad(x, (left, right))


class DepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        hidden = max(out_ch // 4, 8)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.GELU(),
            DepthwiseConv1d(out_ch, kernel_size=9, dilation=dilation),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            DepthwiseConv1d(out_ch, kernel_size=7, dilation=max(1, dilation // 2)),
            nn.GroupNorm(_groups(out_ch), out_ch),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_ch, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        return F.gelu(h * self.se(h) + self.proj(x))


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.GELU(),
        )
        self.refine = ResidualBlock(out_ch, out_ch, dilation=2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.down(x))


class Head(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            ResidualBlock(in_ch, in_ch, dilation=1, dropout=dropout),
            DepthwiseConv1d(in_ch, kernel_size=11, dilation=1),
            nn.GroupNorm(_groups(in_ch), in_ch),
            nn.GELU(),
            nn.Conv1d(in_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalTransformerBlock(nn.Module):
    """Transformer block for low-resolution temporal features."""

    def __init__(self, channels: int, dropout: float = 0.08, layers: int = 1):
        super().__init__()
        heads = 8 if channels % 8 == 0 else 4
        layer = encoder_layer(
            d_model=channels,
            nhead=heads,
            dim_feedforward=channels * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = encoder_stack(layer, num_layers=layers)
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.local = ResidualBlock(channels, channels, dilation=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        tokens = local.transpose(1, 2)
        tokens = tokens + self.layers(tokens)
        return self.norm(tokens.transpose(1, 2))


class BottleneckContext(nn.Module):
    def __init__(self, channels: int, dropout: float, transformer_layers: int = 2):
        super().__init__()
        self.local = nn.Sequential(
            ResidualBlock(channels, channels, dilation=2, dropout=dropout),
            ResidualBlock(channels, channels, dilation=4, dropout=dropout),
            ResidualBlock(channels, channels, dilation=8, dropout=dropout),
        )
        self.global_context = TemporalTransformerBlock(channels, dropout=dropout, layers=transformer_layers)
        self.norm = nn.GroupNorm(_groups(channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.local(x)
        return self.norm(h + self.global_context(h))


class AttentionGate(nn.Module):
    """Gate encoder skip features with decoder context."""

    def __init__(self, skip_ch: int, gate_ch: int, hidden_ch: Optional[int] = None):
        super().__init__()
        hidden = hidden_ch or max(skip_ch // 2, 16)
        self.skip_proj = nn.Conv1d(skip_ch, hidden, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv1d(gate_ch, hidden, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        gate = match_length(gate, skip.size(-1))
        alpha = self.psi(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * (0.20 + 0.80 * alpha)


class AttentionUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.skip_gate = AttentionGate(skip_ch, out_ch)
        self.refine = ResidualBlock(out_ch + skip_ch, out_ch, dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = match_length(self.up(x), skip.size(-1))
        skip = self.skip_gate(skip, x)
        return self.refine(torch.cat([x, skip], dim=1))


class PlainUpBlock(nn.Module):
    """Decoder block with an ordinary concatenated skip (no attention gate)."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.refine = ResidualBlock(out_ch + skip_ch, out_ch, dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = match_length(self.up(x), skip.size(-1))
        return self.refine(torch.cat([x, skip], dim=1))


class LocalBottleneckContext(nn.Module):
    """Same local multi-dilation context but without the Transformer branch."""
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.local = nn.Sequential(
            ResidualBlock(channels, channels, dilation=2, dropout=dropout),
            ResidualBlock(channels, channels, dilation=4, dropout=dropout),
            ResidualBlock(channels, channels, dilation=8, dropout=dropout),
        )
        self.norm = nn.GroupNorm(_groups(channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.local(x) + x)


class PhaseGuidedPolarityEventHead(nn.Module):
    """Classify first-motion polarity by pooling around the predicted P phase."""

    def __init__(self, feature_ch: int, dropout: float = 0.08):
        super().__init__()
        self.refine = nn.Sequential(
            ResidualBlock(feature_ch, feature_ch, dilation=1, dropout=dropout),
            DepthwiseConv1d(feature_ch, kernel_size=9, dilation=1),
            nn.GroupNorm(_groups(feature_ch), feature_ch),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_ch + 4),
            nn.Linear(feature_ch + 4, feature_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_ch, 3),
        )

    def forward(
        self,
        features: torch.Tensor,
        phase_prob: torch.Tensor,
        polarity_logits: torch.Tensor,
    ) -> torch.Tensor:
        h = self.refine(features)
        p_prob = phase_prob[:, 0, :]
        p_conf = p_prob.max(dim=1).values
        weight = F.softmax(p_prob * 8.0, dim=1)
        pooled_feature = (h * weight[:, None, :]).sum(dim=-1)
        pooled_pol = (polarity_logits * weight[:, None, :]).sum(dim=-1)
        event_feature = torch.cat([pooled_feature, pooled_pol, p_conf[:, None]], dim=1)
        return self.classifier(event_feature)


class EnhancedMicroseismicUNet(nn.Module):
    """Attention U-Net for phase picking and first-motion polarity.

    Input:
        waveform: (B, 3, L), channel order ZNE
    Output:
        phase_logits:          (B, 3, L), P / S / Noise
        polarity_logits:       (B, 3, L), Up / Down / No-Pol
        polarity_event_logits: (B, 3),    Up / Down / No-Pol

    Enhanced U-Net features:
        - Transformer at Down3 low-resolution feature.
        - Two Transformer layers at bottleneck.
        - Attention-gated skip connections.
        - P-centered event-level polarity head.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        mid_transformer_layers: int = 1,
        context_transformer_layers: int = 2,
        use_transformer: bool = True,
        use_attention_skip: bool = True,
    ):
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(_groups(c), c),
            nn.GELU(),
            ResidualBlock(c, c, dilation=1, dropout=0.02),
        )
        self.down1 = DownBlock(c, c * 2, dropout=0.03)
        self.down2 = DownBlock(c * 2, c * 4, dropout=0.04)
        self.down3 = DownBlock(c * 4, c * 8, dropout=0.06)
        self.mid_context = (TemporalTransformerBlock(c * 8, dropout=0.08, layers=mid_transformer_layers)
                            if use_transformer else nn.Identity())
        self.down4 = DownBlock(c * 8, c * 8, dropout=0.08)
        self.context = (BottleneckContext(c * 8, dropout=0.10, transformer_layers=context_transformer_layers)
                        if use_transformer else LocalBottleneckContext(c * 8, dropout=0.10))

        up = AttentionUpBlock if use_attention_skip else PlainUpBlock
        self.up4 = up(c * 8, c * 8, c * 8, dropout=0.06)
        self.up3 = up(c * 8, c * 4, c * 4, dropout=0.05)
        self.up2 = up(c * 4, c * 2, c * 2, dropout=0.04)
        self.up1 = up(c * 2, c, c, dropout=0.03)

        self.ablation_config = {
            "use_transformer": bool(use_transformer),
            "use_attention_skip": bool(use_attention_skip),
        }

        self.phase_head = Head(c, 3, dropout=0.02)
        self.polarity_pre = ResidualBlock(c + 3, c, dilation=1, dropout=0.04)
        self.polarity_head = Head(c, 3, dropout=0.03)
        self.polarity_event_head = PhaseGuidedPolarityEventHead(c, dropout=0.08)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        original_len = x.size(-1)
        pad_len = (16 - original_len % 16) % 16
        if pad_len:
            x = F.pad(x, (0, pad_len))

        e1 = self.stem(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.mid_context(self.down3(e3))
        b = self.context(self.down4(e4))

        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        phase_logits = self.phase_head(d1)
        phase_prob = F.softmax(phase_logits, dim=1).detach()
        polarity_features = self.polarity_pre(torch.cat([d1, phase_prob], dim=1))
        polarity_logits = self.polarity_head(polarity_features)
        polarity_event_logits = self.polarity_event_head(polarity_features, phase_prob, polarity_logits)

        if pad_len:
            phase_logits = phase_logits[..., :-pad_len]
            polarity_logits = polarity_logits[..., :-pad_len]

        return {
            "phase_logits": phase_logits,
            "polarity_logits": polarity_logits,
            "polarity_event_logits": polarity_event_logits,
        }


MicroseismicPickPolarityNet = EnhancedMicroseismicUNet

