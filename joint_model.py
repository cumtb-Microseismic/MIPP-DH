#!/usr/bin/env python3
"""Trainable whole-array phase + ENZ polarity model; labels never enter forward()."""
from __future__ import annotations
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import inspect
from backbone import EnhancedMicroseismicUNet, encoder_layer, encoder_stack


def load_trusted(path):
    # Only read a trusted local checkpoint. Older torch forwards unknown
    # keywords to pickle, so check the signature instead of retrying errors.
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


class OrdinalEncoding(nn.Module):
    def __init__(self, width):
        super().__init__()
        div = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
        self.register_buffer("divisor", div, persistent=False)

    def forward(self, position):
        angles = position.float()[..., None] * self.divisor
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class ArrayContext(nn.Module):
    def __init__(self, features=32, width=128, layers=2, heads=8):
        super().__init__()
        self.width = width
        self.compress = nn.Sequential(nn.Conv1d(features + 3, 64, 8, 4, 2, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
                                      nn.Conv1d(64, width, 8, 4, 2, bias=False), nn.GroupNorm(8, width), nn.GELU())
        # Temporal neighbourhoods are encoded before receiver attention, not a synchronous receiver vote.
        self.time_context = nn.Sequential(nn.Conv1d(width, width, 9, padding=4, groups=width, bias=False),
                                         nn.GroupNorm(8, width), nn.GELU(), nn.Conv1d(width, width, 1))
        block = encoder_layer(width, heads, width * 4, dropout=0.08,
                                            activation="gelu", batch_first=True, norm_first=True)
        self.receiver_transformer = encoder_stack(block, num_layers=layers)
        self.position = OrdinalEncoding(width)
        self.norm = nn.LayerNorm(width)
        self.decode = nn.Sequential(nn.ConvTranspose1d(width, 64, 8, 4, 2, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
                                    nn.ConvTranspose1d(64, features, 8, 4, 2, bias=False), nn.GroupNorm(8, features), nn.GELU())

    def forward(self, local, base_logits, physical, station_pos):
        b, r, c, t = local.shape
        indices = physical.reshape(-1)
        combined = torch.cat((local, base_logits.softmax(2)), dim=2).reshape(b * r, c + 3, t)
        valid = self.compress(combined[indices])
        valid = valid + self.time_context(valid)
        tc = valid.shape[-1]
        all_features = valid.new_zeros(b * r, self.width, tc)
        all_features[indices] = valid
        x = all_features.reshape(b, r, self.width, tc).permute(0, 3, 1, 2)
        x = x + self.position(station_pos).to(x.dtype)[:, None]
        pad = (~physical)[:, None, :].expand(b, tc, r).reshape(b * tc, r)
        x = self.receiver_transformer(x.reshape(b * tc, r, self.width), src_key_padding_mask=pad)
        x = self.norm(x).reshape(b, tc, r, self.width).permute(0, 2, 3, 1).reshape(b * r, self.width, tc)
        valid = self.decode(x[indices])
        if valid.shape[-1] != t:
            valid = F.interpolate(valid, size=t, mode="linear", align_corners=False)
        output = valid.new_zeros(b * r, c, t)
        output[indices] = valid
        return output.reshape(b, r, c, t)


class JointArrayMIPP(nn.Module):
    def __init__(self, base_channels=32, receiver_width=128, receiver_layers=2, receiver_heads=8,
                 mid_layers=1, context_layers=2):
        super().__init__()
        self.config = dict(base_channels=base_channels, receiver_width=receiver_width,
                           receiver_layers=receiver_layers, receiver_heads=receiver_heads,
                           mid_layers=mid_layers, context_layers=context_layers)
        self.backbone = EnhancedMicroseismicUNet(in_channels=3, base_channels=base_channels,
                        mid_transformer_layers=mid_layers, context_transformer_layers=context_layers,
                        use_transformer=True, use_attention_skip=True)
        self.array_context = ArrayContext(base_channels, receiver_width, receiver_layers, receiver_heads)
        self.phase_delta = nn.Conv1d(base_channels, 3, 1)
        nn.init.normal_(self.phase_delta.weight, std=1e-3)
        nn.init.zeros_(self.phase_delta.bias)
        self.polarity_enz = nn.Sequential(nn.Conv1d(base_channels * 2 + 3, 64, 7, padding=3, bias=False),
                                         nn.GroupNorm(8, 64), nn.GELU(),
                                         nn.Conv1d(64, 64, 7, padding=3, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
                                         nn.Conv1d(64, 6, 1))
        # Only obsolete single-Z heads are unused. All shared layers and both active tasks train.
        for name in ("polarity_pre", "polarity_head", "polarity_event_head"):
            module = getattr(self.backbone, name, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad_(False)

    def initialize_backbone(self, checkpoint):
        ck = load_trusted(checkpoint)
        if "backbone" not in ck:
            raise ValueError("Expected the bundled stripped FULL backbone initializer")
        self.backbone.load_state_dict(ck["backbone"], strict=True)
        return dict(source_epoch=ck.get("epoch"), backbone_tensors=len(ck["backbone"]),
                    array_pretrained=False, backbone_frozen=False)

    def local_features(self, x):
        t = x.shape[-1]
        pad = (-t) % 16
        if pad:
            x = F.pad(x, (0, pad))
        e1 = self.backbone.stem(x)
        e2 = self.backbone.down1(e1)
        e3 = self.backbone.down2(e2)
        e4 = self.backbone.mid_context(self.backbone.down3(e3))
        center = self.backbone.context(self.backbone.down4(e4))
        d4 = self.backbone.up4(center, e4)
        d3 = self.backbone.up3(d4, e3)
        d2 = self.backbone.up2(d3, e2)
        d1 = self.backbone.up1(d2, e1)
        features = d1[..., :t]
        return features, self.backbone.phase_head(features)

    def forward(self, waveform, receiver_mask, station_pos):
        if waveform.ndim != 4 or waveform.shape[2] != 3:
            raise ValueError("Input must be a synchronized full array [B,R,ENZ,T]")
        b, r, _, t = waveform.shape
        if receiver_mask.shape != (b, r) or not receiver_mask.any(1).all():
            raise ValueError("Every array needs at least one physical receiver")
        valid = receiver_mask.reshape(-1)
        x = waveform.reshape(b * r, 3, t)
        local_valid, base_valid = self.local_features(x[valid])
        c = local_valid.shape[1]
        local = local_valid.new_zeros(b * r, c, t)
        base = base_valid.new_zeros(b * r, 3, t)
        local[valid], base[valid] = local_valid, base_valid
        local, base = local.reshape(b, r, c, t), base.reshape(b, r, 3, t)
        context = self.array_context(local, base, receiver_mask, station_pos)
        delta_valid = self.phase_delta(context.reshape(b * r, c, t)[valid])
        delta = delta_valid.new_zeros(b * r, 3, t)
        delta[valid] = delta_valid
        fused = torch.cat((local, context, waveform), dim=2).reshape(b * r, c * 2 + 3, t)
        pol_valid = self.polarity_enz(fused[valid]).reshape(-1, 3, 2, t)
        polarity = pol_valid.new_zeros(b * r, 3, 2, t)
        polarity[valid] = pol_valid
        return dict(phase_logits=base + delta.reshape(b, r, 3, t), phase_logits_base=base,
                    polarity_logits=polarity.reshape(b, r, 3, 2, t), shared_gradient_probe=local_valid)


def normalize_waveform(x, mask):
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    x = ((x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)).clamp(-8, 8)
    return x * mask[..., None, None]


def at_p(logits, p):
    indices = p.clamp(0, logits.shape[-1] - 1)[..., None, None, None]
    return logits.gather(-1, indices.expand(*logits.shape[:-1], 1)).squeeze(-1)
