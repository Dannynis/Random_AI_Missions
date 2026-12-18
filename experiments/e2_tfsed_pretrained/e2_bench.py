"""E2 bench: the E1 weak-label T-F segmentation heads on top of a pretrained audio transformer.

usage:
  python e2_bench.py build                 # E1 scenes + backbone filterbank features -> $RUN_DIR/ckpt
  python e2_bench.py worker <w> <nw>       # trains/evaluates (arm, seed) jobs w, w+nw, ... (skips finished)
  python e2_bench.py collect               # $RUN_DIR/out/summary.json

env: E2_MODE = ft (pretrained, fine-tuned; default) | frozen (pretrained, backbone fixed) | scratch (same
     architecture, random init) | lr5e6 (fine-tuned at a 10x lower backbone lr) | top2 / top4 (only the last 2 / 4
     encoder blocks fine-tuned; the last three modes were added for E3); E2_ARMS = comma list of arms (default all
     five); E2_TINY=1 for a smoke-scale run; E2_AST = backbone checkpoint name. E1_SCENE_SEED_OFFSET draws a
     different scene set (default 0 = the E1 scenes). E2_BACKBONE = ast (default) | cnn14 (PANNs CNN14, 16 kHz
     AudioSet checkpoint, read from $HF_HOME/lab_data/panns/cnn14_16k_state.pt; modes ft / frozen / top2; added for E4).
     E5 modes (AST only): attn (in every block only the self-attention sublayer and its pre-norm train) | mlp
     (in every block only the MLP sublayer and its pre-norm train); both also train the final norm.
     E6 modes (AST only): ln (only the LayerNorm weights and biases train, lr 1e-3) | bias (BitFit: only bias terms
     of the encoder and final norm train, lr 1e-3) | lora (rank-8 LoRA on query and value in every block, alpha 16,
     lr 5e-4; base weights frozen) | lpft (LP-FT: 15 epochs with the backbone frozen, then 15 epochs of full
     fine-tuning at 5e-5 on its own warm-up + cosine schedule).
     E7 modes (AST only, learning-rate dose of two E6 modes): bias3e3 / bias1e2 (BitFit at lr 3e-3 / 1e-2) | lora5e5
     (the E6 LoRA at lr 5e-5, the full-fine-tuning lr).
     E8 modes (AST only, anchored full fine-tuning at lr 5e-5): sp3 / sp2 / sp1 / sp0 (L2-SP: loss + alpha/2 * sum over
     backbone weights of (w - w_pretrained)^2, alpha = 1e-3 / 1e-2 / 1e-1 / 1) | fd1 / fd10 (feature distillation: loss +
     beta * ||g - g0||^2 / ||g0||^2 on the final token grid, g0 from a frozen copy of the pretrained backbone, beta =
     1 / 10). E9 adds sp3e2 / sp3e1 (L2-SP, alpha = 3e-2 / 3e-1). Every mode that moves the backbone also records `move` = ||w - w0|| / ||w0|| over the backbone weights.
     E12: E2_MAE_VARIANT = pt swaps in the self-supervised AudioMAE checkpoint (no label fine-tuning), weights from
     $E2_MAE_FILE or $HF_HOME/lab_data/audiomae_pt/model.safetensors.
     E13: E2_AST_INIT = deit builds the AST architecture of E2_AST but initialises it from ImageNet DeiT-B/16-384
     (distilled) as in the AST paper (patch kernel summed over RGB, 24 x 24 position grid interpolated in time and
     centre-cropped in frequency; no audio training). Weights from $E2_DEIT_FILE or
     $HF_HOME/lab_data/deit_b384/model.safetensors.
     E10: E2_BACKBONE = audiomae (a ViT-B/16 pretrained by masked autoencoding on AudioSet and fine-tuned on
     AudioSet-20k, timm weights read from $E2_MAE_FILE, default $HF_HOME/lab_data/audiomae/model.safetensors; same
     128-bin filterbank and input scaling as AST; non-overlapping 16 x 16 patches give an 8-frequency x 25-time token
     grid on the 4 s scenes). Modes ft / frozen and the L2-SP modes.

Scenes, ground truth, heads, losses and metrics are E1's (`../e1_tfsed_real`), unchanged. The scenes are the same
scenes as E1 (same generator and seeds); the builder additionally keeps the mixture waveform so that the
backbone's own 128-bin filterbank can be computed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E1 = Path(__file__).resolve().parent.parent / "e1_tfsed_real"
sys.path.insert(0, str(E1))
sys.path.insert(0, str(E1 / "legacy"))
import tfsed_pooling as tp  # noqa: E402
import e1_scenes as sc       # noqa: E402

tp.ARMS["gwrp995"] = dict(pool="gwrp", decay=0.995)
tp.ARMS["gwrp995_gate"] = dict(pool="gwrp", decay=0.995, gate="absdb")

TINY = bool(os.environ.get("E2_TINY"))
MODE = os.environ.get("E2_MODE", "ft")
assert MODE in ("ft", "frozen", "scratch", "lr5e6", "top2", "top4", "attn", "mlp", "ln", "bias", "lora", "lpft",
                "bias3e3", "bias1e2", "lora5e5", "sp3", "sp2", "sp1", "sp0", "fd1", "fd10", "sp3e2", "sp3e1")
BASE_MODE = {"bias3e3": "bias", "bias1e2": "bias", "lora5e5": "lora",   # E7: same adaptation, other lr
             "sp3": "ft", "sp2": "ft", "sp1": "ft", "sp0": "ft", "fd1": "ft", "fd10": "ft",
             "sp3e2": "ft", "sp3e1": "ft"}.get(MODE, MODE)   # E8: anchored ft
SP_MODES = ("sp3", "sp2", "sp1", "sp0", "sp3e2", "sp3e1")
SP_ALPHA = {"sp3": 1e-3, "sp2": 1e-2, "sp1": 1e-1, "sp0": 1.0, "sp3e2": 3e-2, "sp3e1": 3e-1}.get(MODE, 0.0)   # E8 L2-SP strength
FD_BETA = {"fd1": 1.0, "fd10": 10.0}.get(MODE, 0.0)                 # E8 feature-distillation weight
BACKBONE = os.environ.get("E2_BACKBONE", "ast")
MAE_VARIANT = os.environ.get("E2_MAE_VARIANT", "ft20k")   # audiomae only: ft20k (E10) | pt (E12)
assert MAE_VARIANT in ("ft20k", "pt")
assert BACKBONE in ("ast", "cnn14", "audiomae")
assert BACKBONE == "ast" or MODE in ("ft", "frozen", "top2") or (BACKBONE == "audiomae" and MODE in SP_MODES)
AST_INIT = os.environ.get("E2_AST_INIT", "audioset")   # ast only: audioset (default) | deit (E13: ImageNet DeiT, no audio training)
assert AST_INIT in ("audioset", "deit") and (AST_INIT == "audioset" or BACKBONE == "ast")
TOPK = {"top2": 2, "top4": 4}.get(MODE)   # fine-tune only the last k encoder blocks (+ final norm)
AST = os.environ.get("E2_AST", "MIT/ast-finetuned-audioset-10-10-0.4593")
ARMS = os.environ.get("E2_ARMS", "gwrp995_gate,gwrp995,gwrp99_gate,gwrp99,strong").split(",")
GATED = ("gwrp995_gate", "gwrp99_gate")
SEEDS = [0, 1] if TINY else [0, 1, 2, 3, 4]
N = dict(train=64, val=32, test=32, test_gain=32) if TINY else \
    dict(train=10000, val=1000, test=2000, test_gain=2000)
EPOCHS = 2 if TINY else {"ft": 15, "frozen": 15, "scratch": 30, "lr5e6": 15, "top2": 15, "top4": 15, "attn": 15, "mlp": 15,
                         "ln": 15, "bias": 15, "lora": 15, "lpft": 30}[BASE_MODE]
LP_EPOCHS = (1 if TINY else 15) if MODE == "lpft" else 0   # E6 LP-FT: backbone frozen for the first LP_EPOCHS
BATCH = 32
LR_HEAD = 1e-3
LR_BACKBONE = {"ft": 5e-5, "frozen": 0.0, "scratch": 3e-4, "lr5e6": 5e-6, "top2": 5e-5, "top4": 5e-5, "attn": 5e-5, "mlp": 5e-5,
               "ln": 1e-3, "bias": 1e-3, "lora": 5e-4, "lpft": 5e-5,
               "bias3e3": 3e-3, "bias1e2": 1e-2, "lora5e5": 5e-5,
               "sp3": 5e-5, "sp2": 5e-5, "sp1": 5e-5, "sp0": 5e-5, "fd1": 5e-5, "fd10": 5e-5,
               "sp3e2": 5e-5, "sp3e1": 5e-5}[MODE]
FB_STD = 4.5689974          # the backbone's published input scaling: (x - mean) / (2 * std)
E1_GAP_W64 = 0.210          # E1 width 64: strong 0.328 - gwrp995_gate 0.118
RUN = Path(os.environ.get("RUN_DIR", "run_local"))
CK, OUT = RUN / "ckpt", RUN / "out"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def split_path(s):
    return CK / f"scenes_{s}.npz"


def fb_path(s):
    return CK / f"fbank_{s}.npy"


def cnn14_state():
    return torch.load(Path(os.environ["HF_HOME"]) / "lab_data" / "panns" / "cnn14_16k_state.pt", map_location="cpu",
                      weights_only=True)


def cnn14_logmel(wave: np.ndarray) -> np.ndarray:
    """CNN14's own front end (512-pt Hann STFT, 10 ms hop, the checkpoint's 64-bin mel matrix, 10 log10). -> (N, T, 64)"""
    melw = cnn14_state()["logmel_extractor.melW"].float()
    win = torch.hann_window(512)
    out = []
    for i in range(0, len(wave), 256):
        w = torch.from_numpy(np.asarray(wave[i:i + 256], dtype=np.float32))
        p = torch.stft(w, 512, 160, 512, win, center=True, pad_mode="reflect", return_complex=True).abs() ** 2
        out.append((10 * torch.log10(torch.clamp(p.transpose(1, 2) @ melw, min=1e-10))).numpy().astype(np.float16))
    return np.concatenate(out)


def fbank(wave: np.ndarray) -> np.ndarray:
    """The backbone's front end (Kaldi-style 128-bin log filterbank, 10 ms hop), per scene. -> (N, frames, 128)"""
    import torchaudio.compliance.kaldi as kaldi
    out = []
    for x in wave:
        w = torch.from_numpy(x)[None]
        w = w - w.mean()
        out.append(kaldi.fbank(w, htk_compat=True, sample_frequency=16000, use_energy=False, window_type="hanning",
                               num_mel_bins=128, dither=0.0, frame_shift=10).numpy())
    return np.stack(out).astype(np.float16)


def build():
    CK.mkdir(parents=True, exist_ok=True)
    for s, n in N.items():
        if split_path(s).exists() and fb_path(s).exists():
            continue
        t0 = time.time()
        d, wave = sc.build_split(s, n, with_wave=True)
        fb = cnn14_logmel(wave) if BACKBONE == "cnn14" else fbank(wave)
        tmp = CK / f"fbank_{s}.tmp.npy"
        np.save(tmp, fb)
        tmp.rename(fb_path(s))
        tmp = CK / f"scenes_{s}.tmp.npz"
        sc.save(d, tmp)
        tmp.rename(split_path(s))
        print(f"built {s}: {n} scenes, fbank {fb.shape}, gt frac {d.gt.mean():.4f} ({time.time() - t0:.0f}s)",
              flush=True)


def deit_to_ast(ast) -> dict:
    """E13: map ImageNet DeiT-B/16-384 (distilled, HF layout) onto the AST encoder, following the AST paper's recipe."""
    from safetensors.torch import load_file
    path = os.environ.get("E2_DEIT_FILE") or str(Path(os.environ["HF_HOME"]) / "lab_data" / "deit_b384" / "model.safetensors")
    src = {k[len("deit."):]: v for k, v in load_file(path).items() if k.startswith("deit.")}
    out = ast.state_dict()
    for k in out:
        if k == "embeddings.patch_embeddings.projection.weight":
            out[k] = src[k].sum(1, keepdim=True)                       # (H, 3, 16, 16) -> (H, 1, 16, 16), summed as in AST
        elif k == "embeddings.position_embeddings":
            c = ast.config
            nf = (c.num_mel_bins - c.patch_size) // c.frequency_stride + 1
            nt = (c.max_length - c.patch_size) // c.time_stride + 1
            pe = src[k]                                                 # (1, 2 + 24 * 24, H)
            g = int(round((pe.shape[1] - 2) ** 0.5))
            grid = pe[:, 2:].reshape(1, g, g, -1).permute(0, 3, 1, 2)  # (1, H, 24, 24)
            grid = F.interpolate(grid, size=(g, nt), mode="bilinear", align_corners=False) if nt > g else grid[..., :nt]
            f0 = g // 2 - nf // 2
            grid = grid[:, :, f0:f0 + nf] if nf <= g else F.interpolate(grid, size=(nf, nt), mode="bilinear", align_corners=False)
            out[k] = torch.cat([pe[:, :2], grid.flatten(2).transpose(1, 2)], 1)   # frequency-major, as AST
        else:
            assert k in src and src[k].shape == out[k].shape, f"DeiT key missing or mismatched: {k}"
            out[k] = src[k]
    return out


class ASTSeg(nn.Module):
    """Audio-transformer encoder on its own filterbank + a light decoder at the E1 mask resolution.

    The patch-token grid (12 frequency x ~39 time patches) is projected, upsampled to the 250 x 64 log-mel
    grid of the scenes, concatenated with a conv stem of that log-mel, and mapped to per-class mask logits.
    """

    def __init__(self, n_classes: int, mode: str):
        super().__init__()
        from transformers import ASTConfig, ASTModel
        if mode == "scratch":
            self.ast = ASTModel(ASTConfig.from_pretrained(AST))
        elif AST_INIT == "deit":
            self.ast = ASTModel(ASTConfig.from_pretrained(AST))
            self.ast.load_state_dict(deit_to_ast(self.ast))
        else:
            self.ast = ASTModel.from_pretrained(AST)
        # pretrained weights (CPU copy) for the E8 movement statistic; taken before any checkpoint is loaded
        self.w0 = {k: v.detach().clone() for k, v in self.ast.state_dict().items()} if mode != "frozen" else None
        self.frozen = mode == "frozen"
        if self.frozen:
            self.ast.requires_grad_(False)
        if TOPK:
            self.ast.embeddings.requires_grad_(False)
            for blk in self.ast.encoder.layer[:len(self.ast.encoder.layer) - TOPK]:
                blk.requires_grad_(False)
        if mode in ("attn", "mlp"):   # E5: one sublayer type trains in every block
            self.ast.embeddings.requires_grad_(False)
            for blk in self.ast.encoder.layer:
                blk.requires_grad_(False)
                if mode == "attn":
                    part = (blk.attention, blk.layernorm_before)
                else:
                    part = (blk.intermediate, blk.output, blk.layernorm_after)
                for m in part:
                    m.requires_grad_(True)
        if mode in ("ln", "bias", "lora"):   # E6: low-movement adaptations
            self.ast.requires_grad_(False)
            if mode == "ln":
                for n_, m in self.ast.named_modules():
                    if isinstance(m, nn.LayerNorm) and not n_.startswith("embeddings"):
                        m.requires_grad_(True)
            elif mode == "bias":
                for n_, p in self.ast.named_parameters():
                    if n_.endswith(".bias") and not n_.startswith("embeddings"):
                        p.requires_grad_(True)
            else:
                for blk in self.ast.encoder.layer:
                    a = blk.attention.attention
                    a.query, a.value = LoRALinear(a.query), LoRALinear(a.value)
        h = self.ast.config.hidden_size
        self.proj = nn.Conv2d(h, 128, 1)
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(160, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, n_classes, 1))

    def tokens(self, fb):
        e = self.ast.embeddings
        x = e.patch_embeddings(fb)                                  # (B, 12 * Tp, H), frequency-major
        nf = (self.ast.config.num_mel_bins - self.ast.config.patch_size) // self.ast.config.frequency_stride + 1
        tp_ = x.shape[1] // nf
        pos = e.position_embeddings
        grid = pos[:, 2:].reshape(1, nf, -1, pos.shape[-1])[:, :, :tp_].reshape(1, nf * tp_, -1)
        b = x.shape[0]
        x = torch.cat([e.cls_token.expand(b, -1, -1) + pos[:, :1],
                       e.distillation_token.expand(b, -1, -1) + pos[:, 1:2], x + grid], 1)
        x = self.ast.layernorm(self.ast.encoder(x)[0])
        return x[:, 2:].reshape(b, nf, tp_, -1).permute(0, 3, 2, 1)   # (B, H, time, freq)

    def forward(self, x, fb):
        amp = torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda")
        if self.frozen:
            self.ast.eval()
            with torch.no_grad(), amp:
                g = self.tokens(fb)
        else:
            with amp:
                g = self.tokens(fb)
        self.last_tokens = g   # E8 feature distillation reads the token grid of the latest forward
        g = F.interpolate(self.proj(g.float()), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec(torch.cat([g, self.stem(x)], 1))


class MAESeg(ASTSeg):
    """ASTSeg with an AudioMAE ViT-B/16 (timm) as the backbone; same projection, stem and decoder. The backbone keeps
    the attribute name `ast`, so parameter grouping, the L2-SP anchor, movement and frozen checkpointing are shared."""

    def __init__(self, n_classes: int, mode: str):
        nn.Module.__init__(self)
        import timm
        from safetensors.torch import load_file
        pt = MAE_VARIANT == "pt"     # E12: the self-supervised checkpoint (no AudioSet labels): token pool, final norm
        sub = "audiomae_pt" if pt else "audiomae"
        path = os.environ.get("E2_MAE_FILE") or str(Path(os.environ["HF_HOME"]) / "lab_data" / sub / "model.safetensors")
        self.ast = timm.create_model("vit_base_patch16_224", pretrained=False, img_size=(1024, 128), in_chans=1,
                                     num_classes=0 if pt else 527, global_pool="token" if pt else "avg")
        self.ast.load_state_dict(load_file(path))
        self.ast.reset_classifier(0)                     # the AudioSet head is unused
        self.w0 = {k: v.detach().clone() for k, v in self.ast.state_dict().items()} if mode != "frozen" else None
        self.frozen = mode == "frozen"
        if self.frozen:
            self.ast.requires_grad_(False)
        self.proj = nn.Conv2d(self.ast.embed_dim, 128, 1)
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(160, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, n_classes, 1))

    def tokens(self, fb):
        m = self.ast
        t = fb.shape[1]
        fb = F.pad(fb, (0, 0, 0, (-t) % 16))             # (B, frames, 128), frames padded to a multiple of 16
        x = m.patch_embed.proj(fb[:, None])              # (B, H, time, 8 freq)
        b, h, tp_, nf = x.shape
        x = x.flatten(2).transpose(1, 2)                 # time-major tokens, as in AudioMAE
        pos = m.pos_embed
        grid = pos[:, 1:].reshape(1, 64, nf, h)[:, :tp_].reshape(1, tp_ * nf, h)
        x = torch.cat([m.cls_token.expand(b, -1, -1) + pos[:, :1], x + grid], 1)
        x = m.norm(m.blocks(m.norm_pre(x)))
        x = m.fc_norm(x[:, 1:])
        return x.reshape(b, tp_, nf, h).permute(0, 3, 1, 2)   # (B, H, time, freq)


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x, with W, b frozen; B starts at zero, so training starts at the backbone."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))
        return F.avg_pool2d(x, pool) if pool != (1, 1) else x


class CNN14Trunk(nn.Module):
    """PANNs CNN14 conv trunk (no dropout, no classifier). Returns block-4 features (512 ch, time/8, freq/8) with
    block-6 features (2048 ch, time/32, freq/32) upsampled onto that grid: (B, 2560, time/8, 8)."""

    CH = (64, 128, 256, 512, 1024, 2048)

    def __init__(self, pretrained: bool):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        cin = 1
        for i, c in enumerate(self.CH, 1):
            setattr(self, f"conv_block{i}", _ConvBlock(cin, c))
            cin = c
        if pretrained:
            st = {k: v for k, v in cnn14_state().items() if k.startswith(("bn0.", "conv_block"))}
            self.load_state_dict(st, strict=True)

    def train(self, mode=True):   # blocks without trainable weights keep their BN statistics fixed
        super().train(mode)
        for m in [self.bn0] + [getattr(self, f"conv_block{i}") for i in range(1, 7)]:
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()
        return self

    def forward(self, fb):
        x = self.bn0(fb[:, None].transpose(1, 3)).transpose(1, 3)          # BN over mel bins, as in CNN14
        for i in range(1, 5):
            x = getattr(self, f"conv_block{i}")(x, (2, 2))
        b4 = x
        x = self.conv_block6(self.conv_block5(x, (2, 2)), (1, 1))
        return torch.cat([b4, F.interpolate(x, size=b4.shape[-2:], mode="bilinear", align_corners=False)], 1)


class CNN14Seg(ASTSeg):
    """ASTSeg with the transformer replaced by the CNN14 trunk; same projection, stem and decoder. (The backbone
    keeps the attribute name `ast` so that parameter grouping and frozen checkpointing are shared.)"""

    def __init__(self, n_classes: int, mode: str):
        nn.Module.__init__(self)
        self.ast = CNN14Trunk(pretrained=True)
        self.frozen = mode == "frozen"
        if self.frozen:
            self.ast.requires_grad_(False)
        if TOPK:
            self.ast.requires_grad_(False)
            for i in range(7 - TOPK, 7):
                getattr(self.ast, f"conv_block{i}").requires_grad_(True)
        self.proj = nn.Conv2d(2560, 128, 1)
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(160, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, n_classes, 1))

    def tokens(self, fb):
        return self.ast(fb)


class E2SED(tp.WeakSED):
    """tp.WeakSED with the U-Net replaced by ASTSeg. Gate, pooling and loss are inherited unchanged."""

    def __init__(self, arm, n_classes, gate_db, mode):
        nn.Module.__init__(self)
        self.arm, self.spec = arm, tp.ARMS[arm]
        assert self.spec["pool"] in ("gwrp", "strong")
        self.net = {"cnn14": CNN14Seg, "audiomae": MAESeg}.get(BACKBONE, ASTSeg)(n_classes, BASE_MODE if mode == MODE else mode)
        self.gate_db = gate_db

    def forward(self, x, fb):
        logits = self.net(x, fb)
        m = torch.sigmoid(logits)
        if self.spec.get("gate") == "absdb":
            m = m * tp.abs_db_gate(x[:, 0], *self.gate_db)[:, None]
        clip = tp.gwrp(m, self.spec["decay"]) if self.spec["pool"] == "gwrp" else m.flatten(2).amax(-1)
        return dict(masks=m, clip=clip.clamp(1e-6, 1 - 1e-6), logits=logits)


@torch.no_grad()
def movement(net):
    """||w - w0|| / ||w0|| over the backbone weights (LoRA counted as its effective weight change)."""
    if getattr(net, "w0", None) is None:
        return None
    cur = {}
    for n_, m in net.ast.named_modules():
        if isinstance(m, LoRALinear):
            cur[f"{n_}.weight"] = m.base.weight + (m.B @ m.A) * m.scale
            cur[f"{n_}.bias"] = m.base.bias
    for k, v in net.ast.state_dict().items():
        k2 = k.replace(".base.", ".")
        if k2 in net.w0 and k2 not in cur:
            cur[k2] = v
    num = sum(float(((cur[k].float().cpu() - w).float() ** 2).sum()) for k, w in net.w0.items() if k in cur)
    den = sum(float((w.float() ** 2).sum()) for w in net.w0.values())
    return (num / den) ** 0.5


def fb_norm(fb, fmu):
    if BACKBONE == "cnn14":   # CNN14's bn0 normalises its own log-mel input
        return fb.float()
    return (fb.float() - fmu) / (2 * FB_STD)


def train(arm, seed, tr, fbt, norm):
    mu, sd, gate_db, fmu = norm
    ck = CK / f"model_{MODE}_{arm}_s{seed}.pt"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = E2SED(arm, tr.labels.shape[1], gate_db, MODE).to(DEV)
    head = [p for n_, p in model.named_parameters() if not n_.startswith("net.ast.")]
    groups = [dict(params=head, lr=LR_HEAD)]
    if MODE != "frozen":
        groups.append(dict(params=[p for p in model.net.ast.parameters() if p.requires_grad], lr=LR_BACKBONE))
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    n = len(tr.labels)
    spe = n // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=EPOCHS * spe,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda" and MODE != "frozen")
    start = 0
    if ck.exists():
        st = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(st["model"], strict=MODE != "frozen"); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start = st["epoch"]
    X = tp.normalise(tr.logmel, mu, sd)
    Y = torch.from_numpy(tr.labels)

    def lpft_lr(step):   # E6 LP-FT backbone lr: 0 while probing, then 10 % warm-up + cosine over the FT steps
        ft0, tot = LP_EPOCHS * spe, (EPOCHS - LP_EPOCHS) * spe
        if step < ft0:
            return 0.0
        u = (step - ft0) / max(tot, 1)
        return LR_BACKBONE * (u / 0.1 if u < 0.1 else 0.5 * (1 + np.cos(np.pi * (u - 0.1) / 0.9)))

    G = torch.from_numpy(tr.gt) if arm == "strong" else None
    anchor = []   # E8 L2-SP: (trainable backbone weight, its pretrained value on the device)
    if SP_ALPHA:
        w0 = model.net.w0
        anchor = [(p, w0[n_].to(DEV)) for n_, p in model.net.ast.named_parameters() if p.requires_grad]
    teacher = None   # E8 feature distillation: frozen copy of the pretrained backbone
    if FD_BETA:
        import copy
        teacher = copy.deepcopy(model.net)
        teacher.ast.load_state_dict(model.net.w0)
        teacher.requires_grad_(False)
        teacher.eval()
    model.train()
    t0 = time.time()
    for ep in range(start, EPOCHS):
        if MODE == "lpft":
            model.net.frozen = ep < LP_EPOCHS
            opt.param_groups[1]["lr"] = lpft_lr(ep * spe)
            model.train()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + ep))
        tot = 0.0
        for i in range(spe):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            out = model(X[idx].to(DEV, non_blocking=True), fb_norm(fbt[idx].to(DEV), fmu))
            loss = model.loss(out, Y[idx].to(DEV), G[idx].to(DEV) if G is not None else None)
            if anchor:
                loss = loss + 0.5 * SP_ALPHA * sum(((p - w) ** 2).sum() for p, w in anchor)
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    g0 = teacher.tokens(fb_norm(fbt[idx].to(DEV), fmu)).float()
                g = model.net.last_tokens.float()
                loss = loss + FD_BETA * ((g - g0) ** 2).sum() / (g0 ** 2).sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if MODE == "lpft":
                opt.param_groups[1]["lr"] = lpft_lr(ep * spe + i + 1)
            tot += loss.item()
        sd_ = {k: v for k, v in model.state_dict().items() if not (MODE == "frozen" and k.startswith("net.ast."))}
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(model=sd_, opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        epoch=ep + 1), tmp)
        tmp.replace(ck)
        if ep == EPOCHS - 1 or ep % 3 == 0:
            print(f"  {MODE} {arm} s{seed} ep{ep + 1} loss {tot / spe:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model, ck


@torch.no_grad()
def predict(model, d, fb, norm, batch=64):
    mu, sd, _, fmu = norm
    X = tp.normalise(d.logmel, mu, sd)
    m, c = [], []
    for i in range(0, len(X), batch):
        o = model(X[i:i + batch].to(DEV), fb_norm(fb[i:i + batch].to(DEV), fmu))
        m.append(o["masks"].float().cpu().numpy().astype(np.float16))
        c.append(o["clip"].float().cpu().numpy())
    return np.concatenate(m), np.concatenate(c)


def run_job(arm, seed, data, fbs, norm):
    res = CK / f"res_{MODE}_{arm}_s{seed}.json"
    if res.exists():
        return
    va = data["val"]
    t0 = time.time()
    model, ck = train(arm, seed, data["train"], fbs["train"], norm)
    mv, cv = predict(model, va, fbs["val"], norm)
    thr = tp.choose_iou_threshold(mv, va)
    r = dict(mode=MODE, arm=arm, seed=seed, iou_thr=thr, train_s=time.time() - t0, move=movement(model.net))
    for s in ("test", "test_gain"):
        mt, ct = predict(model, data[s], fbs[s], norm)
        r[s] = asdict(tp.evaluate(mt, ct, data[s], thr, sc.TARGETS))
        if arm in GATED:   # class-blind energy control, sharing this arm's clip detector
            thr_e = tp.choose_iou_threshold(tp.energy_baseline(va, cv), va)
            r[f"energy_{s}"] = asdict(tp.evaluate(tp.energy_baseline(data[s], ct), ct, data[s], thr_e, sc.TARGETS))
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, default=float))
    tmp.rename(res)
    ck.unlink(missing_ok=True)
    print(f"done {MODE} {arm} s{seed}: test IoU {r['test']['iou']:.3f} mAP {r['test']['clip_map']:.3f} "
          f"disc {r['test']['tf_disc_auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def jobs():
    return [(a, s) for s in SEEDS for a in ARMS]


def worker(w, nw):
    todo = [j for i, j in enumerate(jobs()) if i % nw == w
            and not (CK / f"res_{MODE}_{j[0]}_s{j[1]}.json").exists()]
    if not todo:
        return
    need_gt = any(a == "strong" for a, _ in todo)
    data = {s: sc.load(split_path(s), gt=(s != "train" or need_gt)) for s in N}
    fbs = {s: torch.from_numpy(np.load(fb_path(s))) for s in N}
    tr = data["train"]
    mu, sd = float(tr.logmel.mean()), float(tr.logmel.std())
    gate_db = ((np.percentile(tr.logmel, 50) - mu) / sd, (np.percentile(tr.logmel, 99) - mu) / sd)
    fmu = float(fbs["train"][:2000].float().mean())   # a fixed gain that centres the backbone input
    for arm, seed in todo:
        run_job(arm, seed, data, fbs, (mu, sd, gate_db, fmu))


def _paired(rs, a, b, key="iou", s="test"):
    d = [rs[(a, k)][s][key] - rs[(b, k)][s][key] for k in SEEDS if (a, k) in rs and (b, k) in rs]
    return dict(mean=float(np.mean(d)) if d else None, wins=int(sum(x > 0 for x in d)), n=len(d),
                per_seed=[float(x) for x in d])


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = {}
    for f in CK.glob(f"res_{MODE}_*.json"):
        r = json.loads(f.read_text())
        rs[(r["arm"], r["seed"])] = r
        if "energy_test" in r:
            rs[(f"energy@{r['arm']}", r["seed"])] = dict(test=r["energy_test"], test_gain=r["energy_test_gain"])
    arms = ARMS + [f"energy@{a}" for a in GATED]
    table = {}
    for a in arms:
        for s in ("test", "test_gain"):
            v = [rs[(a, k)][s] for k in SEEDS if (a, k) in rs]
            if v:
                table[f"{a}|{s}"] = {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v])), len(v)]
                                     for m in ("iou", "tf_disc_auc", "clip_map", "frame_auc", "mass_in_gt")}
    need = 4 if not TINY else 1
    e = _paired(rs, "gwrp995_gate", "energy@gwrp995_gate")
    gap = _paired(rs, "strong", "gwrp995_gate")
    crit = dict(
        Q1_beats_energy=dict(pass_=bool(e["mean"] is not None and e["mean"] >= 0.03 and e["wins"] >= need), iou=e),
        Q2_gap_halved=dict(pass_=bool(gap["mean"] is not None and gap["mean"] <= E1_GAP_W64 / 2), iou=gap,
                           bar=E1_GAP_W64 / 2),
        D_gate=dict(iou=_paired(rs, "gwrp995_gate", "gwrp995"),
                    disc_auc=_paired(rs, "gwrp995_gate", "gwrp995", "tf_disc_auc")),
        D_gate99=dict(iou=_paired(rs, "gwrp99_gate", "gwrp99")),
        D_energy99=_paired(rs, "gwrp99_gate", "energy@gwrp99_gate"),
        D_decay995=_paired(rs, "gwrp995_gate", "gwrp99_gate"),
        D_gain_shift={a: _paired({(a, k): dict(x=rs[(a, k)]["test_gain"]) for k in SEEDS if (a, k) in rs} |
                                 {("ref", k): dict(x=rs[(a, k)]["test"]) for k in SEEDS if (a, k) in rs},
                                 a, "ref", s="x") for a in arms},
    )
    per_class = {}
    for a in ("gwrp995_gate", "strong", "energy@gwrp995_gate"):
        v = [rs[(a, k)]["test"]["per_class"] for k in SEEDS if (a, k) in rs]
        if v:
            per_class[a] = {c: float(np.mean([x[c]["iou"] for x in v])) for c in v[0]}
    per_seed = {f"{a}|{k}": {m: rs[(a, k)]["test"][m] for m in ("iou", "clip_map", "tf_disc_auc")}
                for a in arms for k in SEEDS if (a, k) in rs}
    for k_, v_ in per_seed.items():   # E8: backbone movement ||w - w0|| / ||w0|| (absent for older results)
        a_, s_ = k_.split("|")
        v_["move"] = rs[(a_, int(s_))].get("move")
    summ = dict(mode=MODE, backbone={"ast": AST if AST_INIT == "audioset" else "ast_arch_deit_b384_init", "cnn14": "panns_cnn14_16k", "audiomae": {"ft20k": "audiomae_as2m_ft_as20k", "pt": "audiomae_as2m"}[MAE_VARIANT]}[BACKBONE], arms=ARMS, scene_seed_offset=sc.SCENE_SEED_OFFSET, n_results=len(rs), tiny=TINY, epochs=EPOCHS, n=N, criteria=crit,
                table=table, per_class_iou=per_class, per_seed=per_seed)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(dict(mode=MODE, n=len(rs), Q1=crit["Q1_beats_energy"]["pass_"], Q2=crit["Q2_gap_halved"]["pass_"],
                          iou={k.split("|")[0]: round(v["iou"][0], 3) for k, v in table.items() if k.endswith("|test")},
                          clip_map={k.split("|")[0]: round(v["clip_map"][0], 3) for k, v in table.items()
                                    if k.endswith("|test")}), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "collect":
        collect()
