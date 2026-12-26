"""
ashare_train.py — Unified 40-feature pure-LOB trainer for all 5 Beyond-DeepLOB models
on the prepared A-share Level-2 dataset (ashare_prepare_data.py output .npz).

Models (--model):
  deeplob   : DeepLOB40   (Backbone40 + LSTM(6*conv, 64) + FC)
  vglob     : VGLOB40     (Backbone40 + FiLM[rel_spread, obi] + LSTM(192, 64) + FC)
  sal       : SAL40       (Backbone40 + 2x SparseAttention(top_k=20) + LSTM(192, 64) + Drop(0.1) + FC)
  pvslob    : PVSLOB40    (2-stream BiN[price, volume] + concat + alternating Transformer + FC)
  pvslob_ca : PVSLOBCA40  (2-stream BiN + bidirectional CrossAttn + alternating Transformer + fixed EMA)
"""
import argparse
import copy
import json
import os
import random
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

try:
    from torch_ema import ExponentialMovingAverage
    HAS_EMA = True
except ImportError:
    HAS_EMA = False


N_FEATS = 40
N_CLASSES = 3
PRICE_IDX = list(range(0, 40, 2))  # 20 ask/bid price cols
VOL_IDX = list(range(1, 40, 2))    # 20 ask/bid volume cols
CLASS_NAMES = ["Up", "Stationary", "Down"]

MODEL_DEFAULTS = {
    "deeplob":   {"lr": 1e-2, "batch_size": 64,  "patience": 10,  "scheduler": "cosine", "drop_last": False},
    "vglob":     {"lr": 1e-2, "batch_size": 64,  "patience": 100, "scheduler": "cosine", "drop_last": True},
    "sal":       {"lr": 3e-3, "batch_size": 64,  "patience": 10,  "scheduler": "cosine", "drop_last": False},
    "pvslob":    {"lr": 1e-4, "batch_size": 256, "patience": 100, "scheduler": "none",   "drop_last": False},
    "pvslob_ca": {"lr": 1e-4, "batch_size": 256, "patience": 20,  "scheduler": "none",   "drop_last": False},
}


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Segment-aware Dataset ─────────────────────────────────────────────────────
class AShareLOBDataset(Dataset):
    """Builds sliding windows strictly within contiguous (stock, day, AM/PM) segments."""

    def __init__(self, X: np.ndarray, G_raw: np.ndarray, Y: np.ndarray,
                 seg_starts: np.ndarray, seg_lengths: np.ndarray, seg_splits: np.ndarray,
                 seg_sym_idx: np.ndarray, split_id: int, seq_size: int,
                 k_index: int, k_val: int):
        self.X = torch.from_numpy(X)
        self.seq_size = int(seq_size)

        target_list = []
        sym_list = []
        gate_list = []

        seg_ids = np.nonzero(seg_splits == split_id)[0]
        for seg_i in seg_ids:
            st = int(seg_starts[seg_i])
            ln = int(seg_lengths[seg_i])
            sym = int(seg_sym_idx[seg_i])
            y_seg = Y[st : st + ln, k_index]
            t_locs = np.nonzero(y_seg >= 0)[0]
            if len(t_locs) == 0:
                continue

            # Guarantee zero bleed past segment boundaries for both window and future horizon
            assert t_locs.min() >= seq_size - 1, f"Window start underflow in seg {seg_i}"
            assert t_locs.max() + k_val <= ln, f"Label horizon overflow in seg {seg_i}"

            # Segment-local cumulative sum for window-mean [rel_spread, obi]
            g_seg = G_raw[st : st + ln].astype(np.float64)
            c = np.vstack([np.zeros((1, g_seg.shape[1]), dtype=np.float64), np.cumsum(g_seg, axis=0)])
            g_win = (c[t_locs + 1] - c[t_locs + 1 - seq_size]) / float(seq_size)

            target_list.append(st + t_locs)
            sym_list.append(np.full(len(t_locs), sym, dtype=np.int64))
            gate_list.append(g_win.astype(np.float32))

        self.target_idx = np.concatenate(target_list).astype(np.int64)
        self.sym_idx = torch.from_numpy(np.concatenate(sym_list).astype(np.int64))
        self.gate = torch.from_numpy(np.vstack(gate_list).astype(np.float32))
        self.y = torch.from_numpy(Y[self.target_idx, k_index].astype(np.int64))
        assert self.y.min().item() >= 0 and self.y.max().item() < N_CLASSES
        assert torch.isfinite(self.gate).all(), "Non-finite values in window gate features"

    def __len__(self) -> int:
        return len(self.target_idx)

    def __getitem__(self, i: int):
        t = int(self.target_idx[i])
        x_win = self.X[t - self.seq_size + 1 : t + 1]  # (seq_size, 40)
        return x_win, self.gate[i], self.y[i], self.sym_idx[i]


def make_loaders(data_path: str, k_index: int, batch_size: int, seed: int, drop_last: bool):
    d = np.load(data_path, allow_pickle=False)
    X = d["X"]
    G_raw = d["G_raw"]
    Y = d["Y"]
    seg_starts = d["seg_starts"]
    seg_lengths = d["seg_lengths"]
    seg_splits = d["seg_splits"]
    seg_sym_idx = d["seg_sym_idx"]
    horizons = [int(h) for h in d["horizons"].tolist()]
    seq_size = int(d["seq_size"].item())
    symbols = [str(s) for s in d["symbols"].tolist()]

    assert X.shape[1] == N_FEATS, f"Expected 40 features, got {X.shape[1]}"
    assert 0 <= k_index < len(horizons), f"k_index={k_index} out of range for horizons={horizons}"
    k_val = horizons[k_index]

    tr_ds = AShareLOBDataset(X, G_raw, Y, seg_starts, seg_lengths, seg_splits, seg_sym_idx, 0, seq_size, k_index, k_val)
    vl_ds = AShareLOBDataset(X, G_raw, Y, seg_starts, seg_lengths, seg_splits, seg_sym_idx, 1, seq_size, k_index, k_val)
    te_ds = AShareLOBDataset(X, G_raw, Y, seg_starts, seg_lengths, seg_splits, seg_sym_idx, 2, seq_size, k_index, k_val)

    # Fixed train-window standardization for VGLOB gate inputs [rel_spread, obi]
    g_mean = tr_ds.gate.float().mean(dim=0)
    g_std = tr_ds.gate.float().std(dim=0)
    print(f"Gate train-set stats (raw): rel_spread mean={g_mean[0]:.6g} std={g_std[0]:.6g}, "
          f"obi mean={g_mean[1]:.6g} std={g_std[1]:.6g}")
    g_std_safe = torch.where(g_std < 1e-12, torch.ones_like(g_std), g_std)
    for ds in (tr_ds, vl_ds, te_ds):
        ds.gate = (ds.gate.float() - g_mean) / g_std_safe

    nw = min(4, os.cpu_count() or 1)
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=(nw > 0))
    gen = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=drop_last, **kw)
    vl_dl = DataLoader(vl_ds, batch_size=batch_size, shuffle=False, **kw)
    te_dl = DataLoader(te_ds, batch_size=batch_size, shuffle=False, **kw)
    print(f"Windows (k={k_val}, seq={seq_size}): train={len(tr_ds):,} val={len(vl_ds):,} test={len(te_ds):,}")
    meta = {
        "k_raw": k_val,
        "horizons": horizons,
        "seq_size": seq_size,
        "symbols": symbols,
        "n_windows": {"train": len(tr_ds), "val": len(vl_ds), "test": len(te_ds)},
        "gate_train_mean": [float(v) for v in g_mean.tolist()],
        "gate_train_std": [float(v) for v in g_std_safe.tolist()],
    }
    return tr_dl, vl_dl, te_dl, meta


# ── Models (40-feature pure LOB) ──────────────────────────────────────────────
class Backbone40(nn.Module):
    """DeepLOB backbone for 40 raw LOB features (conv3 kernel=(1,10) -> (B, 82, 6*conv))."""

    def __init__(self, conv: int = 32):
        super().__init__()
        inc = conv * 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, conv, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(conv, conv, (1, 2), stride=(1, 2)), nn.Tanh(), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.Tanh(), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.Tanh(), nn.BatchNorm2d(conv),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(conv, conv, (1, 10)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            nn.Conv2d(inc, inc, (3, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            nn.Conv2d(inc, inc, (5, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )
        self.b3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return x.squeeze(-1).permute(0, 2, 1)  # (B, 82, 6*conv)


class DeepLOB40(nn.Module):
    def __init__(self, filters: int = 32):
        super().__init__()
        self.backbone = Backbone40(conv=filters)
        self.lstm = nn.LSTM(filters * 6, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, N_CLASSES)

    def forward(self, x: torch.Tensor, gate_in: torch.Tensor = None) -> torch.Tensor:
        h = self.backbone(x.unsqueeze(1))
        h, _ = self.lstm(h)
        return self.fc(h[:, -1])


class VGLOB40(nn.Module):
    def __init__(self, filters: int = 32):
        super().__init__()
        self.backbone = Backbone40(conv=filters)
        d = filters * 6
        self.gate_fc = nn.Linear(2, d * 2)
        self.lstm = nn.LSTM(d, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, N_CLASSES)

    def forward(self, x: torch.Tensor, gate_in: torch.Tensor) -> torch.Tensor:
        gate = self.gate_fc(gate_in)
        d = gate.shape[1] // 2
        gamma = 1.0 + gate[:, :d]
        beta = gate[:, d:]
        h = self.backbone(x.unsqueeze(1))
        h = h * gamma.unsqueeze(1) + beta.unsqueeze(1)
        h, _ = self.lstm(h)
        return self.fc(h[:, -1])


class SparseAttention(nn.Module):
    """Multi-head sparse self-attention with exact index scatter top-k masking."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, top_k: int = 20):
        super().__init__()
        self.n_heads = n_heads
        self.top_k = top_k
        self.d_head = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.n_heads, self.d_head
        Q = self.q(x).view(B, N, H, Dh).transpose(1, 2)
        K = self.k(x).view(B, N, H, Dh).transpose(1, 2)
        V = self.v(x).view(B, N, H, Dh).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / (Dh ** 0.5)
        k = min(self.top_k, N)
        _, topk_idx = scores.topk(k, dim=-1)
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, topk_idx, True)
        scores = scores.masked_fill(~keep, float("-inf"))
        attn = torch.nan_to_num(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, N, D)
        return self.norm(self.out(out) + x)


class SAL40(nn.Module):
    def __init__(self, filters: int = 32, n_heads: int = 4, n_layers: int = 2, top_k: int = 20):
        super().__init__()
        d = filters * 6
        assert d % n_heads == 0, f"n_heads={n_heads} must divide d_model={d}"
        assert top_k >= 1, "top_k must be >= 1"
        self.backbone = Backbone40(conv=filters)
        self.attns = nn.ModuleList([SparseAttention(d, n_heads=n_heads, top_k=top_k) for _ in range(n_layers)])
        self.lstm = nn.LSTM(d, 64, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(64, N_CLASSES)

    def forward(self, x: torch.Tensor, gate_in: torch.Tensor = None) -> torch.Tensor:
        h = self.backbone(x.unsqueeze(1))
        for attn in self.attns:
            h = attn(h)
        h, _ = self.lstm(h)
        return self.fc(self.drop(h[:, -1]))


class BiN(nn.Module):
    """Autograd-safe Bi-directional Normalization over feature and time axes."""

    def __init__(self, d_feat: int, d_time: int):
        super().__init__()
        self.d_feat, self.d_time = d_feat, d_time
        self.B1 = nn.Parameter(torch.zeros(d_time, 1))
        self.l1 = nn.Parameter(torch.empty(d_time, 1))
        nn.init.xavier_normal_(self.l1)
        self.B2 = nn.Parameter(torch.zeros(d_feat, 1))
        self.l2 = nn.Parameter(torch.empty(d_feat, 1))
        nn.init.xavier_normal_(self.l2)
        self.y1 = nn.Parameter(torch.tensor([0.5]))
        self.y2 = nn.Parameter(torch.tensor([0.5]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, d_feat, d_time)
        if self.y1[0] < 0:
            nn.init.constant_(self.y1, 0.01)
        if self.y2[0] < 0:
            nn.init.constant_(self.y2, 0.01)
        dev = x.device
        T2 = torch.ones(self.d_time, 1, device=dev)
        x2 = x.mean(2, keepdim=True)
        std2 = x.std(2, keepdim=True)
        std2 = torch.where(std2 < 1e-4, torch.ones_like(std2), std2)
        X2 = (self.l2 @ T2.T) * ((x - x2 @ T2.T) / (std2 @ T2.T)) + (self.B2 @ T2.T)
        T1 = torch.ones(self.d_feat, 1, device=dev)
        X1 = (T1 @ self.l1.T) * ((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)) + (T1 @ self.B1.T)
        return self.y1 * X1 + self.y2 * X2


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.p2v = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.v2p = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_p = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)

    def forward(self, p: torch.Tensor, v: torch.Tensor):
        p_out, _ = self.p2v(query=p, key=v, value=v, need_weights=False)
        v_out, _ = self.v2p(query=v, key=p, value=p, need_weights=False)
        return self.norm_p(p_out + p), self.norm_v(v_out + v)


class MLP(nn.Module):
    def __init__(self, s: int, h: int, f: int):
        super().__init__()
        self.fc = nn.Linear(s, h)
        self.fc2 = nn.Linear(h, f)
        self.ln = nn.LayerNorm(f)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.fc(x))
        x = self.fc2(x)
        if x.shape[-1] == res.shape[-1]:
            x = x + res
        return self.act(self.ln(x))


class TransformerLayer(nn.Module):
    def __init__(self, hd: int, nh: int, fd: int):
        super().__init__()
        self.norm = nn.LayerNorm(hd)
        self.q = nn.Linear(hd, hd * nh)
        self.k = nn.Linear(hd, hd * nh)
        self.v = nn.Linear(hd, hd * nh)
        self.attn = nn.MultiheadAttention(hd * nh, nh, batch_first=True)
        self.w0 = nn.Linear(hd * nh, hd)
        self.mlp = MLP(hd, hd * 4, fd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        q, k, v = self.q(x), self.k(x), self.v(x)
        x, _ = self.attn(q, k, v, need_weights=False)
        x = self.w0(x) + res
        x = self.norm(x)
        x = self.mlp(x)
        if x.shape[-1] == res.shape[-1]:
            x = x + res
        return x


class PVSLOB40(nn.Module):
    """2-stream (price, volume) BiN + concatenation + alternating temporal/feature Transformer."""

    def __init__(self, hidden_dim: int = 40, num_layers: int = 2, seq_size: int = 100, num_heads: int = 4):
        super().__init__()
        assert hidden_dim % 4 == 0 and seq_size % 4 == 0, "hidden_dim and seq_size must be divisible by 4"
        self.bin_price = BiN(20, seq_size)
        self.bin_volume = BiN(20, seq_size)
        self.emb_layer = nn.Linear(40, hidden_dim)
        self.pos_enc = nn.Parameter(torch.randn(1, seq_size, hidden_dim))
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i < num_layers - 1:
                self.layers += [
                    TransformerLayer(hidden_dim, num_heads, hidden_dim),
                    TransformerLayer(seq_size, num_heads, seq_size),
                ]
            else:
                self.layers += [
                    TransformerLayer(hidden_dim, num_heads, hidden_dim // 4),
                    TransformerLayer(seq_size, num_heads, seq_size // 4),
                ]
        td = (hidden_dim // 4) * (seq_size // 4)
        self.final_layers = nn.ModuleList()
        while td > 128:
            self.final_layers += [nn.Linear(td, td // 4), nn.GELU()]
            td //= 4
        self.final_layers.append(nn.Linear(td, N_CLASSES))
        self.register_buffer("pi", torch.tensor(PRICE_IDX))
        self.register_buffer("vi", torch.tensor(VOL_IDX))

    def forward(self, x: torch.Tensor, gate_in: torch.Tensor = None) -> torch.Tensor:
        xT = x.permute(0, 2, 1)  # (B, 40, T)
        p = self.bin_price(xT[:, self.pi, :])
        v = self.bin_volume(xT[:, self.vi, :])
        fused = torch.cat([p, v], dim=1).permute(0, 2, 1)  # (B, T, 40)
        x = self.emb_layer(fused) + self.pos_enc
        for layer in self.layers:
            x = layer(x)
            x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], -1)
        for layer in self.final_layers:
            x = layer(x)
        return x


class PVSLOBCA40(nn.Module):
    """2-stream (price, volume) BiN + bidirectional cross-attention + alternating Transformer."""

    def __init__(self, hidden_dim: int = 40, num_layers: int = 2, seq_size: int = 100, num_heads: int = 4):
        super().__init__()
        assert hidden_dim % 4 == 0 and seq_size % 4 == 0, "hidden_dim and seq_size must be divisible by 4"
        half_dim = hidden_dim // 2
        assert half_dim % num_heads == 0, f"half_dim={half_dim} must be divisible by num_heads={num_heads}"
        self.bin_price = BiN(20, seq_size)
        self.bin_volume = BiN(20, seq_size)
        self.proj_price = nn.Linear(20, half_dim)
        self.proj_volume = nn.Linear(20, half_dim)
        self.cross_attn = CrossAttentionFusion(half_dim, num_heads=num_heads)
        self.emb_layer = nn.Linear(hidden_dim, hidden_dim)
        self.pos_enc = nn.Parameter(torch.randn(1, seq_size, hidden_dim))
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i < num_layers - 1:
                self.layers += [
                    TransformerLayer(hidden_dim, num_heads, hidden_dim),
                    TransformerLayer(seq_size, num_heads, seq_size),
                ]
            else:
                self.layers += [
                    TransformerLayer(hidden_dim, num_heads, hidden_dim // 4),
                    TransformerLayer(seq_size, num_heads, seq_size // 4),
                ]
        td = (hidden_dim // 4) * (seq_size // 4)
        self.final_layers = nn.ModuleList()
        while td > 128:
            self.final_layers += [nn.Linear(td, td // 4), nn.GELU()]
            td //= 4
        self.final_layers.append(nn.Linear(td, N_CLASSES))
        self.register_buffer("pi", torch.tensor(PRICE_IDX))
        self.register_buffer("vi", torch.tensor(VOL_IDX))

    def forward(self, x: torch.Tensor, gate_in: torch.Tensor = None) -> torch.Tensor:
        xT = x.permute(0, 2, 1)  # (B, 40, T)
        p = self.proj_price(self.bin_price(xT[:, self.pi, :]).permute(0, 2, 1))
        v = self.proj_volume(self.bin_volume(xT[:, self.vi, :]).permute(0, 2, 1))
        p, v = self.cross_attn(p, v)
        fused = torch.cat([p, v], dim=-1)
        x = self.emb_layer(fused) + self.pos_enc
        for layer in self.layers:
            x = layer(x)
            x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], -1)
        for layer in self.final_layers:
            x = layer(x)
        return x


def build_model(args, seq_size: int) -> nn.Module:
    if args.model == "deeplob":
        return DeepLOB40(filters=args.filters)
    if args.model == "vglob":
        return VGLOB40(filters=args.filters)
    if args.model == "sal":
        return SAL40(filters=args.filters, n_heads=args.n_heads, n_layers=args.n_layers, top_k=args.top_k)
    if args.model == "pvslob":
        return PVSLOB40(hidden_dim=args.hidden_dim, num_layers=args.n_layers, seq_size=seq_size, num_heads=args.n_heads)
    if args.model == "pvslob_ca":
        return PVSLOBCA40(hidden_dim=args.hidden_dim, num_layers=args.n_layers, seq_size=seq_size, num_heads=args.n_heads)
    raise ValueError(f"Unknown model: {args.model}")


# ── Evaluation, Plotting & Training ───────────────────────────────────────────
def evaluate(model, loader, criterion, device, symbols=None, ema=None, max_steps: int = 0):
    model.eval()
    total_loss, total_n = 0.0, 0
    preds, targets, sym_ids = [], [], []
    ctx = ema.average_parameters() if ema is not None else torch.no_grad()
    with ctx:
        with torch.no_grad():
            for step, (x, g, y, s_id) in enumerate(loader, 1):
                x, g, y = x.to(device), g.to(device), y.to(device)
                logits = model(x, g)
                bs = y.size(0)
                total_loss += criterion(logits, y).item() * bs
                total_n += bs
                preds.extend(logits.argmax(1).cpu().tolist())
                targets.extend(y.cpu().tolist())
                sym_ids.extend(s_id.cpu().tolist())
                if max_steps > 0 and step >= max_steps:
                    break

    metrics = {
        "loss": float(total_loss / total_n),
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "report": classification_report(
            targets, preds, labels=[0, 1, 2], target_names=CLASS_NAMES,
            digits=4, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(targets, preds, labels=[0, 1, 2]).tolist(),
    }
    if symbols is not None:
        preds_arr = np.asarray(preds)
        targs_arr = np.asarray(targets)
        syms_arr = np.asarray(sym_ids)
        per_stock = {}
        for si, sym in enumerate(symbols):
            m = syms_arr == si
            if not m.any():
                continue
            per_stock[sym] = {
                "n": int(m.sum()),
                "accuracy": float(accuracy_score(targs_arr[m], preds_arr[m])),
                "macro_f1": float(f1_score(targs_arr[m], preds_arr[m], average="macro", zero_division=0)),
            }
        metrics["per_stock"] = per_stock
    return metrics


def save_plots(history, test_metrics, prefix: str, title_tag: str):
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(eps, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(eps, [h["val_loss"] for h in history], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"Loss ({title_tag})"); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(eps, [h["val_f1"] for h in history], label="Val macro-F1", color="orange")
    plt.xlabel("Epoch"); plt.ylabel("Macro F1"); plt.title("Val F1"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(prefix + "_loss_curve.png", dpi=150); plt.close()

    f1s = [test_metrics["report"][c]["f1-score"] for c in CLASS_NAMES]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, f1s, color=["#2ecc71", "#3498db", "#e74c3c"])
    for b, v in zip(bars, f1s):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
    plt.ylim(0, 1.05); plt.ylabel("F1"); plt.title(f"Per-class F1 ({title_tag})"); plt.grid(axis="y")
    plt.tight_layout(); plt.savefig(prefix + "_f1_bar.png", dpi=150); plt.close()

    cm = np.array(test_metrics["confusion_matrix"])
    plt.figure(figsize=(5, 4)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11)
    plt.xticks([0, 1, 2], CLASS_NAMES); plt.yticks([0, 1, 2], CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion ({title_tag})")
    plt.tight_layout(); plt.savefig(prefix + "_confusion.png", dpi=150); plt.close()


def train(model, tr_dl, vl_dl, te_dl, args, device, data_meta, prefix: str, use_ema: bool):
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=1e-4)
    sched = None
    if args.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    ema = ExponentialMovingAverage(model.parameters(), decay=0.999) if use_ema else None

    best_f1, best_state, best_ep, history = -1.0, None, -1, []
    patience_ctr = 0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*70}\nA-Share 40F | {args.model.upper()} | k={data_meta['k_raw']} (idx={args.k_index}) | "
          f"lr={args.lr} | bs={args.batch_size} | sched={args.scheduler} | ema={use_ema} | "
          f"patience={args.patience} | params={n_params:,}\n{'='*70}")

    for ep in range(1, args.epochs + 1):
        t0 = datetime.now()
        model.train()
        tl = tc = tn = 0
        _lr = opt.param_groups[0]["lr"]
        for step, (x, g, y, _) in enumerate(tr_dl, 1):
            x, g, y = x.to(device), g.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, g)
            loss = crit(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update()
            bs = y.size(0)
            tl += loss.item() * bs
            tn += bs
            tc += (logits.argmax(1) == y).sum().item()
            if args.max_train_steps > 0 and step >= args.max_train_steps:
                break
        if sched is not None:
            sched.step()

        vm = evaluate(model, vl_dl, crit, device, symbols=None, ema=ema, max_steps=args.max_eval_steps)
        is_best = vm["macro_f1"] > best_f1
        if is_best:
            best_f1 = vm["macro_f1"]
            best_ep = ep
            if ema is not None:
                with ema.average_parameters():
                    best_state = copy.deepcopy(model.state_dict())
            else:
                best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, prefix + "_best.pt")
            patience_ctr = 0
        else:
            patience_ctr += 1

        history.append({
            "epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn,
            "val_loss": vm["loss"], "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], "lr": _lr,
        })
        print(f"Ep {ep:03d} | loss={tl/tn:.4f} acc={tc/tn:.4f} | val_loss={vm['loss']:.4f} "
              f"val_acc={vm['accuracy']:.4f} val_f1={vm['macro_f1']:.4f} lr={_lr:.2e} "
              f"{'*' if is_best else f'(p={patience_ctr})'} | {datetime.now()-t0}", flush=True)
        if patience_ctr >= args.patience:
            print(f"Early stopping at ep {ep} (best ep {best_ep}, val_f1={best_f1:.4f})", flush=True)
            break

    # best_state already holds the best-epoch EMA weights when use_ema=True
    model.load_state_dict(best_state)
    tm = evaluate(model, te_dl, crit, device, symbols=data_meta["symbols"], ema=None, max_steps=args.max_eval_steps)
    print(f"\nBEST ep={best_ep} val_f1={best_f1:.4f} | TEST acc={tm['accuracy']:.4f} F1={tm['macro_f1']:.4f}")
    if "per_stock" in tm:
        for sym, sm in tm["per_stock"].items():
            print(f"  {sym}: n={sm['n']:,} acc={sm['accuracy']:.4f} macro_f1={sm['macro_f1']:.4f}")
    return history, best_ep, best_f1, tm, n_params


def main():
    parser = argparse.ArgumentParser(description="Train 40-feature Beyond-DeepLOB models on A-share L2 data")
    parser.add_argument("--data", default="data/ashare_5stocks_20d_40f.npz")
    parser.add_argument("--model", required=True, choices=["deeplob", "vglob", "sal", "pvslob", "pvslob_ca"])
    parser.add_argument("--k-index", type=int, default=1, help="Index into horizons stored in .npz (default 1 -> k=10)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--scheduler", choices=["auto", "cosine", "none"], default="auto")
    parser.add_argument("--matched-recipe", action="store_true",
                        help="Use uniform recipe (lr=5e-4, bs=64, cosine, patience=20) unless overridden")
    parser.add_argument("--filters", type=int, default=32, choices=[16, 32])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=40)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--drop-last", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--max-train-steps", type=int, default=0, help="Cap batches per train epoch (0 = full)")
    parser.add_argument("--max-eval-steps", type=int, default=0, help="Cap batches per eval pass (0 = full)")
    args = parser.parse_args()

    defaults = MODEL_DEFAULTS[args.model]
    if args.matched_recipe:
        if args.lr is None: args.lr = 5e-4
        if args.batch_size is None: args.batch_size = 64
        if args.patience is None: args.patience = 20
        if args.scheduler == "auto": args.scheduler = "cosine"
        if args.drop_last == "auto": args.drop_last = "false"
    else:
        if args.lr is None: args.lr = defaults["lr"]
        if args.batch_size is None: args.batch_size = defaults["batch_size"]
        if args.patience is None: args.patience = defaults["patience"]
        if args.scheduler == "auto": args.scheduler = defaults["scheduler"]
        if args.drop_last == "auto": args.drop_last = "true" if defaults["drop_last"] else "false"
    drop_last = args.drop_last == "true"

    use_ema = (args.model == "pvslob_ca") and HAS_EMA and (not args.no_ema)
    if args.model == "pvslob_ca" and not args.no_ema and not HAS_EMA:
        print("WARNING: torch-ema not installed; proceeding without EMA.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_dl, vl_dl, te_dl, data_meta = make_loaders(args.data, args.k_index, args.batch_size, args.seed, drop_last)

    if args.out is None:
        args.out = f"results_ashare/{args.model}_k{data_meta['k_raw']}_seed{args.seed}.json"
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    prefix = args.out[:-5] if args.out.endswith(".json") else args.out

    model = build_model(args, seq_size=data_meta["seq_size"]).to(device)
    history, best_ep, best_f1, tm, n_params = train(
        model, tr_dl, vl_dl, te_dl, args, device, data_meta, prefix, use_ema=use_ema
    )

    results = {
        "model": f"{args.model.upper()}40",
        "dataset": args.data,
        "symbols": data_meta["symbols"],
        "n_feats": N_FEATS,
        "k_index": args.k_index,
        "k_raw": data_meta["k_raw"],
        "n_params": n_params,
        "use_ema": use_ema,
        "gate_train_mean": data_meta["gate_train_mean"] if args.model == "vglob" else None,
        "gate_train_std": data_meta["gate_train_std"] if args.model == "vglob" else None,
        "n_windows": data_meta["n_windows"],
        "hyperparams": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "scheduler": args.scheduler, "patience": args.patience, "drop_last": drop_last,
            "matched_recipe": args.matched_recipe, "seed": args.seed,
            "seq_size": data_meta["seq_size"], "filters": args.filters,
            "top_k": args.top_k, "n_heads": args.n_heads, "n_layers": args.n_layers,
            "hidden_dim": args.hidden_dim,
            "max_train_steps": args.max_train_steps, "max_eval_steps": args.max_eval_steps,
        },
        "best_epoch": best_ep,
        "best_val_f1": best_f1,
        "test": tm,
        "history": history,
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    save_plots(history, tm, prefix, f"{args.model.upper()}40 k={data_meta['k_raw']}")
    print(f"Saved -> {args.out} | {prefix}_best.pt | macro-F1={tm['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
