"""Rate-matched convolutional codes for the looped audio watermark (CRC run follow-up).

PR #57 (``wm_crc.py``) showed that an 8-bit CRC beats a metric threshold for
false-lock rejection, but that it costs 0.14 of oracle-timing message success
over the air at 8 s (0.855 -> 0.712). The link layer it inherited from PR #33
is a rate-1/2, K=7 convolutional code whose 2 (k + 6) codeword bits are
*cyclically repeated* to fill the 4 x 32 = 128 payload slots of a cycle. With 16
info + 8 CRC bits that is 60 codeword bits repeated 2.13x: some bits get three
copies and some get two, and repetition adds energy but no distance structure.

This module replaces the repetition with codes whose mother codeword already
(nearly) fills the 128 slots:

* :class:`RMConvCode`: any rate-1/R, memory-m, zero-tailed feed-forward code.
  ``R (k + m) <= n`` slots: the remainder is filled by cyclic repetition (as before).
  ``R (k + m) > n``: the mother codeword is punctured to ``n`` bits with an
  evenly spread pattern (punctured bits enter the decoder as LLR 0).
  It is a drop-in for :class:`wm_coding.ConvCode` (same ``idx`` / ``prev`` /
  ``in_bit`` trellis tables, ``out_prev`` now has R output bits).
* :func:`viterbi_metric` and :func:`list_viterbi`: generalisations of
  ``wm_sync.viterbi_metric`` and ``wm_crc.list_viterbi`` to R outputs per step
  (identical results for R = 2).
* :class:`RMLayout`: ``wm_crc.CRCLayout`` with the code chosen by name from
  :data:`SCHEMES`.
* :func:`install`: points ``wm_crc``'s timing search at the generalised list
  Viterbi, so ``wm_crc.candidates`` / ``decide`` run unchanged on any scheme.

Generator polynomials (octal, MSB = current input) are the maximum-free-distance
codes from the standard tables (Proakis, *Digital Communications*, tables 8.2-1..3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import audio_watermark as aw
import wm_coding as wc
import wm_crc as wcr

# name -> (memory m, generator polynomials, published free distance)
SCHEMES: dict[str, tuple[int, tuple[int, ...], int]] = {
    "k7r2": (6, (0o133, 0o171), 10),                    # PR #33 / #45 / #57 baseline (NASA)
    "k7r3": (6, (0o133, 0o145, 0o175), 15),
    "k7r4": (6, (0o117, 0o127, 0o155, 0o171), 20),
    "k9r3": (8, (0o557, 0o663, 0o711), 18),
    "k9r4": (8, (0o463, 0o535, 0o733, 0o745), 24),
}


def _parity(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    out = np.zeros_like(x)
    while x.any():
        out ^= x & 1
        x >>= 1
    return out


class RMConvCode(wc.Code):
    """Rate-1/R, memory-``mem``, zero-tailed convolutional code fitted to ``n`` slots.

    Register convention as :class:`wm_coding.ConvCode`: ``reg = (u << mem) | s``
    where state ``s`` holds the previous ``mem`` inputs, so the polynomial MSB taps
    the current input. ``fill`` is ``"repeat"`` (cyclic repetition, n >= n_code) or
    ``"puncture"`` (n < n_code), chosen automatically.
    """

    name = "rmconv"

    def __init__(self, k_msg: int, n: int, polys: tuple[int, ...], mem: int):
        super().__init__(k_msg, n)
        self.polys, self.mem, self.R = tuple(polys), mem, len(polys)
        self.n_state = 1 << mem
        self.n_code = self.R * (k_msg + mem)
        if n >= self.n_code:
            self.fill = "repeat"
            self.idx = np.arange(n) % self.n_code                       # slot -> codeword bit
        else:
            self.fill = "puncture"
            self.idx = np.floor(np.arange(n) * self.n_code / n).astype(np.int64)   # kept bits, spread evenly
        s = np.arange(self.n_state)[:, None]
        u = np.arange(2)[None, :]
        regs = (u << mem) | s                                            # (n_state, 2)
        self.out = np.stack([_parity(regs & p) for p in self.polys], -1)  # (n_state, 2, R)
        self.nxt = regs >> 1
        ns = np.arange(self.n_state)
        self.in_bit = ns >> (mem - 1)
        self.prev = np.stack([((ns << 1) & (self.n_state - 1)) | j for j in range(2)], axis=1)
        self.out_prev = self.out[self.prev, self.in_bit[:, None]]       # (n_state, 2, R)

    @property
    def copies(self) -> np.ndarray:
        """How many slots carry each mother-codeword bit (0 = punctured)."""
        return np.bincount(self.idx, minlength=self.n_code)

    def encode(self, m: np.ndarray) -> np.ndarray:
        B = m.shape[0]
        u = np.concatenate([m, np.zeros((B, self.mem), dtype=m.dtype)], axis=1)
        state = np.zeros(B, dtype=np.int64)
        cw = np.empty((B, self.n_code), dtype=np.int64)
        for t in range(u.shape[1]):
            ut = u[:, t].astype(np.int64)
            cw[:, self.R * t:self.R * (t + 1)] = self.out[state, ut]
            state = self.nxt[state, ut]
        return cw[:, self.idx]

    def _combine(self, llr: np.ndarray, soft: bool = True) -> np.ndarray:
        x = llr if soft else np.sign(llr)
        acc = np.zeros((llr.shape[0], self.n_code))
        np.add.at(acc.T, self.idx, x.T)
        return acc if soft else np.sign(acc)

    def decode(self, llr: np.ndarray, soft: bool = True) -> np.ndarray:
        return viterbi_metric(self, llr if soft else np.sign(llr))[0]


def make_code(scheme: str, k_msg: int, n: int) -> wc.Code:
    mem, polys, _ = SCHEMES[scheme]
    return RMConvCode(k_msg, n, polys, mem)


def _branch(code, L: np.ndarray, t: int) -> np.ndarray:
    """Branch metrics (B, n_state, 2 predecessors) at trellis step ``t``."""
    bip = 2 * code.out_prev - 1                                          # (S, 2, R)
    R = bip.shape[-1]
    seg = L[:, R * t:R * (t + 1)]                                        # (B, R)
    return np.einsum("br,spr->bsp", seg, bip)


def viterbi_metric(code, llr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Soft Viterbi over slot LLRs (B, n) -> (messages (B, k_msg), best zero-tailed path metric (B,))."""
    L = code._combine(llr, True)
    B, T = L.shape[0], code.k_msg + code.mem
    metric = np.full((B, code.n_state), -1e12)
    metric[:, 0] = 0.0
    back = np.zeros((B, T, code.n_state), dtype=np.int8)
    for t in range(T):
        cand = metric[:, code.prev] + _branch(code, L, t)
        metric = cand.max(2)
        back[:, t] = cand.argmax(2)
    state = np.zeros(B, dtype=np.int64)
    bits = np.zeros((B, T), dtype=np.int64)
    rows = np.arange(B)
    for t in range(T - 1, -1, -1):
        bits[:, t] = code.in_bit[state]
        state = code.prev[state, back[rows, t, state].astype(np.int64)]
    return bits[:, :code.k_msg], metric[:, 0]


def list_viterbi(code, L_comb: np.ndarray, n_list: int) -> tuple[np.ndarray, np.ndarray]:
    """Parallel list Viterbi over combined codeword LLRs (B, n_code), any rate 1/R.

    Same contract as ``wm_crc.list_viterbi``: the ``n_list`` best zero-tailed paths,
    messages (B, n_list, k_msg) and metrics (B, n_list), best first.
    """
    B, T, S, Lst = L_comb.shape[0], code.k_msg + code.mem, code.n_state, n_list
    metric = np.full((B, S, Lst), -1e12)
    metric[:, 0, 0] = 0.0
    back = np.zeros((B, T, S, Lst), dtype=np.int16)
    for t in range(T):
        bm = _branch(code, L_comb, t)
        cand = (metric[:, code.prev, :] + bm[..., None]).reshape(B, S, 2 * Lst)
        if Lst == 1:
            idx = cand.argmax(2)[..., None]
        else:
            idx = np.argsort(-cand, axis=2, kind="stable")[:, :, :Lst]
        metric = np.take_along_axis(cand, idx, 2)
        back[:, t] = idx
    fin = metric[:, 0, :]
    rows = np.arange(B)[:, None]
    state = np.zeros((B, Lst), dtype=np.int64)
    rank = np.tile(np.arange(Lst), (B, 1))
    bits = np.zeros((B, Lst, T), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        bits[:, :, t] = code.in_bit[state]
        i = back[rows, t, state, rank].astype(np.int64)
        state = code.prev[state, i // Lst]
        rank = i % Lst
    return bits[:, :, :code.k_msg], fin


@dataclass
class RMLayout(wcr.CRCLayout):
    """``wm_crc.CRCLayout`` (16 info + r CRC bits, no pilots) with a named code scheme."""

    scheme: str = "k7r2"

    def __post_init__(self):
        super().__post_init__()
        self.code = make_code(self.scheme, self.k_msg, self.n_data)

    @property
    def name(self) -> str:
        return f"{self.scheme}/crc{self.r}"

    def decode(self, data_llr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return viterbi_metric(self.code, self.il.gather(data_llr))


def install() -> None:
    """Make ``wm_crc.candidates`` use the any-rate list Viterbi (exact for the old rate-1/2 code too)."""
    wcr.list_viterbi = list_viterbi


# --------------------------------------------------------------------------
# Code-only diagnostics
# --------------------------------------------------------------------------

def free_distance(code: RMConvCode, max_len: int = 40) -> int:
    """Free distance of the mother code by a minimum-weight trellis search (paths leaving and re-entering 0)."""
    INF = 10 ** 9
    w = code.out.sum(-1)                                                 # (S, 2) output weights
    d = np.full(code.n_state, INF)
    d[code.nxt[0, 1]] = w[0, 1]                                          # leave state 0 with a 1
    best = INF
    for _ in range(max_len):
        nd = np.full(code.n_state, INF)
        for u in range(2):
            np.minimum.at(nd, code.nxt[:, u], d + w[:, u])
        best = min(best, nd[0])
        nd[0] = INF
        d = nd
    return int(best)


@dataclass
class SchemeInfo:
    scheme: str
    r: int
    rate_mother: str
    n_code: int
    fill: str
    copies_min: int
    copies_max: int
    dfree_mother: int
    dfree_effective_lb: int       # dfree x min copies (a lower bound on the repeated code's distance)
    states: int
    extra: dict = field(default_factory=dict)


def scheme_info(scheme: str, r: int, k_info: int = 16, n: int = 4 * aw.K) -> SchemeInfo:
    c = make_code(scheme, k_info + r, n)
    cp = c.copies
    df = free_distance(c)
    return SchemeInfo(scheme, r, f"1/{c.R}", c.n_code, c.fill, int(cp.min()), int(cp.max()),
                      df, df * int(cp.min()), c.n_state)


def awgn_success(scheme: str, r: int, ebn0_db: np.ndarray, n_msg: int = 2000, k_info: int = 16,
                 n: int = 4 * aw.K, seed: int = 0) -> np.ndarray:
    """Message success of a scheme on a BI-AWGN channel at given per-slot SNR (Es/N0, dB), oracle timing.

    A quick sanity model of the watermark slot channel; ``ebn0_db`` here is the
    per-*slot* Es/N0, so all schemes spend the same energy per cycle.
    """
    rng = np.random.default_rng(seed)
    lay_code = make_code(scheme, k_info + r, n)
    out = []
    for snr in ebn0_db:
        m = rng.integers(0, 2, (n_msg, k_info + r))
        cw = lay_code.encode(m)
        es = 10 ** (snr / 10)
        y = (2 * cw - 1) * np.sqrt(es) + rng.normal(0, np.sqrt(0.5), cw.shape)
        llr = 4 * np.sqrt(es) * y
        hat, _ = viterbi_metric(lay_code, llr)
        out.append(float((hat == m).all(1).mean()))
    return np.array(out)


# --------------------------------------------------------------------------
# Replaying measured slot evidence (oracle timing) under any code
# --------------------------------------------------------------------------

def oracle_evidence(lay, dec, cal, feats, truth, cyc_bits: np.ndarray) -> np.ndarray:
    """Per-slot evidence ``LLR * (2 b - 1)`` (B, P*K) at the true timing and phase, partial chunks included.

    ``cyc_bits`` (B, P, K) are the slot bits of one cycle that were embedded.
    Positive = the receiver leans towards the transmitted bit. Under the
    binary-input symmetric assumption this evidence can be re-mapped onto any
    codeword (as ``wm_coding.simulate_messages`` does), which isolates the code
    from the physical layer: every scheme sees exactly the same slot reliabilities.
    """
    import wm_sync as ws
    B = feats.shape[0]
    llr, j, ok = wcr._hyp_llrs(lay, dec, cal, feats, truth.f0, True)
    acc = ws.assemble(lay, llr, j, ok, truth.phase.astype(np.int64))
    return (acc * (2 * cyc_bits - 1)).reshape(B, -1)


def replay_success(ev: np.ndarray, scheme: str, r: int, n_draws: int = 4, k_info: int = 16,
                   seed: int = 0) -> float:
    """Message success (best-metric Viterbi output, no rejection) of a scheme on measured evidence ``ev`` (B, 128).

    Each recording's evidence is reused ``n_draws`` times with fresh random messages
    and a fresh random interleaver (so the result is not tied to one bit-to-slot map).
    """
    rng = np.random.default_rng(seed)
    code = make_code(scheme, k_info + r, ev.shape[1])
    ok = []
    for d in range(n_draws):
        il = wc.Interleaver.make(ev.shape[1], "random", seed=seed * 100 + d)
        m = rng.integers(0, 2, (ev.shape[0], k_info + r))
        cw = il.spread(code.encode(m))
        hat, _ = viterbi_metric(code, il.gather((2 * cw - 1) * ev))
        ok.append((hat == m).all(1))
    return float(np.mean(ok))
