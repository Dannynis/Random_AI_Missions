# A1: over-the-air audio watermarking vs AudioSeal and WavMark (positive)

**2026-11-24** · code `experiments/a1_ota_watermark` · results `results/a1_ota_watermark/` · trained on one 48 GB GPU

## Question
Can a watermark survive being played through a loudspeaker and re-recorded by a microphone — the "over-the-air"
channel — and still let a receiver read a 16-bit message, where the published neural watermarks AudioSeal and WavMark
fail? Origin: Random-Ideas PRs #19, #33, #45, #57, which took *simulated* over-the-air message success from 0.025 to
~0.8 on small models and 2-3 seeds. This scales it to a full-size system on real speech and music, adds matched-audibility
baselines, a real loudspeaker/microphone recording, a stress set of unseen channels, and 5 seeds.

## System
A learned physical layer — a ~1 M-parameter encoder and ~2 M-parameter decoder — embeds a mark shaped by the host
audio, trained on 15 h LibriSpeech speech + 8.8 h Free Music Archive music through a **differentiable simulated channel**
(image-source room impulse responses with disjoint test rooms, loudspeaker/microphone colouring, real background
noise, resampling / clock drift, MP3). The link layer from the origin project is reused unchanged: a convolutional code
with soft-Viterbi decoding, CRC-8, and a blind joint timing/phase search so the receiver needs no synchronisation side
information. Message success is counted at a **<= 1 % false-alarm** operating point with per-source two-fold
thresholds, so a method cannot buy success by raising its false-alarm rate.

Baselines: the public **AudioSeal** (16-bit) and **WavMark** checkpoints, at **matched audibility** (PESQ 4.0 and
4.3) and at native strength. AudioSeal is given a timing grid search (its decoder needs 320-sample grid alignment,
although its detector is shift-tolerant); WavMark's own pattern search is already shift-robust.

## Pass / fail (stated before the run)
**Pass:** at PESQ 4.0 and 4.3, ours beats both AudioSeal and WavMark on `ota` and `ota_mp3` message success at
<= 1 % false alarm by at least 0.10 absolute, averaged over 5 seeds, with the seed spread not overlapping.

## Result — simulated channel, 5 seeds (16-bit message success at <= 1 % false alarm)

| method | audibility | clean | mp3 64k | opus 32k | reverb | ota | ota+mp3 |
|---|---|---|---|---|---|---|---|
| **ours** | PESQ 4.0 | 1.000 | 1.000 | 1.000 | 1.000 | **0.997 ± 0.001** | **0.995 ± 0.003** |
| AudioSeal | PESQ 4.0 | 0.697 | 0.693 | 0.719 | 0.048 | 0.037 ± 0.004 | 0.037 ± 0.003 |
| WavMark | PESQ 4.0 | 1.000 | 0.996 | 0.982 | 0.600 | 0.330 ± 0.018 | 0.223 ± 0.021 |
| **ours** | PESQ 4.3 | 1.000 | 1.000 | 1.000 | 0.998 | **0.983 ± 0.005** | **0.977 ± 0.010** |
| AudioSeal | PESQ 4.3 | 0.634 | 0.697 | 0.708 | 0.054 | 0.051 ± 0.005 | 0.037 ± 0.010 |
| WavMark | PESQ 4.3 | 1.000 | 0.967 | 0.889 | 0.347 | 0.126 ± 0.018 | 0.077 ± 0.015 |

**Verdict: pass, decisively.** On both over-the-air channels at both audibility levels, ours clears the nearest
baseline by 0.65-0.90 absolute with non-overlapping seed spreads (criterion was 0.10). WavMark degrades gracefully
through the room (0.33 / 0.13 at `ota`); AudioSeal's message decoder collapses to chance over the air even with the
grid search, though its *detector* still fires (it knows a mark is present, it just cannot read it). On clean and
codec-only channels all three are strong; the gap is specific to re-recording.

Figures: `fig_success_fa1.png` (per-channel bars, 5 seeds), `fig_training.png` (BER and LSD during training), `table.md`.

## Audibility is matched on PESQ, not on energy
At PESQ 4.0 ours sits at SI-SNR 22.3 dB against WavMark's 33.2 dB — ours carries ~11 dB more residual energy at the
same PESQ, because its mask is host-shaped (EQ-like), which PESQ partly forgives. So the comparison above is matched on
PESQ only. To rule out that the win is a PESQ blind spot, an **energy-matched** evaluation gives the baselines equal or
greater residual energy (seed 0 so far):

| audibility target | ours `ota` | AudioSeal `ota` | ours `ota+mp3` | AudioSeal `ota+mp3` |
|---|---|---|---|---|
| SI-SNR 22 dB (AudioSeal then at PESQ 4.28 > ours 4.04) | 1.000 | 0.050 | 0.997 | 0.037 |
| SI-SNR 26 dB (AudioSeal then at PESQ 4.45 > ours 4.34) | 0.980 | 0.007 | 0.970 | 0.017 |

Even when AudioSeal is made *louder* than ours in both PESQ and SI-SNR, it still cannot read the message over the air.
The win is not an artifact of the audibility metric. (WavMark energy-matched arm and seeds 1-4 are running.)

## Real loudspeaker and microphone (the headline test)
The 5-seed table is on the same simulator family the system trained on, so the real test is a physical recording.
One seed's streams were played on a laptop's built-in speakers and captured by its microphone array in one room
(100 host streams per arm, 50 speech / 50 music, 1000 items; alignment correlation median 0.40, no clipping), with
unmarked twins to measure false alarms. Message success at <= 1 % false alarm:

| method | PESQ 4.0 | PESQ 4.3 |
|---|---|---|
| **ours** (CRC, list of 4) | **1.00** | **0.94** |
| AudioSeal | 0.00 | 0.02 |
| WavMark | 0.00 | 0.00 |

Ours: no CRC false alarm on the 100 unmarked twins, bit error 0.000 at PESQ 4.0. AudioSeal still *detects* its mark
over the real air (AUC 0.999) but cannot read it (bit error 0.31); WavMark finds nothing (AUC 0.50). Re-encoding the
real recording afterwards: ours keeps 0.98 / 0.99 / 0.97 through MP3 64k / AAC 32k / telephone band at PESQ 4.0, and
breaks only under 12 kbit/s Opus (0.40) — a codec never seen in training applied on top of a real room. The baselines
were already at chance before any codec.

## Stress set — unseen channels (seed 0, preliminary; WavMark pending)
Channels absent from training, ours at PESQ 4.0 vs AudioSeal:

| channel | ours | AudioSeal |
|---|---|---|
| background noise 0-5 dB SNR (`ota_noisy`) | 0.933 | 0.027 |
| 1 % playback-speed / clock error (`speed_1pct`) | 1.000 | 0.000 |
| telephone band + mu-law (`phone`) | 1.000 | 0.627 |
| AAC 32k | 1.000 | 0.583 |
| Opus 12k | 0.983 | 0.557 |

The blind timing search handles a 1 % clock error that puts AudioSeal at zero. Note Opus 12k *alone* (in simulation)
leaves ours at 0.98, while Opus 12k *after a real room* dropped it to 0.40: the two distortions compound. Seed 0 only;
full 5-seed stress and the WavMark column are running.

## Training-channel ablation (2 seeds)
The same model trained on the origin's *simple* channel instead of the realistic one still reaches 0.985 on simulated
`ota` at PESQ 4.0 (vs 0.997 for the realistic-channel model) — on the in-distribution test the realistic channel adds
only ~0.01. Its value should show on the stress set and the real recording, where the simple-channel model has not yet
been run; that comparison is the honest way to justify the channel and is the next ablation to finish.

## Prior work
Learned over-the-air watermarking is not itself new. **DeAR** (AAAI 2023, arXiv 2212.02339) trains an encoder/decoder
through a re-recording distortion layer and reports ~98.5 % bit accuracy at 20 cm on real re-recordings. The SoK of
arXiv 2503.19176 already shows that current watermarks, AudioSeal included, fail physical-level distortion. What A1
adds over that literature: **blind** decoding with message-level success at a fixed false-alarm rate (not bit accuracy
with known timing), a **matched-audibility** comparison against the modern baselines including an energy-matched
control, and a **real-room** recording. A DeAR baseline (reimplemented from the paper, no public code) is training now
for a like-for-like comparison.

## Verdict and limitations
**The pre-stated criterion is met with a wide margin on 5 seeds, and the result holds on a real loudspeaker/microphone
recording and under an energy-matched control.** AudioSeal and WavMark, at matched audibility, cannot read a message
over the air; ours reads it at ~0.98-1.00.

Honest limits before this is a paper: (1) real recording is one room, one device pair, one distance, seed 0 only —
needs several rooms / distances / devices and more seeds; (2) the audibility match needs a second metric (ViSQOL) and
a formal ABX listening test — the one informal blind check (10 sets, one listener) did not separate the methods;
(3) DeAR must be added as a baseline (in progress); (4) the simple-channel ablation must be run on the stress and real
sets; (5) low-rate Opus after a real room is a genuine failure mode to characterise, not hide.

## Follow-up (2026-12-04): rate-matched link code: R1 FAIL, R2 FAIL (ceiling)
Source: Random-Ideas PR #67. The five trained models were re-scored with three link codes under CRC-8 (`crc@1`):
the repeated rate-1/2 K=7 code (`ours`), K=7 rate-1/4 and K=9 rate-1/4, which fills the 128-slot cycle exactly. There
was no retraining. Scoring used 300 paired streams per seed, PESQ 4.0, and success at ≤ 1 % FA (mean of 5 seeds).

| channel | ours | K=7 r=1/4 | K=9 r=1/4 | K=9 − ours | seeds > 0 | decoded by K=9 only / ours only |
|---|---|---|---|---|---|---|
| ota, 16 s | 1.000 | 1.000 | 1.000 | +0.000 | 0/5 | 0 / 0 |
| ota, 8 s | 0.999 | 0.999 | 1.000 | +0.001 | 1/5 | 1 / 0 |
| ota_mit, 8 s | 0.999 | 0.999 | 0.998 | −0.001 | 0/5 | 0 / 1 |
| ota_mp3, 8 s | 0.997 | 0.997 | 0.997 | +0.000 | 1/5 | 2 / 2 |
| reverb, 8 s | 1.000 | 1.000 | 1.000 | +0.000 | 0/5 | 0 / 0 |
| ota_noisy, 16 s | 0.981 | 0.984 | 0.985 | +0.004 | 3/5 | 11 / 5 |
| ota_noisy, 8 s | 0.951 | 0.951 | 0.948 | −0.003 | 1/5 | 14 / 18 |

- **R1 FAIL.** The pre-stated bar was +0.02 on `ota` at 8 s and 16 s. At PESQ 4.0 the full-size model already decodes
  essentially every stream, so there is no headroom for a better code to show. The gain seen on the small CPU model
  (+0.04) cannot appear here.
- **R2 FAIL.** The only channel with headroom is `ota_noisy`. There the codes tie within noise: +0.004 at 16 s,
  −0.003 at 8 s, with 14 vs 18 recordings decoded by only one code. This matches PR #67's own caveat: failures are
  whole bad recordings, which a stronger code cannot rescue.
- The repeated K=7 code stays the A1 default. A fair re-test would need a harder operating point (PESQ 4.5, where
  plain `ours` drops to 0.76 on `ota`). Even then, the whole-recording failure mode limits what the link layer can add.

## Follow-up (2026-12-04): spectral reallocation built into training: P1 FAIL; keep the post-hoc curve
Setup: the trained models (seeds 0 and 1) were fine-tuned for 10k steps, then evaluated on 300 streams of 8 s each,
gain-matched to PESQ. The metric is success at ≤ 1 % FA (`crc@1`). The comparators are the untouched models, with
and without the post-hoc water-filling curve, on the same streams. Protocol and criteria are in the A1 README.

![realloc](realloc_pesq45.png)

| arm (PESQ 4.5) | ota | ota_mit | ota at PESQ 4.0 | end-of-training LSD (dB) |
|---|---|---|---|---|
| untouched | 0.758 | 0.820 | n/a | n/a |
| untouched + post-hoc curve | **0.930** | **0.938** | n/a | n/a |
| fine-tuned `base` (LSD bound kept) | 0.637 | 0.673 | 1.000 | 0.99 |
| fine-tuned `nolsd` | 0.190 | 0.207 | 0.893 | 6.6 |
| fine-tuned `wf` (curve in training, no LSD bound) | 0.182 | 0.205 | 0.880 | 6.6 |
| fine-tuned `wfl` (curve in training, LSD bound kept) | 0.793 | 0.798 | 1.000 | 0.99 |

- **`wf` as pre-stated: P1 FAIL, P2 FAIL, guard FAIL.** With the LSD bound removed, the encoder spreads the mark
  until LSD reaches 6.6 dB, and bit error stays low. Once the evaluation gain is matched to PESQ, that loud,
  spread-out mark has to be scaled down so far that decoding collapses. `nolsd` collapses the same way. Removing
  the bound was the design error, not the curve.
- **`wfl` (added after `nolsd` drifted, scored on the same criteria): P1 FAIL, P2 met on 2 seeds, guard met.**
  - Against post-hoc: −0.14 on both channels (P1 needed +0.02).
  - Against fine-tuned `base`: +0.16 / +0.13, positive on both seeds.
  - At PESQ 4.0 it ties `base` (1.000 / 0.998).
  - Lab rules need ≥ 3 seeds for a claim, so P2 is reported but not claimed.
- **The control explains most of P2.** Extra training with the LSD bound alone makes the model worse at PESQ 4.5
  (0.758 → 0.637). Training bit error rises from 0.001 to 0.019 as LSD is pulled from 1.35 to 1.0 dB. `wfl` mostly
  undoes that loss and ends about where the untouched model started (+0.035 on `ota`, −0.022 on `ota_mit`).
- **Conclusion.** Letting the decoder co-adapt to the curve does not add anything. The fixed post-hoc curve on the
  untouched model is the best of these options by a wide margin, so it stays the recommended form. Adding seeds 2-4
  would not change this decision, so they were not queued. The open question from the precondition check is
  unchanged: only a listening test can show that the curve is as inaudible as plain at equal PESQ.

## Follow-up (2026-12-05): several devices in one room: M1 PASS, M2 prediction wrong (two phones help), M3 mixed, M4 PASS, R1 PASS, S1/S2 FAIL, S3 PASS
Protocol and pre-stated tests: `experiments/a1_ota_watermark/README.md` (three follow-up sections dated 2026-12-05).
Success is the correct payload with the CRC accepted at list size 1 under the 1 % false-alarm rule. Room rows are
50 clips per condition; "pooled" is over the five marked conditions plus the plain mark at PESQ 4.4 (300 clips).

### Room: phones as loudspeakers, laptop microphone (the only clean microphone that night)
| run | plain 4.4 | plain 4.5 | eqwf 4.5 | eqwf 4.6 | eqwf2 4.5 | eqneg 4.5 | pooled (95 %) |
|---|---|---|---|---|---|---|---|
| A: phone 1 alone | 0.82 | 0.40 | 0.78 | 0.18 | 0.90 | 0.02 | 0.517 (0.46-0.57) |
| B: phone 2 alone (same model) | 0.82 | 0.42 | 0.82 | 0.14 | 0.82 | 0.02 | 0.507 (0.45-0.56) |
| C: phones 1 + 2, same audio | 0.92 | 0.62 | 0.96 | 0.22 | 0.90 | 0.06 | 0.613 (0.56-0.67) |
| F: phones 1 + 2 + 3, same audio | 0.76 | 0.42 | 0.78 | 0.10 | 0.74 | 0.02 | 0.470 (0.41-0.53) |
| D: phone 1 + another marked programme on phone 2 | 0.00 | 0.00 | 0.02 | 0.00 | 0.02 | 0.00 | 0.007 |
| E: phone 3 alone | 0 | 0 | 0 | 0 | 0 | 0 | 0.000 (not audible at this microphone) |

The phones are quiet at the laptop microphone in this layout (programme 0 to 5 dB above the room noise), which is
why single-phone success is near 0.5 and not at the ceiling.
- **M1 PASS (reallocation carries to phone loudspeakers).** Over A and B (100 clips per condition) `eqwf` at
  PESQ 4.5 scores 0.80 against 0.41 for the plain mark at the same PESQ; `eqwf2` 0.86; the reversed curve 0.02.
  The curve built on a desktop loudspeaker is worth about as much on a phone loudspeaker it never saw.
- **M2: the prediction was wrong; two phones help.** C beats A by +0.097 (paired 95 % interval +0.057 to +0.140; 38
  clips gained, 9 lost) and B by +0.107. The two phones of one model started 8 ms apart and their clocks stayed
  together for the whole 85 minutes, so the second copy acted as an early reflection, not as an echo.
- **M4 PASS, and it shows where the limit is.** Adding the third phone (another model) lowers success from 0.613 to
  0.470 (paired −0.143, interval −0.190 to −0.097). Its copy arrived about 100 ms late (97 ms at the start, 117 ms at
  the end), measured from the recording.
- **M3 mixed.** With another marked programme playing from the second phone, the scored programme is decoded
  correctly on 93 of 300 clips before the false-alarm rule (155 of 300 for phone 1 alone), so the drop part passes.
  The false-alarm part fails: the decoder accepted the other programme's payload on 11 of the 50 unmarked clips and
  on 40 marked ones. That is correct detection of a mark that really is in the room, but it means the 1 % rule,
  calibrated on those "unmarked" clips, rejects nearly everything (0.007). A decoder in a room with two marked
  programmes reports whichever it locks to.
- Run E gives no information: phone 3 is too quiet at the laptop microphone (alignment correlation 0.02).

### The same questions in simulation (2 seeds x 300 streams, PESQ 4.5, plain mark / `eqwf`)
| condition | plain | eqwf |
|---|---|---|
| one loudspeaker (`ota`) | 0.793 | 0.928 |
| second loudspeaker, same audio, 0 / 3 / 10 ms late | 0.850 / 0.863 / 0.872 | 0.958 / 0.958 / 0.972 |
| ... 30 / 100 / 300 ms late | 0.745 / 0.542 / 0.715 | 0.908 / 0.763 / 0.917 |
| second loudspeaker, another marked stream at 0 / −6 / −12 dB | 0.165 / 0.337 / 0.515 | 0.297 / 0.540 / 0.735 |
| noisy room, one microphone | 0.478 | 0.700 |
| noisy room, best of 2 / 3 independent microphones | 0.662 / 0.768 | 0.860 / 0.920 |

- **S1 FAIL as stated, by a hair.** 100 ms and 300 ms are 0.25 and 0.08 below one loudspeaker and 0 to 10 ms are
  above it, as predicted, but 30 ms is 0.048 below, short of the 0.05 it needed. The shape matches the room: a
  second copy within 10 ms helps (+0.06 to +0.08), one 100 ms late is the worst case.
- **S2 FAIL.** An equal-level marked interferer costs 0.63 as predicted, but at −12 dB it still costs 0.28, far from
  "within 0.05". The decoder has little tolerance for a second marked programme.
- **S3 PASS, but it does not transfer.** Best of three independent recordings gains +0.29 in the noisy room. Real
  microphones in one room are not independent: see the next table.
- At PESQ 4.0 every condition except the interferer is at 0.93 or above, so none of this matters at that strength.

### Two microphones, one playback (four earlier 300-clip room sets, laptop microphone + phone over USB)
| | success (1,200 clips) |
|---|---|
| laptop microphone | 0.725 |
| phone microphone | 0.792 |
| higher-scoring of the two decodes | 0.817 |
| either one correct (perfect picker) | 0.830 |
| both windows decoded as one 16 s recording (`--also`) | 0.849 |

- **R1 PASS on the point estimate.** Pooling beats the better microphone by +0.057 (paired 95 % interval +0.042 to
  +0.072, so the interval reaches below the 0.05 it had to clear). It decodes 37 clips neither microphone decoded
  alone and loses 14, so it is above what any rule that picks between the two decodes can reach.
- Picking between decodes is nearly worthless here (+0.025 over the phone; +0.016 over 23 runs and 4,300 clips):
  the clips that fail on one microphone fail on the other.
- One of the four sets shows 1 accepted decode on its 50 unmarked clips with pooling (none on single microphones);
  the other three show none. Too few to call, noted.
- The updated scorer reproduces the earlier single-microphone numbers exactly.

### Limits
- One room, one layout, one night; each room row is 50 clips per condition.
- The phone browsers' microphone capture dropped 10 to 40 ms buffers that night (fixed in the page since), so no
  phone-microphone number is reported as a result. Scored unrepaired for information only, they reach 0.22 to 0.53
  pooled where the laptop microphone has 0.51 for the same playback.
- The two-phone gain depends on the 8 ms start offset, which came from two phones of one model starting together by
  luck of their players; the lab can add a deliberate delay per phone but did not sweep it in the room.

## Follow-up (2026-12-07): delay between two phone loudspeakers (exploratory): one delay, +30 ms, breaks decoding

Two phones of one model play the same 20-minute cut of the reallocation set (12 clips per condition, 72 marked clips
per run), one with a deliberate extra start delay; the laptop's raw microphone and a second computer's browser
microphone record (an earlier version of this section called it a third phone). Pooled success, CRC accepted at
list size 1, 1 % false-alarm rule:

| run | laptop mic | second computer |
|---|---|---|
| phone 1 alone | 0.431 | 0.375 |
| phone 2 alone | 0.500 | 0.472 |
| both, +0 ms | 0.486 | 0.556 |
| both, +10 ms | 0.542 | 0.375 |
| both, +30 ms | 0.125 | 0.208 |
| both, +100 ms | 0.556 | 0.597 |
| both, +300 ms | 0.472 | 0.389 |

- +30 ms against the single phones: -0.34 [-0.44, -0.24] (laptop), -0.22 [-0.31, -0.12] (second computer);
  plain-mark bit error rate 0.46 against 0.08 to 0.14 at the other settings.
- The other four delays together: +0.05 over the single phones on both microphones (laptop [-0.01, +0.12], second
  computer [+0.00, +0.11]).
- Phone microphones with the direct track capture score like the laptop microphone (the idle phone during the
  single-phone runs: 0.51 to 0.56 against 0.43 to 0.50 on the same runs), so phone recordings are usable from here on.

**Update (2026-12-07 afternoon and evening): the commanded delay is not the gap, and failure follows the measured
gap.** A pre-stated repeat of +30 ms failed (T1 FAIL: +0.000 [-0.069, +0.069] against phone-alone and +0 ms on the
laptop), while +40 and +60 ms collapsed (0.04 to 0.21). Sweep markers added to the start and end of each phone's copy
then measured the actual arrival gap (both microphones agree within 5 ms): the phones' start jitter spans at least
-230 to +130 ms, swamping the commanded delays. Measured gaps of -44 and -78 ms gave 0.25 and 0.06 (laptop), gaps of
+5 and -179 ms gave 0.51 and 0.39; paired, the two bad gaps are -0.30 [-0.38, -0.22] below the two good ones
(second computer -0.35 [-0.44, -0.26]). Gap drift within a 20-minute run is about 6 ms. So some band of arrival gaps
between roughly 40 and 180 ms breaks decoding; the morning and afternoon tables cannot be read by commanded delay.
Mapping that band with exact gaps (one loudspeaker playing a premixed echo, and two real single-phone recordings
added offline) is in progress; details in the experiment README.

**Update (2026-12-09): the order of arrival matters.** Adding the two phones' real single-phone
recordings offline at exact gaps reproduces the collapse only when phone 2's copy is 30 to 120 ms ahead of phone 1's
(laptop: 0.03 to 0.08 at -45 to -75 ms, against 0.47 at 0 ms). With the roles of base and added recording swapped it
still follows the physical order (0.01 with phone 2 ahead by 60 ms). Phone 2 later costs less (0.29 to 0.46 on the laptop), and a
recording added to itself shows only a symmetric dip (to 0.21 to 0.28 around 50 to 60 ms), as does one loudspeaker
playing a premixed echo in the room (0.24 at 60 ms). Moving the listening windows changes nothing (the decoder finds
sync itself), and the two recordings are equally loud. A day of room runs with phone 2 and a louder third phone (24 two-phone runs with measured
gaps, 31 one-phone runs; four disturbed runs left out) confirms it: phone 2 ahead by 43 to 80 ms gives 0.20 / 0.13,
against 0.56 / 0.50 at leads of 134 to 317 ms (paired -0.36 [-0.44, -0.27] on the laptop) and 0.60 / 0.47 with the
third phone ahead by 67 to 152 ms. One phone playing a premixed exact echo of 20 to 180 ms loses about 0.2 at every
delay and never collapses. In both pairs the copy that hurts comes from phone 2, and in the second pair it is also the
quieter one, so "phone 2" and "a weaker early copy" are not yet separated. The run was stopped in round 3 of 4.

Limits: one room, one layout, four runs with measured gaps, 12 clips per condition.
