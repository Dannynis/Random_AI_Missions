# A1: over-the-air audio watermarking at scale, against AudioSeal and WavMark

Backlog item A1. Origin: Random-Ideas PRs #19 (physical layer), #33 (soft-decision convolutional code),
#45 (blind synchronisation), #57 (CRC lock rejection). On small CPU models and 2-3 seeds that stack took
simulated over-the-air 16-bit message success (8 s recordings, random start) from 0.025 to about 0.70-0.73
at <= 1 % false alarm.

## Hypothesis

A learned, host-shaped STFT-mask watermark trained end to end through a broad play-and-record channel, read
by the original link layer (rate-1/2 K=7 convolutional code over a 4-chunk cycle, CRC-8, list Viterbi, joint
ML timing search over the decoder's sliding window), delivers more correct 16-bit messages from 8 s
re-recorded audio than the public AudioSeal and WavMark checkpoints **at the same audibility**.

## What changed from the small-scale runs

| | Small runs (origin) | This experiment |
|---|---|---|
| Hosts | LibriSpeech test-clean + ESC-50, 2 s crops | LibriSpeech train-clean-100 (15 h) + Free Music Archive (8.8 h) for training; LibriSpeech test-clean + held-out FMA shard for test |
| Model | 16-channel 3-layer encoder, 32-channel decoder | 64-channel 6-block dilated residual encoder with payload injected at every block; 4-stage residual decoder (64-128 channels) |
| Training | 3000 steps, batch 16, isolated 2 s clips | 20k steps, batch 32 three-chunk streams, decoder trained on windows with timing jitter at real chunk boundaries |
| Channel | exponential-noise RIRs, band-pass, AWGN, mu-law | image-source room impulse responses (3000 train rooms, 400 disjoint test rooms, 0.3-4 m, RT60 0.15-1.0 s), loudspeaker response + saturation, microphone response, real background sounds (ESC-50, disjoint folds), white / pink sensor noise, clock drift, plus the original channel |
| Baselines | classical spread spectrum | AudioSeal (16-bit) and WavMark (16-bit payload + 16 pattern bits), public checkpoints |
| Seeds | 2-3 | 5 model seeds, each on its own test streams; baselines run on the same streams (paired) |

The link layer in `legacy/` is copied unchanged from the origin branch (`wm_coding.py`, `wm_sync.py`,
`wm_crc.py`, and `audio_watermark.py` for its constants). The new physical layer keeps the same interface
(2 s chunks, 32 slots, hop 256, conv trunk -> window mean -> head) so the receiver runs on it unchanged.

## Protocol

- **Payload:** 16 information bits per recording for every method. Ours appends CRC-8 and codes over 4 x 2 s
  chunks looped through the stream; AudioSeal carries the 16 bits directly; WavMark carries them as its 16-bit
  payload in every 1 s segment.
- **Streams:** 12 s marked host streams (half speech, half music), each recording an 8 s window starting at a
  random point inside (unknown timing and cycle phase). 300 recordings per seed.
- **Matched audibility:** each method's watermark residual is rescaled so that the mean wideband PESQ over a
  separate calibration set of speech streams is 4.0, and again 4.3. The native strength of each method is also
  reported. SI-SNR and log-spectral distance are logged at every operating point.
- **Channels (test):** `clean`, `mp3_64k`, `opus_32k`, `reverb` (held-out rooms), `ota_legacy` (the origin's
  over-the-air recipe), `ota` (loudspeaker response + saturation, held-out room, microphone response, background
  sound at 15-25 dB SNR, sensor noise, +-100 ppm clock drift), `ota_mp3` (`ota` then MP3 64 kbit/s). Codecs are
  never seen in training.
- **Metrics:** message success at <= 1 % false alarm (thresholds set on unmarked twins that went through the
  identical channel draw, two-fold), raw success and false alarm with no threshold, message bit error rate,
  detection AUC, split by speech / music. Ours uses `crc@1` (no threshold) as the primary receiver.

## Pass / fail (stated before the run)

**Pass:** at PESQ 4.0 and at 4.3, ours beats both AudioSeal and WavMark on `ota` and `ota_mp3` message success at
<= 1 % false alarm by at least 0.10 absolute, averaged over 5 seeds, with the seed spread not overlapping.
**Fail:** either baseline is within 0.10 or better on either over-the-air channel at either audibility.
Results on `clean` / codec-only channels are reported but are not part of the criterion.

## Prior work checked

- AudioSeal (San Roman et al., 2024) and WavMark (Chen et al., 2023): the two public baselines used here.
- AudioMarkBench (arXiv 2406.06979, 2024) and the Sony robustness study (arXiv 2505.19663, 2025) test these models
  against noise, filtering, reverberation, codecs and EQ, but not a full loudspeaker -> room -> microphone chain.
- SoK on audio watermark robustness (arXiv 2503.19176, 2025) lists play-and-re-record as a known threat.
  No public comparison of channel-coded, blindly synchronised learned watermarks against these baselines
  under a simulated acoustic chain was found.

## Caveats known in advance

- The channel is simulated; a real loudspeaker / microphone recording set is the next step if this passes.
- PESQ is a speech metric; music audibility is reported through SI-SNR and LSD only.
- The baselines were trained for 1 s localisation (AudioSeal) and segment-wise decoding (WavMark), not for
  8 s messages; both are used through their own public decoders with no retraining.

## Protocol notes added during validation (2026-11-24)

- **AudioSeal alignment.** The public 16-bit AudioSeal decoder recovers the message only when the recording is aligned
  to a 320-sample grid (shifts of 10-310 samples give chance-level bits, while detection stays shift-tolerant).
  Recordings here start at random points, so the AudioSeal receiver gets a grid search added for fairness: every
  4-sample shift over one period scored by mean |message logit| on the whole recording, then a 1-sample refinement.
  WavMark's own pattern search is already shift-robust and is used unchanged.
- **Threshold folds.** Thresholds at <= 1 % false alarm are set on one half of the unmarked twins and applied to the
  other; the halves are interleaved (even / odd recordings). The first seed-0 evaluation used first / second halves,
  which put speech in one fold and music in the other and let AudioSeal's realised false-alarm rate reach 7-11 %.
  That evaluation is superseded by an eval-only rerun with the fixed folds; per-recording scores are now saved so
  operating points can be recomputed.
- **Stress set (reported separately, not part of the criterion).** Channels never seen in training:
  `ota_noisy` (background at 0-5 dB SNR), `speed_1pct` (1 % playback speed error; training saw <= 0.2 %),
  `phone` (300-3400 Hz band + mu-law), `opus_12k`, `aac_32k`. Written to `eval_stress_seed*.json`.
- **Training-channel ablation.** The same model trained on the original simple channel only
  (`run.sh ablate_channel`, 3 seeds) measures what the realistic channel adds.

- **Low-bitrate codec follow-up (added 2026-11-24).** A real-room recording followed by Opus 12 kbit/s broke
  the decoder while MP3 64k, AAC 32k and the telephone band did not. `run.sh opus_train` retrains ours (3 seeds,
  main-run steps and settings) with a speech-codec stage appended to the training channel after the whole
  play-and-record chain: with probability `--opus_p` (0.5, ramped with the channel strength) a recording goes
  through the real libopus encoder at a uniform random 8-24 kbit/s. The codec is not differentiable, so the
  backward pass is the straight-through estimator (identity); only the decoded middle chunk plus a 6000-sample
  margin is coded, to keep the CPU cost down. `--opus_p 0` (the default) leaves the original channel and its
  random stream unchanged. New test condition `ota_opus12` (the `ota` chain, then Opus 12 kbit/s), available to
  every method, with a fixed channel seed so it is paired across evaluations. Results: `eval_opus_seed*.json`
  (ours, standard conditions + `ota_opus12`); the main-run models and the baselines on `ota_opus12` go to
  `base/out/eval_base_opus12_seed*.json` when `A1_BASE_CKPT` is set. `run.sh opus_tiny` is the smoke test
  (4000 steps with and without the stage, ours on `clean` / `ota` / `ota_opus12` at PESQ 4.0, 96 recordings);
  `run.sh opus_full` runs it, stops (no-go, `out/opus_gate.json`) if the stage costs more than 0.10 message
  success or 0.03 BER on `clean` / `ota`, and otherwise continues with `opus_train`.

## Run

`run.sh tiny` (validation, a few minutes) or `run.sh` (5 seeds; `SEEDS` / `STEPS` override; the full run uses
`STEPS=20000`, about 70 min per seed on one 80 GB GPU). Other modes: `evalonly`, `stress`, `ablate_channel`, `opus_tiny`, `opus_train`, `opus_full`
(trained models can be read from `A1_CKPT`). Everything resumes
from `$RUN_DIR/ckpt` and skips finished evaluation blocks. Audio is prepared by `prep_data.py` into `$A1_DATA`
(default under `$HF_HOME`).

## Follow-up (2026-12-02): rate-matched link code (`run.sh ratematch`)

**Origin.** Random-Ideas PR #67 (`2026-12-02-watermark-rate-matched`). On the small CPU model (2 seeds, 200
recordings), replacing the repeated rate-1/2 K=7 code under CRC-8 with a K=9 rate-1/4 code improved success at 1 % FA
by +0.04 over the air at 8 s (0.680 → 0.722) and +0.03 at 16 s. The K=9 code's 4 × (16 + 8 + 8) = 128 bits fill the
cycle exactly. It also won back about 27 % of the CRC's rate cost. Does that carry to the full-size model trained here,
on 5 seeds and the harder channels?

**Protocol.** The five trained models are reused (no retraining). The codeword bits are embedded by the same network,
so only the link layer changes:
- **Methods.** `ours` (K=7 r=1/2, repeated 2.13×), `ours_rmk7r4` (K=7 r=1/4, d_free 20) and `ours_rmk9r4` (K=9 r=1/4,
  d_free 24, exact fill). All use CRC-8 with the `crc@1` rule, the joint timing search and partial chunks
  (`legacy/wm_ratematch.py`, copied unchanged from PR #67).
- **Streams.** 300 test streams per seed, 16 s each, decoded at 8 s and 16 s on the same streams (paired). Every
  method is gain-matched to PESQ 4.0.
- **Channels.** `reverb`, `ota`, `ota_mp3`, `ota_noisy` (unseen in training) and `ota_mit` (measured rooms, held out).
- **Scoring.** Success at ≤ 1 % FA with two-fold thresholds on unmarked twins, as in every A1 table.

**Pass / fail (stated before the run).**
- **R1:** `ours_rmk9r4` beats `ours` on `ota` by ≥ 0.02 in mean success at 1 % FA over 5 seeds, at both 8 s and 16 s,
  with a positive difference on ≥ 4/5 seeds in each.
- **R2 (robustness):** the mean difference is ≥ 0 on each of `reverb`, `ota_mp3`, `ota_noisy` and `ota_mit` at 8 s.
- If R1 and R2 pass, k9r4 replaces the repeated code as A1's default link layer. If only R1 passes, report it per channel.
- Descriptive: the paired per-recording counts (decoded by only one code) and the decode-time cost (256 vs 64 states).

**Result (2026-12-04): R1 FAIL, R2 FAIL.** At PESQ 4.0 all three codes sit at 0.997-1.000 on `ota`, `ota_mit`,
`ota_mp3` and `reverb`, so the code has no room to help. On `ota_noisy` at 8 s, K=9 r=1/4 is −0.003. The repeated
K=7 code stays the default. See `reports/2026-11-24-a1-ota-watermark`.

## Follow-up (2026-12-04): spectral reallocation built into training (`run.sh realloc`)

**Origin.** A fixed transmit curve on ours' residual (`ours_eqwf`, water-filling from a measured room, ±6 dB) lifts
decoding at matched PESQ: 0.758 → 0.930 (simulated air) and 0.820 → 0.938 (measured rooms) at PESQ 4.5, and
0.48/0.80 → 0.86/0.94 in the real room (set B). A curve from other speakers does as well, and the reversed curve
fails, so the gain is a general reallocation (more energy above 2 kHz, less below 1 kHz), not room adaptation. Can
training take it in, so the decoder co-adapts and the post-hoc step goes away?

**Precondition check, done before the run (2026-12-04).** A differentiable perceptual proxy would let training find
the allocation itself. The PEAQ-style masking model (`audibility.nmr`) was checked at PESQ-matched gains (seed 0, 40
streams): at PESQ 4.5 the audible band-frame fraction is 0.015 (plain), 0.018 (`wf`), 0.009 (reversed) on speech.
The masking model ranks the allocations opposite to PESQ-matched decoding, so an NMR penalty would steer training
away from `wf`; a 300-step tiny run with it collapsed (bit error 0.50). No NMR arm is run. This also means part of
the `wf` gain may sit in PESQ's blind spots: only a listening test can say whether `wf` is as inaudible as plain at
equal PESQ.

**Protocol.** Fine-tune the trained models (seeds 0, 1) for 10k steps, batch 32, lr 2e-4, same channel and schedule:
- `base`: the original objective (LSD bound held at 1 dB), fixed energy ratio −20 dB. Control for extra training.
- `nolsd`: the LSD bound removed, nothing else. Does dropping it let the encoder find a better allocation alone?
- `wf`: the LSD bound removed and the fixed `wf_db` curve applied to the encoder output before the energy is set,
  so the decoder trains on the reallocated mark. The curve is stored in the checkpoint and applied at evaluation.
- Evaluation: 300 test streams per seed, 8 s, `ota` and `ota_mit`, every model gain-matched to PESQ 4.0 / 4.3 / 4.5,
  rule `crc@1`, success at ≤ 1 % FA. Comparators: the untouched models, plain and with post-hoc `ours_eqwf`, on the
  same streams (`results/a1_ota_watermark/1307346`, `1307349`).

**Pass / fail (stated before the run).**
- **P1 (co-adaptation adds):** fine-tuned `wf` beats post-hoc `ours_eqwf` by ≥ 0.02 at PESQ 4.5 on both `ota` and
  `ota_mit` (mean of seeds 0, 1).
- **P2 (the gain survives the training control):** fine-tuned `wf` beats fine-tuned `base` by ≥ 0.05 at PESQ 4.5 on
  both channels, positive on both seeds.
- **Guard:** fine-tuned `wf` is not worse than fine-tuned `base` by more than 0.01 at PESQ 4.0.
- Descriptive: `nolsd` against `base` and `wf`; training bit error, LSD and NMR per arm.
- Added after `nolsd` drifted to LSD 6.6 dB, before `wf` was scored: `wfl` = the `wf` curve with the LSD bound
  kept (`--lsd_start 1.0 --train_eq wf_db`), scored on the same P1/P2/guard.

**Result (2026-12-04): P1 FAIL for both `wf` and `wfl`.**
- `wf` collapses (0.18 / 0.21 at PESQ 4.5), as `nolsd` does.
- `wfl` reaches 0.79 / 0.80. That is −0.14 against the post-hoc curve (0.93 / 0.94). It is +0.13 to +0.16 against
  fine-tuned `base` on both seeds, but `base` itself loses 0.12 from extra training.
- The post-hoc curve stays. See `reports/2026-11-24-a1-ota-watermark`.

## Follow-up (2026-12-05): several phones in one room (`phone_lab/`)
Three phones (two of one model, one of another) and a laptop sit at different places in one room. A local web page
(`phone_lab/server.py`) turns each phone into a loudspeaker and a microphone; `phone_lab/pc_client.py` joins the
laptop's sound card directly. The playlist is the reallocation set (plain mark at PESQ 4.5 and 4.4, `eqwf` at 4.5
and 4.6, `eqwf2` and `eqneg` at 4.5, unmarked; 50 clips each, 8 s recordings, the same streams as before).

Capture note, found before any scoring: a phone browser that routes the microphone through its audio graph drops
whole capture buffers (10 to 40 ms each, 0.3 to 0.7 % of the audio), which breaks alignment. The page now reads
the microphone track directly. Until the phone pages are reloaded, the only clean microphone is the laptop's, so
every pre-stated test below is scored on the laptop microphone; phone recordings from these runs are a by-product.
Phone playback is clean (lag against the playlist flat to 3 ms over 88 s on the laptop microphone).

Runs, each the whole playlist: A = phone 1 alone, B = phone 2 alone (same model), C = phones 1 and 2 playing the
same playlist at once (started together, not synchronised: the offset is whatever the two players' start latency
gives and is measured from the recording), D = phone 1 plays this playlist while phone 2 plays a different marked
playlist (different programme, different payloads), E = phone 3 alone, F = all three at once.

Pre-stated before any score (success = correct payload, CRC accepted, list size 1, false-alarm rate 1 %, the same
rule as the earlier room runs; "pooled" = over the five marked conditions, 250 clips per run):
- **M1 (reallocation on phone loudspeakers).** Pooled over runs A and B (100 clips per condition): `eqwf` at PESQ 4.5
  beats the plain mark at PESQ 4.5 by at least 0.05, and `eqneg` does not beat the plain mark. Phone loudspeakers
  have no bass and a different response from both loudspeakers the curves came from, so a pass supports "a general
  spectral fix"; a fail says the curve does not carry to small loudspeakers.
- **M2 (two loudspeakers, same audio).** Prediction: playing the same marked audio from two unsynchronised phones
  HURTS: pooled success on C is at least 0.05 below the better of A and B. The second copy is an equal-strength echo
  tens of milliseconds late, unlike the dense reverberation the decoder was trained on. Counts as "no harm" if C is
  within 0.05 of the better single phone, and as "gain" if it is at least 0.05 above it.
- **M3 (a second marked programme as interference).** Prediction: on D, pooled success for the scored playlist drops
  by at least 0.10 against A, and the false-alarm rate on the unmarked clips stays within its 95 % interval of the
  single-phone runs (the interferer's payloads fail the alignment the scorer assumes, so they should not be
  accepted). Reported as well: how many accepted decodes are wrong payloads.
- **M4 (three loudspeakers).** Pooled success on F is not above C.

Not pre-stated (exploratory): combining several microphones' recordings of one playback. This needs clean phone
capture and a combining rule in the scorer; any result from tonight's lossy phone recordings is reported as
exploratory only.

### The same questions in simulation (`run.sh multidev`, pre-stated 2026-12-05 before the job ran)
The play-and-record recipe with a second source (`Channel._test_multi`): `ota2_<ms>` adds a second loudspeaker playing
the same stream `<ms>` later through its own response, room path and clock at ±3 dB; `otax_<dB>` adds a second
loudspeaker playing another marked stream at `<dB>`; `ota#k` is another independent draw of the single-loudspeaker
recipe (another microphone; fully independent channels, so an upper bound on what real microphones in one room
give). Noise is set against the first loudspeaker alone. Plain mark and `eqwf`, PESQ 4.5 and 4.0, seeds 0 and 1, 300
streams, 8 s recordings. Success as above.
- **S1 (two loudspeakers).** At PESQ 4.5, `ota2_30`, `ota2_100` and `ota2_300` are each at least 0.05 below `ota`
  (plain mark, mean of the two seeds), and `ota2_0` and `ota2_3` are not (within 0.05 or above).
- **S2 (interfering programme).** `otax_0` is at least 0.20 below `ota`; `otax_-12` is within 0.05 of it.
- **S3 (best of three microphones).** Accepting the highest-scoring of three independent recordings (threshold set
  on the highest of the three unmarked scores, same 1 % false-alarm rule) beats the single microphone by at least
  0.05 on `ota_noisy` at PESQ 4.5.

### Two microphones, one playback (earlier runs; added 2026-12-05)
Earlier room runs recorded every playback on two microphones at once (the laptop's and a phone's over USB), both clean.
- Exploratory, computed before anything was pre-stated (`multidev_report.py`, decision level): over 23 runs and 4,300
  marked clips, success is 0.571 on the laptop microphone and 0.723 on the phone; accepting the higher-scoring of the
  two decodes gives 0.739, and a perfect picker (either one correct) 0.743. The clips that fail on one microphone
  fail on the other.
- **R1, pre-stated before the pooled jobs ran.** `real_ota.py score --also <second recording>` lets the unchanged
  decoder pool both microphones' soft evidence: the 8 s window is exactly one payload cycle, so the two windows of a
  clip are placed one after the other and decoded as one 16 s recording. Prediction: on the four 300-clip sets with
  both microphones (`pcB`, `pcA`, `pcAr`, `pc7`), pooled over all marked conditions, two-microphone pooling beats the
  better single microphone by at least 0.05. The decision-level numbers above say most failures are shared, so this
  could fail; it passes only if soft evidence that is too weak on each microphone adds up.

### Results (2026-12-05)
M1 PASS, M2 prediction wrong (two phones 8 ms apart help: 0.613 against 0.517 alone), M3 mixed, M4 PASS (a third
phone 100 ms late lowers it to 0.470), S1 FAIL by a hair, S2 FAIL, S3 PASS, R1 PASS on the point estimate (0.849
pooled against 0.792 for the better microphone). Tables and limits: the 2026-12-05 section of
`reports/2026-11-24-a1-ota-watermark`.

## Follow-up (2026-12-07): delay between two phone loudspeakers, in the room
Not pre-stated (exploratory): the 2026-12-05 gain from two phones rested on an 8 ms start offset that came by luck.
Same room, a new layout; two phones of one model play, one at a deliberate extra start delay of 0, 10, 30, 100 or
300 ms (sent over the network, so the real offset carries some start jitter that could not be measured: the
loudspeakers reach the laptop microphone too weakly for the two arrivals to be told apart). Baselines: each phone
alone. Seven runs of a 20-minute cut of the reallocation set (12 clips per condition, the first 12 streams of the
same playlist, so 72 marked clips per run); orders interleaved (alone, 0, 30, 100, 10, 300, alone). Recorded by the
laptop's raw microphone and by a second computer's browser microphone (first written up as a third phone, which it
is not). `multidev_report.py room --streams 12` scores the cut set; per-clip comparisons are paired bootstraps.

| run | laptop mic | second computer |
|---|---|---|
| phone 1 alone | 0.431 | 0.375 |
| phone 2 alone | 0.500 | 0.472 |
| both, +0 ms | 0.486 | 0.556 |
| both, +10 ms | 0.542 | 0.375 |
| both, +30 ms | **0.125** | **0.208** |
| both, +100 ms | 0.556 | 0.597 |
| both, +300 ms | 0.472 | 0.389 |

Pooled success over the six marked conditions (CRC accepted, list size 1, 1 % false-alarm rule, two-fold).
- **One delay breaks decoding:** +30 ms is 0.34 below the single phones on the laptop microphone [-0.44, -0.24]
  and 0.22 below on the second computer [-0.31, -0.12]. The bit error rate of the plain mark rises to 0.46 (0.08
  to 0.14 at the other settings), so this is the decoder failing, not the threshold. One run per delay: a repeat of
  +30 ms (and of 20 to 60 ms) is needed before calling it a property of the mark.
- **The other delays neither help nor hurt much:** the four other two-phone runs average +0.05 over the single
  phones on both microphones (laptop [-0.01, +0.12], second computer [+0.00, +0.11]). +100 ms, the worst delay in
  simulation, is among the best here.
- **The fixed phone capture works:** a phone microphone (the idle Pixel during the single-phone runs; 0.11 to 0.15 s
  of audio lost per 20 minutes, against 0.3 to 0.7 % before) scores 0.51 to 0.56, against 0.43 to 0.50 on the laptop
  for the same runs.
- `eqneg` decodes nothing and no unmarked clip is accepted in any run, as before.

### Repeat (2026-12-07 afternoon), pre-stated before the runs
Same room and layout, same two phones and cut set. Runs in this order: phone 1 alone, +30, +20, +40, +60, +30, +0 ms.
Recorded by the laptop's raw microphone and a second computer's browser microphone (the third device in the morning
table was this computer, not a phone).
- **T1 (the +30 ms dip is real).** On the laptop microphone, pooled success over the two new +30 ms runs is at least
  0.15 below the mean of this session's phone-1-alone and +0 ms runs. Fails if the gap is under 0.15.
- **T2 (shape, reported either way).** Success at +20, +40 and +60 ms on both microphones, to show whether the dip
  is a narrow notch around 30 ms or a band.

| run (afternoon) | laptop mic | second computer |
|---|---|---|
| phone 1 alone | 0.486 | 0.500 |
| both, +30 ms | 0.444 | 0.444 |
| both, +20 ms | 0.486 | 0.472 |
| both, +40 ms | **0.056** | **0.153** |
| both, +60 ms | **0.042** | 0.208 |
| both, +30 ms | 0.444 | 0.375 |
| both, +0 ms | 0.403 | 0.389 |

- **T1 FAIL.** The two +30 ms runs minus the mean of phone-1-alone and +0 ms: +0.000 [-0.069, +0.069] on the laptop
  microphone (second computer -0.035). The morning's +30 ms dip did not repeat at +30 ms.
- **T2:** +40 and +60 ms collapse instead (0.04 to 0.21), uniformly over the 20 minutes (5-minute bins at +40 ms:
  0.06, 0.10, 0.06, 0.00). In the +60 ms run the first phone's control link dropped for 49 s; playback carried on.
- So the commanded delay does not predict failure. The working guess: the actual arrival gap is the commanded delay
  plus a start jitter of unknown size, and some band of actual gaps breaks decoding.

### Evening (2026-12-07): measured arrival gaps, exploratory
To measure the actual gap, two copies of the cut set carry a 0.3 s log sweep (300 to 6000 Hz) 0.5 s before the
first clip and 0.5 s after the last: rising in the copy phone 1 plays, falling in phone 2's. A whitened matched
filter (`phone_lab/chirp_offsets.py`) finds each sweep's arrival at each microphone, at the start and the end of the
run (peaks 20 to 37 standard deviations above the background; both microphones agree on the start gap within 5 ms).
Gap = phone 2's arrival minus phone 1's.

| commanded | measured gap, start (laptop / second computer) | gap, end (laptop) | laptop mic | second computer |
|---|---|---|---|---|
| +0 ms | +5 / +1 ms | +11 ms | 0.514 | 0.583 |
| +50 ms | -179 / -181 ms | -172 ms | 0.389 | 0.514 |
| +60 ms | -44 / -43 ms | -37 ms | **0.250** | **0.181** |
| +30 ms | -78 / -83 ms | -72 ms | **0.056** | **0.208** |

Singles the same evening: phone 2 alone 0.444 (laptop), 0.556 (second computer), 0.556 (phone 1's microphone).
A +25 ms run without markers: 0.417 / 0.389. A +20 ms marked run was stopped after 13.5 minutes (phone 1 left);
its start gap was +149 ms. The rest of the planned order was not run.
- **The commanded delay does not set the gap.** Start jitter spans at least -230 to +130 ms around the commanded
  value, far more than the delays swept. The morning and afternoon tables therefore cannot be read by delay.
- **Failure follows the measured gap.** Gaps of -44 and -78 ms: -0.30 [-0.38, -0.22] against gaps of +5 and
  -179 ms (laptop; second computer -0.35 [-0.44, -0.26]). Against the mean of the two single-phone runs: -78 ms
  -0.41 [-0.51, -0.31], -44 ms -0.22 [-0.31, -0.13], +5 ms +0.05 [-0.03, +0.13], -179 ms -0.08 [-0.17, +0.01].
- **Drift within a run is small:** +6 to +7 ms over 20 minutes on the laptop microphone in all four runs (the second
  computer's end readings scatter more, -31 to +9 ms).
- Four runs with measured gaps; the band of harmful gaps (somewhere between about 40 and 180 ms) is not mapped.

### Controlled gaps (2026-12-09)
Phone start jitter cannot be removed, so two follow-ups set the gap exactly:
- **Room, one loudspeaker:** phone 2 plays copies of the cut set mixed with their own copy delayed by 0, 20, 40, 60,
  80, 120 or 180 ms (`x(t) + x(t - gap)`, divided by sqrt 2), plus the plain set; four rounds in shuffled orders.
  This is one source with a perfect echo, harsher than two loudspeakers in different places.
- **Offline, two real loudspeakers:** the two phones' single-phone recordings (same microphone, same cut set) are
  added at a chosen gap before decoding (`real_ota.py score --mix_with ... --mix_delays_ms ...`), at 25 gaps from
  -90 to +300 ms; also each recording added to itself, to compare with the room echo sets. Noise is counted twice.

**Offline mixes (laptop microphone; second computer in brackets).** Gap = when phone 2's copy arrives relative to
phone 1's; negative means phone 2 is earlier. Afternoon single-phone recordings, phone 1's as the base
(the morning pair gives the same shape):

| gap (ms) | -250 | -180 | -120 | -105 | -75 | -60 | -45 | -30 | -20 | -10 | 0 | +30 | +60 | +120 | +300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| success | 0.40 | 0.42 | 0.28 | 0.21 | **0.06** | **0.03** | **0.08** | 0.17 | 0.32 | 0.43 | 0.47 | 0.39 | 0.42 | 0.36 | 0.42 |
| (second computer) | (0.43) | (0.38) | (0.14) | (0.11) | (0.19) | (0.28) | (0.38) | (0.44) | (0.46) | (0.44) | (0.47) | (0.31) | (0.28) | (0.35) | (0.32) |

- **Roles swapped** (phone 2's recording as the base, phone 1's added at the gap; laptop): phone 1 later by 30 / 60 /
  90 / 120 ms gives 0.17 / **0.01** / 0.14 / 0.25, phone 1 earlier by 30 to 180 ms gives 0.33 to 0.43. The collapse
  follows the physical order, phone 2 ahead of phone 1 by about 30 to 120 ms, not which recording is the base.
- **Each recording added to itself** (an exact copy, so symmetric by construction): 0.44 / 0.49 at gap 0, a broad dip
  to 0.21 to 0.39 for gaps of 5 to 300 ms in either direction, deepest (0.21 to 0.28) around 50 to 60 ms. No collapse.
- **The window position is not the mechanism.** Re-scoring the four marked evening runs with every listening window
  moved by -200 to +20 ms changes nothing (-78 ms run: 0.03 to 0.08; +5 ms run: 0.50 to 0.53). The decoder reads
  a window that starts anywhere in a continuously marked stream and finds sync itself, so a window shift cannot
  matter. The two phones' recordings are also equally loud (within 0.4 dB) and equally strong in the sweep markers.

**Room, 2026-12-09 00:03 to 20:22 (stopped by request in round 3 of 4).** 55 complete runs of 20 minutes; phone 1 is
offline, so a louder phone 3 (sweep peaks about twice phone 2's at both microphones) plays the second copy. Four runs
from 10:56 to 12:40 are left out as disturbed: the plain set, phone 3 alone and the 60 ms echo set fell to 0.03 to
0.14 there against 0.24 to 0.61 at every other time, with normal recording levels; the cause is unknown. Mean
success, laptop microphone / second computer:

| one loudspeaker (phone 2 unless noted) | runs | success |
|---|---|---|
| plain set | 3 | 0.46 / 0.50 |
| phone 3 alone | 3 | 0.61 / 0.49 |
| premixed echo, 0 ms | 3 | 0.50 / 0.48 |
| premixed echo, 20 / 40 / 60 / 80 ms | 4 / 3 / 3 / 2 | 0.31 / 0.29 / 0.24 / 0.23 (second computer 0.36 / 0.29 / 0.24 / 0.26) |
| premixed echo, 120 / 180 ms | 3 / 3 | 0.30 / 0.30 (0.31 / 0.31) |

| phone 2 + phone 3, measured gap (phone 3 minus phone 2) | runs | success |
|---|---|---|
| phone 3 ahead by 67 to 152 ms | 4 | 0.60 / 0.47 |
| phone 2 ahead by 17 to 28 ms | 4 | 0.47 / 0.28 |
| **phone 2 ahead by 43 to 80 ms** | 4 | **0.20 / 0.13** |
| phone 2 ahead by 102 to 107 ms | 3 | 0.39 / 0.34 |
| phone 2 ahead by 134 to 317 ms | 9 | 0.56 / 0.50 |

Paired over the same 72 clips per microphone: phone 2 ahead by 43 to 80 ms against 134 to 317 ms -0.36 [-0.44,
-0.27] (second computer -0.37 [-0.44, -0.29]); against phone 3 ahead -0.40 [-0.49, -0.31] (-0.33 [-0.42, -0.25]).
Phone 3 ahead against the far gaps: +0.04 [+0.00, +0.09] (-0.03 [-0.10, +0.03]).
- **The harm is one-sided.** Two loudspeakers in different places cost nothing when the louder phone's copy comes
  first, even at a 67 ms lead, and collapse when the quieter phone's copy leads by 40 to 80 ms. Recovery is partial
  by 100 ms and complete from 130 ms.
- **An exact echo is milder and symmetric.** One loudspeaker playing its own copy delayed 20 to 180 ms loses about 0.2
  at every delay (0.23 to 0.31) and never collapses, as in the offline self-mixes.
- **Open:** in this pair the earlier copy is both phone 2 and the quieter copy. With phones 1 and 2 (equal level)
  the collapse also needed phone 2 first. Telling "phone 2" from "a weaker early copy" needs phone 3 against phone 1,
  or phone 2 turned up. The two-loudspeaker gaps cannot be set: start jitter spreads them over -150 to +320 ms.
