# Kinetics-400 Evaluation Protocol

This note accompanies Tables 11 and 12 and is intended for inclusion in the
table caption or a footnote.

## Test transform
- Uniform temporal sampling of `T` frames from each video.
- Bilinear resize to `H×W` (112×112 for the three 3D/factorized CNNs, native
  resolution for the transformer/SSM/mobile models).
- Center crop (no multi-crop test-time augmentation).
- Per-channel mean/std normalization following the official checkpoint card.

## View aggregation
- `1-clip` rows: single uniformly-sampled clip per video.
- `10-clip` rows: 10 uniformly-sampled clips per video; logits averaged across
  clips before Top-1/Top-5 computation.

## Reported accuracy vs. official checkpoint cards
The 10-clip Top-1 values in Table 11 (R3D-18 61.34%, MC3-18 62.11%,
R(2+1)D-18 65.58%) are below the published reference-card figures for these
checkpoints. The difference is attributable to the fixed uniform 10-clip
protocol used here (no multi-crop aggregation, no test-time augmentation,
single center crop) rather than to any modification of the checkpoints.
Absolute values are therefore intended for **controlled cross-model comparison
under identical protocol**, not for matching leaderboard numbers.

## Paired FP32/FP16 retention
Paired FP32-vs-FP16 retention (ΔTop-1) is computed per clip across the 10,000-
resample video-level bootstrap (seed 2026). Retention is reported only for the
three RGB CNN checkpoints; the five additional models in Table 12 were evaluated
in FP16 only to confirm functional accuracy and are not included in any paired
retention claim.