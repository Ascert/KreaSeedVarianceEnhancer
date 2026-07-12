# Changelog

All notable changes to **Seed Variance Enhancer - Krea 2 Turbo**.
Based on [SeedVarianceEnhancer v2.2](https://github.com/ChangeTheConstants/SeedVarianceEnhancer) by ChangeTheConstants (MIT-0).

## [1.2.0] - 2026-07-03

### Added
- **`diagnostics` STRING output** — a second node output carrying the same report as
  `log_to_console` (embedding std, effective strength, real-token count, % values
  noised, L2 perturbation, hints). Wire it to a Show Text node to verify the effect
  without opening the console.
- **`noise_distribution` (uniform / gaussian)** — gaussian bell-curve noise matches the
  embedding's own statistics and tends to produce fewer broken outputs at the same
  strength. Power-matched to uniform: the same strength yields the same overall
  perturbation with either distribution.
- **`granularity` (values / tokens)** — `tokens` perturbs whole tokens (≈ words) at
  once for more semantic variations (subjects, props, and composition shift together).
  With `tokens`, `randomize_percent` selects tokens instead of values.

### Compatibility
- New widgets are appended after existing ones; workflows saved with older versions
  load unchanged (new widgets fall back to defaults).
- Output at default settings (uniform / values) is bit-identical to 1.1.2.

## [1.1.2] - 2026-07-03

### Fixed
- **Crash at maximum seed** — seed = 2⁶⁴−1 (the widget max) overflowed in the internal
  `seed + 1` call to `torch.manual_seed`. Now wrapped modulo 2⁶⁴.
- **Padding scan performance** — replaced the per-token Python loop (a GPU-sync storm on
  long conditioning) with a vectorized single pass, and removed a duplicate scan per
  execution.
- **fp16/bf16 statistics accuracy** — std and L2 diagnostics are now computed in fp32;
  bf16 std was off by ~1–2%, skewing the auto-calibrated strength.
- **Interior null rows** — null tokens in the middle of the prompt are now protected
  from noise even when there is no trailing padding.

## [1.1.1] - 2026-06-27

### Changed
- Tuned defaults for Krea 2 Turbo based on user testing: `auto_strength_factor`
  1.5 → **1.0** (with `steps_switchover_percent` 25 and `randomize_percent` 50).

## [1.1.0] - 2026-06-26

### Added
- **Verbose diagnostics** in `log_to_console`: real-token count, effective strength,
  % of values noised, and the relative **L2 perturbation** of the real region — the key
  numbers for debugging weak/no variation.
- **RNG isolation** — the global torch RNG state is saved and restored around noise
  generation, so the node never disturbs the sampler's own noise.
- Warning when the measured embedding std is near zero.

### Changed
- Default `steps_switchover_percent` 20 → 25 (~first 2 of 8 steps).

## [1.0.0] - 2026-06-26

Initial adaptation of SeedVarianceEnhancer v2.2 for **Krea 2 Turbo** (8-step distilled,
guidance_scale = 0, Qwen3-VL 4B text encoder).

### Added
- **`auto_strength_factor`** — noise scale self-calibrates to the measured embedding
  std (`effective_strength = std × factor`), so the right strength transfers across
  text encoders instead of requiring a hand-tuned absolute value.
- Tolerant padding detection (near-zero rows, not only exact zeros).

### Fixed (vs. upstream v2.2)
- "noise on all steps" no longer raises `KeyError` on conditioning that lacks the
  internal `SVH_tag` key.
