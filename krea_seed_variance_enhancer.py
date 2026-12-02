import re
import torch
import node_helpers
import logging
import math

# Adapted from SeedVarianceEnhancer v2.2 (ChangeTheConstants), MIT No Attribution License,
# via harukimix/KreaSeedVarianceEnhancer (k2-1.2.0), also MIT-0.
# Retuned for Krea 2 Turbo (8-step distilled, guidance_scale=0.0, Qwen3-VL 4B text encoder
# with multi-layer feature aggregation).
#
# Changes vs. the Z-Image build:
# * auto_strength_factor: noise scale self-calibrates to the measured embedding std.
# * noise_distribution: uniform (original) or gaussian, power-matched so the same
#   strength gives the same L2 perturbation with either distribution.
# * granularity: perturb scattered values (original) or whole tokens for more
#   "semantic" variations.
# * diagnostics STRING output: wire it to a Show Text node to see std / effective
#   strength / L2 perturbation without reading the console.
# * RNG isolation, vectorized single-pass padding scan, fp32 statistics,
#   interior-null protection, seed-overflow guard.
#
# Added in k2-1.3.0-protect (trigger-word blocklist):
# * protected_words: comma-separated words (LoRA triggers). The tokens of every match in
#   prompt_text get NO noise, wherever they sit in the prompt. This is added on top of
#   mask_starts_at / mask_percent.
# * protect_following_tokens: also protect N tokens after each match (a short descriptor).
# * clip + prompt_text: needed only to locate the words. Connect the same CLIP and the same
#   prompt string that feed CLIPTextEncode. Token positions are found by tokenizing prefixes
#   of the prompt, so no knowledge of the chat template is needed, only that the template
#   prefix is constant.

VERSION = "k2-1.3.0-protect (base: k2-1.2.0, SVE 2.2)"


def _first_token_list(tokenized):
    """ComfyUI clip.tokenize() returns {key: [batch, ...]} with batch = [(id, weight, ...), ...].
    Return the concatenated token entries of the first key."""
    if not isinstance(tokenized, dict) or not tokenized:
        return []
    batches = next(iter(tokenized.values()))
    out = []
    for b in batches:
        out.extend(list(b))
    return out


def _entry_id(e):
    if isinstance(e, (tuple, list)):
        e = e[0]
    return e if isinstance(e, int) else None


def _tok_len(clip, text):
    return len(_first_token_list(clip.tokenize(text)))


def find_protected_positions(clip, text, words_csv, following):
    """Return (sorted list of embedding token positions, info string).
    Position = index in the conditioning sequence (template prefix included)."""
    words = [w.strip() for w in (words_csv or "").split(",") if w.strip()]
    if not words:
        return [], "protected_words: none"
    if clip is None or not text:
        return [], "protected_words: SKIPPED (connect clip and prompt_text to locate the words)"

    try:
        n_empty = _tok_len(clip, "")
        n_full = _tok_len(clip, text)
        if n_full <= n_empty:
            return [], ("protected_words: SKIPPED (tokenizer pads to a fixed length or returned no text tokens; "
                        f"empty={n_empty} full={n_full})")

        # Template prefix length P = common prefix of two different tiny prompts.
        ids_a = [_entry_id(e) for e in _first_token_list(clip.tokenize("a"))]
        ids_b = [_entry_id(e) for e in _first_token_list(clip.tokenize("b"))]
        P = 0
        for x, y in zip(ids_a, ids_b):
            if x is not None and x == y:
                P += 1
            else:
                break

        positions = set()
        found = []
        for w in words:
            pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
            matches = list(pat.finditer(text))
            if not matches:
                found.append(f"{w}: not found in prompt_text")
                continue
            for m in matches:
                k_start = _tok_len(clip, text[:m.start()]) - n_empty
                k_end = _tok_len(clip, text[:m.end()]) - n_empty
                k_end += max(0, int(following))
                k_end = min(k_end, n_full - n_empty)
                lo, hi = P + max(0, k_start), P + k_end
                positions.update(range(lo, hi))
                found.append(f"{w}: tokens {lo}-{hi - 1}")
        info = (f"protected_words: template_prefix={P} text_tokens={n_full - n_empty} "
                f"protected_positions={len(positions)} | " + "; ".join(found))
        return sorted(positions), info
    except Exception as ex:  # never break generation because of the protection step
        return [], f"protected_words: SKIPPED (error while tokenizing: {ex})"


class KreaSeedVarianceEnhancer:

    @classmethod
    def INPUT_TYPES(s):
        # NOTE: new widgets are appended AFTER the old ones on purpose. ComfyUI restores
        # widgets_values positionally, so appending keeps workflows saved with older
        # versions of this node loading correctly (new widgets fall back to defaults).
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "randomize_percent": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 100.0, "step": 1, "tooltip": "Percentage of embedding values (or tokens, see granularity) that receive noise. Higher = more diversity, less prompt adherence."}),
                "auto_strength_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.05, "tooltip": "If > 0, noise scale = measured embedding std * factor (recommended for Krea 2 Turbo). Try 0.5 subtle / 1.0 balanced / 3+ strong. Set to 0 to use the manual 'strength' field instead."}),
                "strength": ("FLOAT", {"default": 20.0, "min": -0xFFFFFFFF, "max": 0xFFFFFFFF, "step": 0.00001, "tooltip": "Absolute noise scale. Only used when auto_strength_factor is 0."}),
                "noise_insert": (["noise on beginning steps", "noise on ending steps", "noise on all steps", "disabled"], {"tooltip": "Where the noisy embedding is used. 'beginning steps' perturbs the structure-deciding early steps, then restores the clean prompt. 'all steps' is strongest but worst for adherence/text."}),
                "steps_switchover_percent": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 99.0, "step": 1, "tooltip": "Where noisy/clean conditioning switch. Formula: (100/TOTAL_STEPS)*SWITCH_STEP. For 8-step Krea 2 Turbo: 25 ~ first 2 steps, 38 ~ first 3 steps."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "IMPORTANT: set this to 'randomize' or 'increment' to get DIFFERENT variations each run. If left 'fixed', every generation gets the SAME embedding noise and outputs stay similar."}),
                "mask_starts_at": (["beginning", "end"], {"tooltip": "Which end of the prompt is protected from noise."}),
                "mask_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 99.0, "step": 1, "tooltip": "Percentage of the prompt protected from noise. 'beginning'+'50' protects the first half."}),
                "log_to_console": ("BOOLEAN", {"default": False, "tooltip": f"Also print the diagnostics to the ComfyUI console. The same text is always available on the 'diagnostics' STRING output. Version {VERSION}."}),
                "noise_distribution": (["uniform", "gaussian"], {"tooltip": "Shape of the random noise. 'uniform' is the original behavior. 'gaussian' matches the bell-curve statistics of the embedding itself and tends to produce fewer broken outputs at the same strength. Both are power-matched: the same strength gives the same overall perturbation."}),
                "granularity": (["values", "tokens"], {"tooltip": "'values' scatters noise across individual embedding values (original behavior). 'tokens' perturbs whole tokens at once, producing more semantic variations (subjects/props/composition shift together). randomize_percent then selects tokens instead of values."}),
            },
            "optional": {
                "protected_words": ("STRING", {"default": "", "multiline": False, "tooltip": "Comma-separated trigger words, e.g. 'Ascert, Raya, Moordeb'. Their tokens never receive noise, wherever they appear in prompt_text. Needs clip and prompt_text."}),
                "protect_following_tokens": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1, "tooltip": "Also protect this many tokens after each matched word (for a short descriptor such as a position or pose)."}),
                "clip": ("CLIP", {"tooltip": "The same CLIP that feeds CLIPTextEncode. Used only to find token positions of protected_words."}),
                "prompt_text": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "The same prompt string that feeds CLIPTextEncode."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "diagnostics")
    FUNCTION = "randomize_conditioning"
    CATEGORY = "advanced/conditioning"

    # ---- padding / statistics helpers -------------------------------------------------

    def tensor_first_null_sequence(self, tensor, eps=1e-6):
        # Vectorized single pass (no per-token GPU syncs on long conditioning).
        first_null = -1
        last_nonnull = -1
        null_sequences = [1] * tensor.size(1)
        if tensor.dim() == 3:
            nonnull = (tensor.abs() >= eps).any(dim=-1).any(dim=0)  # [seq] True = real token
            null_sequences = nonnull.int().tolist()
            null_idx = torch.nonzero(~nonnull).flatten()
            real_idx = torch.nonzero(nonnull).flatten()
            first_null = null_idx[0].item() if null_idx.numel() else -1
            last_nonnull = real_idx[-1].item() if real_idx.numel() else -1
        return (first_null, last_nonnull, null_sequences)

    # ---- main -------------------------------------------------------------------------

    def randomize_conditioning(self, conditioning, randomize_percent, auto_strength_factor, strength,
                               noise_insert, steps_switchover_percent, seed, mask_starts_at, mask_percent,
                               log_to_console, noise_distribution="uniform", granularity="values",
                               protected_words="", protect_following_tokens=0, clip=None, prompt_text=None):
        steps_switchover_percent = max(1, min(99, steps_switchover_percent)) / 100
        randomize_percent = max(1, min(100, randomize_percent)) / 100
        mask_percent = max(0, min(99, mask_percent)) / 100

        def bail(msg):
            if log_to_console:
                logging.warning(f"KreaSeedVarianceEnhancer: {msg}")
            return (conditioning, f"[KreaSeedVarianceEnhancer {VERSION}]\n{msg}")

        if len(conditioning) < 1 or len(conditioning[0]) < 2 or (len(conditioning) == 2 and len(conditioning[1]) < 2):
            return bail("received an empty conditioning; passed through unchanged.")
        if noise_insert == "disabled":
            return bail("disabled (noise_insert=disabled); passed through unchanged.")
        if auto_strength_factor <= 0 and strength == 0:
            return bail("disabled (auto_strength_factor and strength are both 0); passed through unchanged.")
        if len(conditioning) > 2 and log_to_console:
            logging.warning("KreaSeedVarianceEnhancer will only use the first two embeddings from this conditioning.")

        # Select the embedding to work with.
        if len(conditioning) == 1:
            t = [conditioning[0][0], conditioning[0][1].copy()]
            t_other = [conditioning[0][0], conditioning[0][1].copy()]
        else:
            if noise_insert == "noise on beginning steps":
                t = [conditioning[0][0], conditioning[0][1].copy()]
                t_other = [conditioning[1][0], conditioning[1][1].copy()]
            elif noise_insert == "noise on ending steps":
                t = [conditioning[1][0], conditioning[1][1].copy()]
                t_other = [conditioning[0][0], conditioning[0][1].copy()]
            else:
                tag0 = conditioning[0][1].get("SVH_tag")
                tag1 = conditioning[1][1].get("SVH_tag")
                if tag0 != "noisy" and tag1 == "noisy":
                    t = [conditioning[1][0], conditioning[1][1].copy()]
                    t_other = [conditioning[1][0], conditioning[1][1].copy()]
                else:
                    t = [conditioning[0][0], conditioning[0][1].copy()]
                    t_other = [conditioning[0][0], conditioning[0][1].copy()]

        if not isinstance(t[0], torch.Tensor):
            return bail("received a conditioning with no Tensor; passed through unchanged.")

        emb = t[0]

        # Scan padding ONCE and reuse everywhere below.
        first_null, last_nonnull, null_sequences = self.tensor_first_null_sequence(emb)
        if last_nonnull != -1 and last_nonnull < emb.size(1) - 1:
            sl, real_tokens, has_padding = slice(0, last_nonnull + 1), last_nonnull + 1, True
        else:
            sl, real_tokens, has_padding = slice(0, emb.size(1)), emb.size(1), False

        # Statistics in fp32: bf16 std is off by ~1-2%, which would skew auto strength.
        measured_std = torch.std(emb[:, sl, :].float()).item()

        # Effective noise scale.
        reset_seed = True
        if auto_strength_factor > 0:
            effective_strength = measured_std * auto_strength_factor
        else:
            effective_strength = strength
            if int(effective_strength / 1000000000) == 1:
                effective_strength -= 1000000000
                reset_seed = False

        if measured_std < 1e-4 and log_to_console:
            logging.warning(f"KreaSeedVarianceEnhancer: measured embedding std is near zero ({measured_std:.6g}). "
                            f"Noise will be negligible. Check that a real prompt is connected, or switch to manual strength.")

        # Locate the protected trigger words (token positions in the conditioning sequence).
        protected_positions, protect_info = find_protected_positions(
            clip, prompt_text, protected_words, protect_following_tokens)
        protected_positions = [p for p in protected_positions if 0 <= p < emb.size(1)]

        # Generate noise with an isolated RNG so the sampler's noise is never disturbed.
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(seed)
            if noise_distribution == "gaussian":
                # Power-matched to uniform: uniform(-s, s) has std = s/sqrt(3), so use that
                # as sigma. Same strength -> same L2 perturbation with either distribution.
                noise = torch.randn_like(emb) * (effective_strength / math.sqrt(3.0))
            else:
                noise = torch.rand_like(emb) * 2 * effective_strength - effective_strength
            if reset_seed:
                torch.manual_seed((seed + 1) % (1 << 64))  # widget max is 2**64-1; +1 would overflow

            if granularity == "tokens":
                # Select whole tokens; every value in a selected token gets noise.
                token_pick = torch.bernoulli(torch.ones(emb.size(0), emb.size(1), 1,
                                                        device=emb.device, dtype=emb.dtype) * randomize_percent).bool()
                noise_mask = token_pick.expand(-1, -1, emb.size(2))
            else:
                noise_mask = torch.bernoulli(torch.ones_like(emb) * randomize_percent).bool()
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

        # Protect interior null rows, the mask_percent region and the protected trigger words.
        if mask_percent > 0 or first_null > -1 or protected_positions:
            seq_len = real_tokens
            if mask_starts_at == "end":
                mask_start = seq_len - int(seq_len * mask_percent)
                mask_end = emb.size(1)
            else:
                mask_start = 0
                mask_end = int(seq_len * mask_percent)
            idx = torch.arange(emb.size(1), device=emb.device)
            seq_protect = (idx >= mask_start) & (idx < mask_end)  # [seq]
            if protected_positions:
                word_idx = torch.tensor(protected_positions, device=emb.device, dtype=torch.long)
                seq_protect[word_idx] = True
            if first_null > -1:
                null_mask_tensor = ~torch.tensor(null_sequences, device=emb.device, dtype=torch.bool)
                seq_protect = seq_protect | null_mask_tensor
            prompt_mask = seq_protect.view(1, -1, 1).expand(emb.size(0), -1, emb.size(2))
            noise_mask = noise_mask & (~prompt_mask)

        modified_noise = noise * noise_mask
        noisy_tensor = emb + modified_noise

        # Diagnostics (always built for the STRING output; console printing is optional).
        real = emb[:, sl, :].float()
        real_noise = modified_noise[:, sl, :].float()
        noised_frac = noise_mask[:, sl, :].float().mean().item()
        base_norm = real.norm().item()
        l2_pct = (real_noise.norm().item() / base_norm * 100.0) if base_norm > 0 else 0.0

        diag_lines = [
            f"[KreaSeedVarianceEnhancer {VERSION}]",
            f"shape={tuple(emb.shape)} real_tokens={real_tokens}/{emb.size(1)} padding_detected={has_padding}",
            f"embedding_std(real)={measured_std:.6f} effective_strength={effective_strength:.6f} (manual range {measured_std/10:.4f}-{measured_std*10:.4f})",
            f"distribution={noise_distribution} granularity={granularity}",
            f"values_noised(real)={noised_frac*100:.1f}% L2_perturbation(real)={l2_pct:.2f}% seed={seed}",
            protect_info,
        ]
        if protected_words and protected_positions:
            diag_lines.append(f"protected token positions (check they cover your triggers): {protected_positions}")
        if l2_pct < 1.0:
            diag_lines.append("-> L2 perturbation < 1%. Noise is very weak: raise auto_strength_factor (e.g. 3-5).")
        else:
            diag_lines.append("-> If outputs do not change: check wiring reaches the sampler, and that this node's seed randomizes between runs.")
        diagnostics = "\n".join(diag_lines)
        if log_to_console:
            for line in diag_lines:
                logging.info(" " + line if not line.startswith("[") else line)

        noisy_embedding = [[noisy_tensor, t[1]]]
        other_embedding = [t_other]

        if noise_insert == "noise on beginning steps":
            new_conditioning = node_helpers.conditioning_set_values(noisy_embedding, {"start_percent": 0.0, "end_percent": steps_switchover_percent, "SVH_tag": "noisy"})
            new_conditioning += node_helpers.conditioning_set_values(other_embedding, {"start_percent": steps_switchover_percent, "end_percent": 1.0})
        elif noise_insert == "noise on ending steps":
            new_conditioning = node_helpers.conditioning_set_values(other_embedding, {"start_percent": 0.0, "end_percent": steps_switchover_percent})
            new_conditioning += node_helpers.conditioning_set_values(noisy_embedding, {"start_percent": steps_switchover_percent, "end_percent": 1.0, "SVH_tag": "noisy"})
        else:
            if "start_percent" in noisy_embedding[0][1]:
                del noisy_embedding[0][1]["start_percent"]
            if "end_percent" in noisy_embedding[0][1]:
                del noisy_embedding[0][1]["end_percent"]
            return (noisy_embedding, diagnostics)

        return (new_conditioning, diagnostics)


NODE_CLASS_MAPPINGS = {
    "KreaSeedVarianceEnhancer": KreaSeedVarianceEnhancer
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KreaSeedVarianceEnhancer": "Seed Variance Enhancer - Krea 2 Turbo"
}
