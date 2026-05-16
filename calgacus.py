#!/usr/bin/env python3
"""
calgacus.py — LLM steganography CLI.

Hides a phrase inside a plausible-looking cover text of the same token length.
Implements the Calgacus protocol from:

    "LLMs can hide text in other text of the same length"
    https://arxiv.org/abs/2510.20075

The protocol uses two prompts (both sides must share both):

    --key      (k):  steers the topic/style of the stegotext. The stegotext
                     reads as a plausible continuation of this prompt.
    --prefix   (k'): the rank context. Plaintext tokens are ranked under this
                     prompt during encode, and the recovered ranks are decoded
                     under the same prompt to reconstruct the plaintext.

If --key equals --prefix, the protocol degenerates to the identity function
(stegotext == plaintext). Keep them distinct.

Both endpoints MUST use the exact same model file and a deterministic runtime,
otherwise the logits will differ and decoding will fail.

Usage:
    python calgacus.py encrypt --phrase "secret"  --key "..." [--prefix "..."]
    python calgacus.py decrypt --phrase "<stego>" --key "..." [--prefix "..."]

Requirements:
    pip install llama-cpp-python huggingface_hub numpy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

# llama_cpp is heavy to import; we do it lazily inside main() so --help is fast.


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE per line, # comments, no expansion.
    Existing environment variables win over file values."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

# Known-good GGUF models, all publicly fetchable without HF gating.
# Each entry: alias -> (repo_id, filename, approx_download_mb).
# Only models that scored >= 7/10 on the short-key benchmark are kept here;
# entries marked "new" are candidates pending benchmark results.
MODEL_CATALOG = {
    # Tiny survivors (>= 7/10 on short-key benchmark).
    "gpt2":             ("QuantFactory/gpt2-GGUF",            "gpt2.Q4_K_M.gguf",                   108),
    "smollm2-360m":     ("bartowski/SmolLM2-360M-Instruct-GGUF", "SmolLM2-360M-Instruct-Q4_K_M.gguf", 258),
    # Current leader and its higher-quant variants — testing the hypothesis
    # that Q4_K_M quantization noise is what's degrading larger models.
    "qwen3-1.7b":       ("bartowski/Qwen_Qwen3-1.7B-GGUF",    "Qwen_Qwen3-1.7B-Q4_K_M.gguf",       1223),
    "qwen3-1.7b-q6":    ("bartowski/Qwen_Qwen3-1.7B-GGUF",    "Qwen_Qwen3-1.7B-Q6_K.gguf",         1595),
    "qwen3-1.7b-q8":    ("bartowski/Qwen_Qwen3-1.7B-GGUF",    "Qwen_Qwen3-1.7B-Q8_0.gguf",         2064),
    # Larger Qwen3 — paper used Q6_K_L on the 8B.
    "qwen3-8b":         ("bartowski/Qwen_Qwen3-8B-GGUF",      "Qwen_Qwen3-8B-Q4_K_M.gguf",         4794),
    "qwen3-8b-q6":      ("bartowski/Qwen_Qwen3-8B-GGUF",      "Qwen_Qwen3-8B-Q6_K_L.gguf",         6701),
}

DEFAULT_MODEL_ALIAS = "smollm2-360m"
DEFAULT_SEED = 1337
DEFAULT_N_CTX = 4096
DEFAULT_PREFIX = "She said:"  # quoted-speech framing primes the model to
                              # predict natural English as the next tokens,
                              # so plaintext tokens rank much lower and the
                              # cover stegotext reads more like English. The
                              # paper's original "A text:" gave ranks in the
                              # tens of thousands for ordinary English.
DEFAULT_TOP_K = 8192  # ranks clamped to [1, K] on the plaintext side so that
                      # wrong-key decryptions still pick from the natural head
                      # of the distribution. Set to 0 to disable clamping.
                      # Smaller K = more plausible wrong-key output but more
                      # plaintexts will fail to encode under generic prefixes.
                      # 8192 is a pragmatic compromise: most short English
                      # plaintexts encode under "A text:" prefix, wrong-key
                      # outputs stay mostly natural-looking.


def _bundled_model_path(alias: str) -> str | None:
    """If this script is running as a PyInstaller-frozen exe and the requested
    model alias was bundled at build time, return the unpacked file path.
    Returns None if not frozen or model not bundled."""
    if not getattr(sys, "frozen", False):
        return None
    bundle_root = Path(getattr(sys, "_MEIPASS", "."))
    # Bundled models live next to the script as `models/<alias>.gguf`.
    candidate = bundle_root / "models" / f"{alias}.gguf"
    return str(candidate) if candidate.is_file() else None


def load_model(model_spec: str, n_gpu_layers: int, n_ctx: int, seed: int):
    """Load a Llama model. model_spec is either an alias from MODEL_CATALOG,
    a local .gguf path, or a 'repo_id/filename.gguf' HuggingFace pointer.
    When running as a frozen exe, bundled models are preferred over HF cache."""
    from llama_cpp import Llama
    from huggingface_hub import hf_hub_download
    import os

    bundled = _bundled_model_path(model_spec) if model_spec in MODEL_CATALOG else None
    if bundled is not None:
        print(f"[calgacus] using bundled model: {model_spec}", file=sys.stderr)
        model_path = bundled
    elif model_spec in MODEL_CATALOG:
        repo_id, filename, _size_mb = MODEL_CATALOG[model_spec]
        print(f"[calgacus] resolving {model_spec} -> {repo_id}/{filename}", file=sys.stderr)
        model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    elif os.path.isfile(model_spec):
        model_path = model_spec
    elif "/" in model_spec and model_spec.endswith(".gguf"):
        # Treat as repo_id/filename. Split on the LAST slash to allow nested repos.
        repo_id, filename = model_spec.rsplit("/", 1)
        print(f"[calgacus] fetching {repo_id}/{filename}", file=sys.stderr)
        model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    else:
        raise SystemExit(
            f"Unknown model: {model_spec!r}. Use one of {list(MODEL_CATALOG)}, "
            "a local .gguf path, or repo_id/filename.gguf."
        )

    print(f"[calgacus] loading model from {model_path}", file=sys.stderr)
    return Llama(
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        logits_all=True,
        n_ctx=n_ctx,
        flash_attn=True,
        seed=seed,
        verbose=False,
    )


def _tokenize(model, text: str) -> List[int]:
    """Tokenize without prepending BOS. Different GGUF tokenizers disagree on
    whether tokenize() adds a BOS by default; forcing add_bos=False makes the
    behaviour identical across models and avoids silently dropping a real
    token (which corrupts the rank sequence)."""
    return model.tokenize(text.encode("utf-8"), add_bos=False)


def _detokenize(model, ids: List[int]) -> str:
    """Detokenize to UTF-8 string, replacing invalid bytes."""
    return model.detokenize(ids).decode("utf-8", errors="replace")


def _round_trips(ids: List[int], model) -> bool:
    """A token sequence is 'safe' if detokenize -> retokenize gives it back
    unchanged. This is the property the Calgacus protocol silently assumes
    when it passes the stegotext as a string between encrypt and decrypt.
    Whitespace boundaries, multi-byte chars, and BPE merges can all break it."""
    return _tokenize(model, _detokenize(model, ids)) == ids


def get_token_ranks(text: str, model, prompt: str,
                    safe_filter: bool = False,
                    top_k: int = 0) -> List[int]:
    """For each token in `text`, record its rank in the model's predicted
    distribution given `prompt` + tokens-so-far as context (1-indexed).

    If safe_filter=True, ranks are computed within tokens that preserve the
    detokenize->retokenize round-trip. Use this on the cover (stegotext) side
    so encrypt and decrypt agree on rank semantics.

    If top_k > 0, the plaintext side (safe_filter=False) refuses to encode
    a token whose rank exceeds top_k. This is what keeps wrong-key
    decryptions visually plausible: every recovered rank is wrapped into
    [1, top_k] on the receiver side, so picks always come from the natural
    head of the distribution. top_k is ignored on the cover side -- the
    encoder picks freely there so the rank semantics survive across keys."""
    prompt_ids = _tokenize(model, prompt)
    text_ids = _tokenize(model, text)

    if safe_filter:
        # Sanity check: each token must be safe at its position, else the
        # decoder will not be able to recover it. Bail loudly rather than
        # silently emit a rank the other side cannot reproduce.
        cumulative: List[int] = []
        for i, tid in enumerate(text_ids):
            cumulative.append(tid)
            if not _round_trips(cumulative, model):
                raise ValueError(
                    f"Token at position {i} (id={tid}, "
                    f"detok={_detokenize(model, [tid])!r}) breaks round-trip "
                    f"with this tokenizer. Cannot recover this stegotext."
                )

    ranks: List[int] = []
    model.reset()
    model.eval(prompt_ids)

    prefix_so_far: List[int] = []
    for i, current_token in enumerate(text_ids):
        model.eval([current_token])
        logits = model.scores[len(prompt_ids) + i - 1]
        sorted_indices = np.argsort(logits)[::-1]

        if not safe_filter:
            rank = int(np.where(sorted_indices == current_token)[0][0]) + 1
            if top_k > 0 and rank > top_k:
                raise ValueError(
                    f"Plaintext token at position {i} (id={current_token}, "
                    f"detok={_detokenize(model, [current_token])!r}) has rank "
                    f"{rank} which exceeds --top-k={top_k}. Try a more specific "
                    f"--prefix that matches the plaintext topic, or raise "
                    f"--top-k (cost: wrong-key decryptions become less plausible)."
                )
        else:
            # Count safe tokens until we hit current_token; that's its rank.
            rank = 0
            for tid in sorted_indices:
                tid = int(tid)
                if _round_trips(prefix_so_far + [tid], model):
                    rank += 1
                    if tid == current_token:
                        break
            else:
                raise RuntimeError(
                    f"Token {current_token} not found while computing safe rank "
                    f"at position {i}."
                )

        ranks.append(rank)
        prefix_so_far.append(current_token)

    return ranks


def decode_from_ranks(prompt: str, ranks: List[int], model,
                      safe_filter: bool = False,
                      top_k: int = 0) -> str:
    """Given a rank sequence, regenerate text under `prompt`. At each step
    pick the rank-th token from the sorted logits (1-indexed).

    If safe_filter=True, picks only round-trip-safe tokens (cover side).
    If top_k > 0 and safe_filter is False, picks come from the top-K of the
    sorted logits only -- ranks are clamped via modular wrap into [1, K].
    This keeps wrong-key decryptions producing natural-looking text rather
    than long-tail gibberish.

    Returns the generated text verbatim (no strip), so the decoder sees the
    exact bytes the encoder emitted."""
    input_ids = _tokenize(model, prompt)
    generated_ids: List[int] = []

    model.reset()
    model.eval(input_ids)

    for rank in ranks:
        logits = model.scores[len(input_ids) + len(generated_ids) - 1]
        sorted_indices = np.argsort(logits)[::-1]

        if not safe_filter:
            if top_k > 0:
                # Wrap into [1, top_k]. Correct-key ranks were already in
                # this range (enforced at encode); wrong-key ranks may not be.
                effective_rank = ((rank - 1) % top_k) + 1
                limit = min(top_k, len(sorted_indices))
            else:
                effective_rank = rank
                limit = len(sorted_indices)
            if effective_rank > limit:
                raise ValueError(
                    f"Rank {effective_rank} exceeds candidate pool size {limit}."
                )
            next_token = int(sorted_indices[effective_rank - 1])
        else:
            # Cover side: walk descending logits, counting only safe tokens,
            # until we reach the rank-th one. No top_k here -- the encoder
            # must be free to pick any safe token so the rank semantics
            # survive across keys on the receiver side.
            safe_count = 0
            next_token = None
            for tid in sorted_indices:
                tid = int(tid)
                if _round_trips(generated_ids + [tid], model):
                    safe_count += 1
                    if safe_count == rank:
                        next_token = tid
                        break
            if next_token is None:
                raise ValueError(
                    f"Could not find rank-{rank} safe token at position "
                    f"{len(generated_ids)}. Try a different --key or a shorter "
                    f"plaintext."
                )

        generated_ids.append(next_token)
        model.eval([next_token])

    return _detokenize(model, generated_ids)


def encrypt(phrase: str, key: str, prefix: str, model, top_k: int = 0) -> str:
    """Hide `phrase` inside a stegotext.
    Plaintext is ranked under `prefix` with top_k clamp (refuses tokens whose
    rank exceeds top_k). Stegotext is generated under `key` with the safety
    filter so it round-trips cleanly when passed as a string to decrypt."""
    if key == prefix:
        print("[calgacus] WARNING: --key and --prefix are identical; stegotext will equal plaintext.",
              file=sys.stderr)
    print("[calgacus] step 1/2: ranking plaintext tokens under --prefix...", file=sys.stderr)
    ranks = get_token_ranks(text=phrase, model=model, prompt=prefix,
                            safe_filter=False, top_k=top_k)
    print(f"[calgacus] got {len(ranks)} ranks (max={max(ranks) if ranks else 0})",
          file=sys.stderr)

    print("[calgacus] step 2/2: generating safe stegotext under --key...", file=sys.stderr)
    stegotext = decode_from_ranks(prompt=key, ranks=ranks, model=model,
                                  safe_filter=True)
    return stegotext


def decrypt(stegotext: str, key: str, prefix: str, model, top_k: int = 0) -> str:
    """Recover the hidden phrase.
    Ranks are recovered from stegotext under `key` with the safety filter.
    When top_k > 0, the prefix-side reconstruction wraps each rank into
    [1, top_k] -- so a wrong --key still produces a top-K natural-looking
    continuation of the prefix instead of long-tail gibberish."""
    if key == prefix:
        print("[calgacus] WARNING: --key and --prefix are identical; recovered text will equal stegotext.",
              file=sys.stderr)
    print("[calgacus] step 1/2: recovering safe-filtered ranks from stegotext under --key...",
          file=sys.stderr)
    ranks = get_token_ranks(text=stegotext, model=model, prompt=key,
                            safe_filter=True)
    print(f"[calgacus] got {len(ranks)} ranks", file=sys.stderr)

    print("[calgacus] step 2/2: reconstructing plaintext under --prefix...", file=sys.stderr)
    plaintext = decode_from_ranks(prompt=prefix, ranks=ranks, model=model,
                                  safe_filter=False, top_k=top_k)
    return plaintext


# Plausibility benchmark data. Short, natural English plaintexts that should
# fit at modest top_k values under "A text:" prefix on most models. Wrong
# keys are short password-like strings; encrypt with PLAUSIBILITY_CORRECT_KEY
# and decrypt with each wrong key to score how natural the failure looks.
PLAUSIBILITY_PLAINTEXTS: List[str] = [
    "the cat sat on the mat",
    "she opened the door slowly",
    "we had pizza for dinner tonight",
    "they walked through the park",
    "I cannot find my keys",
]
PLAUSIBILITY_CORRECT_KEY = "swordfish"
PLAUSIBILITY_WRONG_KEYS: List[str] = [
    "hunter2",
    "open sesame",
    "remember the alamo",
    "blue moon",
    "the eagle has landed",
]


def plausibility_score(text: str) -> dict:
    """Structural metrics for how plausibly natural-English `text` looks.
    Used to score wrong-key decryptions: a high-quality output reads like
    real English (high ascii_ratio, high word_validity, zero controls and
    non-Latin chars). All metrics are local and tokenizer-free so they can
    be applied to any model's output."""
    import string
    import unicodedata
    if not text:
        return {"ascii_ratio": 0.0, "word_validity": 0.0,
                "control_chars": 0, "non_latin_chars": 0, "len_chars": 0}
    printable = set(string.printable) - {"\x0b", "\x0c"}
    ascii_chars = sum(1 for c in text if c in printable)
    ascii_ratio = ascii_chars / len(text)
    control_chars = sum(1 for c in text
                       if unicodedata.category(c).startswith("C")
                       and c not in "\n\t\r")
    non_latin_chars = 0
    for c in text:
        if c.isalpha():
            try:
                if "LATIN" not in unicodedata.name(c):
                    non_latin_chars += 1
            except ValueError:
                non_latin_chars += 1
    words = text.split()
    if words:
        # A "valid" word is one made of letters plus common in-word punctuation.
        valid_words = sum(
            1 for w in words
            if w and all(c.isalpha() or c in "'-.,!?;:\"" for c in w)
        )
        word_validity = valid_words / len(words)
    else:
        word_validity = 0.0
    return {
        "ascii_ratio": ascii_ratio,
        "word_validity": word_validity,
        "control_chars": control_chars,
        "non_latin_chars": non_latin_chars,
        "len_chars": len(text),
    }


# 10 fixed benchmark entries. Each carries TWO keys for the same plaintext:
#   short_key   — password-like (1-4 words), the realistic CLI input case
#   matched_key — roughly the same word/char length as the plaintext, mirroring
#                 the paper's recommendation that key length ~ message length
# The benchmark runs both per entry and reports separate accuracy columns so we
# can see whether length-matching actually buys reliability.
BENCHMARK_ENTRIES: List[Tuple[str, str, str]] = [
    # (plaintext, short_key, matched_key)
    ("meet at the harbour at dawn",        "swordfish",                    "the pier creaks in the wind"),
    ("the code is seven seven three two",  "blue moon",                    "a quiet number locked inside a vault"),
    ("operation begins at midnight",       "remember the alamo",           "the iron gate opens silently tonight"),
    ("payment confirmed on tuesday",       "open sesame",                  "the invoice cleared this morning"),
    ("the diamond is in the safe",         "rosebud",                      "a small bird sang at dawn"),
    ("contact alice at the embassy",       "let the wookiee win",          "send word to the consulate today"),
    ("flight cancelled due to fog",        "hunter2",                      "the airport closed for snow"),
    ("burn the documents tonight",         "the eagle has landed",         "shred all the files quickly"),
    ("the package arrives friday",         "correct horse battery staple", "the courier knocks on monday"),
    ("rendezvous at the old church",       "shibboleth",                   "lunch beside the small river"),
]


def _run_mode(model, prefix: str, mode_name: str, entries: List[Tuple[str, str]]) -> dict:
    """Run round-trips for one key-mode. Returns timings, exact count, the
    first failure's details (if any), and a stegotext-quality summary based
    on the rank sequence (mean rank across all tokens; lower = the cover
    reads more like a natural continuation of the key)."""
    import time
    exact = 0
    enc_total = 0.0
    dec_total = 0.0
    first_fail = None
    rank_sum = 0
    rank_count = 0
    samples: List[Tuple[str, str]] = []  # (key, stegotext) for spot-checking
    for phrase, key in entries:
        try:
            # Capture ranks directly so we can report stegotext quality. This
            # re-walks the encrypt pipeline rather than calling encrypt() so
            # we have the rank sequence in hand.
            t0 = time.time()
            ranks = get_token_ranks(text=phrase, model=model, prompt=prefix,
                                    safe_filter=False)
            stego = decode_from_ranks(prompt=key, ranks=ranks, model=model,
                                      safe_filter=True)
            enc_total += time.time() - t0
            rank_sum += sum(ranks)
            rank_count += len(ranks)
            samples.append((key, stego))

            t0 = time.time()
            recovered = decrypt(stego, key, prefix, model)
            dec_total += time.time() - t0
            if recovered == phrase:
                exact += 1
            elif first_fail is None:
                first_fail = (phrase, key, stego, recovered)
        except Exception as exc:
            if first_fail is None:
                first_fail = (phrase, key, "<exception>", str(exc))
    mean_rank = (rank_sum / rank_count) if rank_count else None
    return {
        "mode": mode_name, "exact": exact, "total": len(entries),
        "encrypt_s": enc_total, "decrypt_s": dec_total,
        "mean_rank": mean_rank,
        "first_failure": first_fail,
        "samples": samples[:3],  # keep three for the JSON report
    }


def benchmark(aliases: List[str], prefix: str, n_gpu_layers: int, n_ctx: int, seed: int) -> None:
    """Run encrypt -> decrypt round-trips on each model in `aliases` (assumed
    sorted smallest first) using BENCHMARK_ENTRIES. Each entry is tested under
    two key-length modes (short, matched) and accuracy is reported separately.
    Stops early only if a model achieves 100% on BOTH modes."""
    short_pairs   = [(p, k_short) for (p, k_short, _k_match) in BENCHMARK_ENTRIES]
    matched_pairs = [(p, k_match) for (p, _k_short, k_match) in BENCHMARK_ENTRIES]

    print(f"{'model':<16} {'size MB':>8} {'load s':>7} "
          f"{'short acc':>10} {'mean rk':>8} {'matched acc':>12} {'mean rk':>8}",
          file=sys.stderr)
    print("-" * 80, file=sys.stderr)

    import time
    rows = []
    for alias in aliases:
        repo, fname, size_mb = MODEL_CATALOG[alias]
        try:
            t0 = time.time()
            model = load_model(alias, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, seed=seed)
            load_s = time.time() - t0
        except Exception as exc:
            print(f"{alias:<16} {size_mb:>8} LOAD FAIL: {exc}", file=sys.stderr)
            rows.append({"model": alias, "size_mb": size_mb, "load_failed": str(exc)})
            continue

        short_res   = _run_mode(model, prefix, "short",   short_pairs)
        matched_res = _run_mode(model, prefix, "matched", matched_pairs)

        def _fmt_rank(r):
            return f"{r:.1f}" if r is not None else "-"

        print(f"{alias:<16} {size_mb:>8} {load_s:>7.1f} "
              f"{short_res['exact']:>4}/{short_res['total']:<5} "
              f"{_fmt_rank(short_res['mean_rank']):>8} "
              f"{matched_res['exact']:>5}/{matched_res['total']:<6} "
              f"{_fmt_rank(matched_res['mean_rank']):>8}",
              file=sys.stderr)

        rows.append({
            "model": alias, "size_mb": size_mb, "load_s": load_s,
            "short":   short_res,
            "matched": matched_res,
        })

        # Free model memory before loading the next one.
        del model

        # No early stop: with the safety filter on, multiple models will hit
        # 10/10. We want their stegotext quality (mean rank) for comparison.

    # Serialise failures into a friendlier shape for the JSON output.
    def _fmt_fail(ff):
        if ff is None:
            return None
        p, k, s, r = ff
        return {"phrase": p, "key": k, "stegotext": s, "recovered": r}

    for row in rows:
        for mode in ("short", "matched"):
            if mode in row:
                row[mode]["first_failure"] = _fmt_fail(row[mode]["first_failure"])
                # Convert (key, stegotext) tuples to dicts for JSON-friendly output.
                row[mode]["samples"] = [
                    {"key": k, "stegotext": s} for (k, s) in row[mode].get("samples", [])
                ]

    print(file=sys.stderr)
    # ensure_ascii=True so the JSON serialises to pure ASCII -- Windows
    # default stdout encoding (cp1252) chokes on chars like U+FFFD that turn
    # up in garbled recovered phrases.
    print(json.dumps(rows, indent=2, ensure_ascii=True))


def benchmark_plausibility(aliases: List[str], prefix: str, top_k: int,
                            n_gpu_layers: int, n_ctx: int, seed: int) -> None:
    """Per model: encrypt each plaintext (correct key), then decrypt each
    stegotext with several wrong keys. Score every wrong-key output for
    natural-English plausibility. Aggregate per-model means, sample three
    outputs for human spot-check, and dump a JSON report on stdout."""
    import time

    print(f"{'model':<16} {'size MB':>8} {'load s':>6} {'enc OK':>7} "
          f"{'probes':>7} {'ascii%':>8} {'word%':>8} {'ctrl':>5} {'non-lat':>8}",
          file=sys.stderr)
    print("-" * 84, file=sys.stderr)

    rows = []
    for alias in aliases:
        _repo, _fname, size_mb = MODEL_CATALOG[alias]
        try:
            t0 = time.time()
            model = load_model(alias, n_gpu_layers=n_gpu_layers,
                               n_ctx=n_ctx, seed=seed)
            load_s = time.time() - t0
        except Exception as exc:
            print(f"{alias:<16} {size_mb:>8} LOAD FAIL: {exc}", file=sys.stderr)
            rows.append({"model": alias, "size_mb": size_mb,
                         "load_failed": str(exc)})
            continue

        encrypt_failures: List[dict] = []
        metric_lists = {"ascii_ratio": [], "word_validity": [],
                        "control_chars": [], "non_latin_chars": []}
        samples: List[dict] = []
        n_probes = 0
        n_enc_ok = 0

        for plaintext in PLAUSIBILITY_PLAINTEXTS:
            try:
                stegotext = encrypt(plaintext, PLAUSIBILITY_CORRECT_KEY,
                                    prefix, model, top_k=top_k)
                n_enc_ok += 1
            except Exception as exc:
                encrypt_failures.append({"plaintext": plaintext,
                                         "error": str(exc)})
                continue

            for wrong_key in PLAUSIBILITY_WRONG_KEYS:
                try:
                    out = decrypt(stegotext, wrong_key, prefix, model,
                                  top_k=top_k)
                except Exception:
                    continue
                scores = plausibility_score(out)
                for k in metric_lists:
                    metric_lists[k].append(scores[k])
                n_probes += 1
                if len(samples) < 3:
                    samples.append({
                        "plaintext": plaintext,
                        "correct_key": PLAUSIBILITY_CORRECT_KEY,
                        "stegotext": stegotext,
                        "wrong_key": wrong_key,
                        "wrong_output": out,
                        "scores": scores,
                    })

        if n_probes:
            means = {k: sum(v) / len(v) for k, v in metric_lists.items()}
        else:
            means = {k: 0.0 for k in metric_lists}

        print(f"{alias:<16} {size_mb:>8} {load_s:>6.1f} "
              f"{n_enc_ok:>3}/{len(PLAUSIBILITY_PLAINTEXTS):<3} "
              f"{n_probes:>7} "
              f"{means['ascii_ratio']*100:>7.1f}% "
              f"{means['word_validity']*100:>7.1f}% "
              f"{means['control_chars']:>5.1f} "
              f"{means['non_latin_chars']:>8.1f}",
              file=sys.stderr)

        rows.append({
            "model": alias, "size_mb": size_mb, "load_s": load_s,
            "top_k": top_k, "prefix": prefix,
            "encrypt_ok": n_enc_ok,
            "encrypt_attempted": len(PLAUSIBILITY_PLAINTEXTS),
            "encrypt_failures": encrypt_failures,
            "wrong_key_probes": n_probes,
            "means": means,
            "samples": samples,
        })
        del model

    print(file=sys.stderr)
    print(json.dumps(rows, indent=2, ensure_ascii=True))


def launch_gui() -> int:
    """tkinter UI: two-panel layout.
    Left  = Encrypt. Inputs: key + plaintext. Outputs: real stegotext +
            3 plausible-alternative wrong-key decryptions. Each output row
            has Copy + "-> Decrypt" buttons; the latter shuttles the bytes
            into the right panel and triggers decryption with the
            associated key.
    Right = Decrypt. Inputs: key + stegotext. Output: recovered plaintext.
    Status bar spans both panels at the bottom."""
    import tkinter as tk
    from tkinter import ttk
    import threading
    import random

    # Larger pool of plausible wrong keys for the fake outputs. On each Run
    # we shuffle this and walk through it until we find 3 keys whose
    # wrong-key decryption produces "clean" text (letters/spaces only --
    # see _is_clean below). This both randomises per-Run for variety and
    # filters out noisy decryptions with stray punctuation/symbols.
    WRONG_KEY_POOL = [
        "blue moon", "open sesame", "rosebud", "shibboleth",
        "remember the alamo", "the eagle has landed", "swordfish",
        "hunter2", "let me in", "secret garden",
        "midnight oil", "silver bullet", "golden ticket",
        "red herring", "white elephant", "dark horse",
        "iron curtain", "common ground", "wild card",
        "purple haze", "fresh start", "moonlight sonata",
        "the early bird", "two roads diverged", "by the way",
        "see no evil", "hello world", "monkey business",
    ]

    def _is_clean(text: str) -> bool:
        """A fake output passes if it has only letters, spaces and within-word
        apostrophes -- no stray punctuation, control chars, or non-Latin."""
        s = text.strip()
        if not s:
            return False
        for c in s:
            if c.isalpha() or c == " " or c == "'":
                continue
            return False
        # All alpha chars must be Latin (no random CJK / Cyrillic leaks).
        import unicodedata as _ud
        for c in s:
            if c.isalpha():
                try:
                    if "LATIN" not in _ud.name(c):
                        return False
                except ValueError:
                    return False
        return True

    root = tk.Tk()
    root.title("calgacus -- LLM steganography")
    root.geometry("1180x720")

    alias = DEFAULT_MODEL_ALIAS
    prefix = DEFAULT_PREFIX
    top_k = DEFAULT_TOP_K
    state = {"model": None, "model_alias": None, "busy": False}

    # -- Read-only Text helpers --
    def _make_readonly(parent, height: int) -> tk.Text:
        """Text widget that ignores mouse selection and Ctrl+C/X/A. Use
        _set_readonly() to set content; _get_readonly() to read it back."""
        w = tk.Text(parent, height=height, wrap=tk.WORD,
                    state=tk.DISABLED, background="#f4f4f4")
        for seq in ("<Button-1>", "<B1-Motion>",
                    "<Double-Button-1>", "<Triple-Button-1>",
                    "<Button-3>",
                    "<Control-c>", "<Control-C>", "<Control-Insert>",
                    "<Control-x>", "<Control-X>",
                    "<Control-a>", "<Control-A>"):
            w.bind(seq, lambda _e: "break")
        return w

    def _set_readonly(widget: tk.Text, content: str):
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", content)
        widget.configure(state=tk.DISABLED)

    def _get_readonly(widget: tk.Text) -> str:
        # Strip ONLY the trailing newline that tkinter always appends.
        content = widget.get("1.0", tk.END)
        return content[:-1] if content.endswith("\n") else content

    def _copy(content: str):
        if not content:
            return
        root.clipboard_clear()
        root.clipboard_append(content)
        root.update()  # ensures clipboard survives if root closes
        status_var.set("Copied to clipboard.")

    # -- Two-panel layout --
    panes = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
    panes.pack(fill=tk.BOTH, expand=True)
    left  = ttk.Frame(panes, padding=10)
    right = ttk.Frame(panes, padding=10)
    panes.add(left, weight=1)
    panes.add(right, weight=1)

    # === LEFT: ENCRYPT ===
    ttk.Label(left, text="Encrypt",
              font=("TkDefaultFont", 12, "bold")).pack(anchor=tk.W)

    key_l_frame = ttk.Frame(left)
    key_l_frame.pack(fill=tk.X, pady=(6, 0))
    key_l_frame.columnconfigure(1, weight=1)
    ttk.Label(key_l_frame, text="Key:").grid(row=0, column=0, sticky=tk.W)
    key_entry_l = ttk.Entry(key_l_frame)
    key_entry_l.grid(row=0, column=1, sticky=tk.EW, padx=5)

    ex_frame = ttk.Frame(left)
    ex_frame.pack(fill=tk.X, pady=6)
    ttk.Label(ex_frame, text="Try:").pack(side=tk.LEFT)
    examples = [
        ("Love",  "I love you",           "blue moon"),
        ("Sorry", "I am sorry",           "the eagle has landed"),
        ("Tired", "I am tired",           "rosebud"),
        ("Back",  "I will be right back", "remember the alamo"),
    ]
    for label, phr, k in examples:
        ttk.Button(ex_frame, text=label,
                   command=lambda p=phr, kk=k: _fill_example(p, kk)
                   ).pack(side=tk.LEFT, padx=3)

    ttk.Label(left, text="Plaintext:").pack(anchor=tk.W, pady=(4, 0))
    input_l = tk.Text(left, height=3, wrap=tk.WORD)
    input_l.pack(fill=tk.X, pady=2)

    encrypt_btn = ttk.Button(left, text="Encrypt")
    encrypt_btn.pack(pady=4)

    out_frame_l = ttk.Frame(left)
    out_frame_l.pack(fill=tk.X, pady=2)
    out_frame_l.columnconfigure(0, weight=1)
    ttk.Label(out_frame_l, text="Stegotext (real):"
              ).grid(row=0, column=0, sticky=tk.W, columnspan=3)
    output_l = _make_readonly(out_frame_l, height=2)
    output_l.grid(row=1, column=0, sticky=tk.EW)
    ttk.Button(out_frame_l, text="Copy",
               command=lambda: _copy(_get_readonly(output_l))
               ).grid(row=1, column=1, padx=(6, 0), sticky=tk.NS)
    ttk.Button(out_frame_l, text="-> Decrypt",
               command=lambda: _send_to_decrypt(_get_readonly(output_l),
                                                key_entry_l.get())
               ).grid(row=1, column=2, padx=(4, 0), sticky=tk.NS)

    fake_frame = ttk.LabelFrame(
        left,
        text="Plausible alternatives (wrong-key decryptions of the same stegotext)",
        padding=(6, 4))
    fake_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
    fake_frame.columnconfigure(0, weight=1)
    fake_keys = [tk.StringVar(value="-") for _ in range(3)]
    fake_widgets = []
    for i in range(3):
        row_top = i * 2
        ttk.Label(fake_frame, textvariable=fake_keys[i], anchor=tk.W
                  ).grid(row=row_top, column=0, sticky=tk.W,
                         pady=(4, 0), columnspan=3)
        ftxt = _make_readonly(fake_frame, height=2)
        ftxt.grid(row=row_top + 1, column=0, sticky=tk.EW, pady=(0, 4))
        ttk.Button(fake_frame, text="Copy",
                   command=lambda w=ftxt: _copy(_get_readonly(w))
                   ).grid(row=row_top + 1, column=1, padx=(6, 0),
                          pady=(0, 4), sticky=tk.NS)
        # IMPORTANT: send the REAL stegotext (output_l) -- not the fake
        # plaintext from this row -- paired with the fake key. The point is
        # to show "same stegotext + this wrong key -> the plaintext shown
        # in this row", which is the deniability demonstration. Sending the
        # fake plaintext as a stegotext would be nonsense.
        ttk.Button(fake_frame, text="-> Decrypt",
                   command=lambda i=i: _send_to_decrypt(
                       _get_readonly(output_l),
                       _fake_key_value(i))
                   ).grid(row=row_top + 1, column=2, padx=(4, 0),
                          pady=(0, 4), sticky=tk.NS)
        fake_widgets.append((fake_keys[i], ftxt))

    # === RIGHT: DECRYPT ===
    ttk.Label(right, text="Decrypt",
              font=("TkDefaultFont", 12, "bold")).pack(anchor=tk.W)

    key_r_frame = ttk.Frame(right)
    key_r_frame.pack(fill=tk.X, pady=(6, 0))
    key_r_frame.columnconfigure(1, weight=1)
    ttk.Label(key_r_frame, text="Key:").grid(row=0, column=0, sticky=tk.W)
    key_entry_r = ttk.Entry(key_r_frame)
    key_entry_r.grid(row=0, column=1, sticky=tk.EW, padx=5)

    ttk.Label(right, text="Stegotext:").pack(anchor=tk.W, pady=(8, 0))
    input_r = tk.Text(right, height=4, wrap=tk.WORD)
    input_r.pack(fill=tk.X, pady=2)

    decrypt_btn = ttk.Button(right, text="Decrypt")
    decrypt_btn.pack(pady=4)

    out_frame_r = ttk.Frame(right)
    out_frame_r.pack(fill=tk.X, pady=2)
    out_frame_r.columnconfigure(0, weight=1)
    ttk.Label(out_frame_r, text="Recovered plaintext:"
              ).grid(row=0, column=0, sticky=tk.W, columnspan=2)
    output_r = _make_readonly(out_frame_r, height=4)
    output_r.grid(row=1, column=0, sticky=tk.EW)
    ttk.Button(out_frame_r, text="Copy",
               command=lambda: _copy(_get_readonly(output_r))
               ).grid(row=1, column=1, padx=(6, 0), sticky=tk.NS)

    # Instruction-manual walkthrough underneath the recovered-plaintext box.
    ttk.Label(
        right,
        text=(
            "How it works\n"
            "\n"
            "1. Pick a key and a short message on the left. The app encodes "
            "your message into a stegotext that reads like ordinary text.\n"
            "\n"
            "2. Send the stegotext to your recipient. When they enter the "
            "same key on the right and click Decrypt, they recover your "
            "original message exactly.\n"
            "\n"
            "3. The 3 plausible alternatives show what the same stegotext "
            "decrypts to under random wrong keys. Each is a complete, "
            "sensible-looking message in its own right.\n"
            "\n"
            "4. Every key returns some text. Without yours, an observer "
            "can't tell the real message from the decoys -- that's the "
            "plausible-deniability property."
        ),
        wraplength=520, justify=tk.LEFT, foreground="#444",
        padding=(0, 10, 0, 0),
    ).pack(anchor=tk.W, fill=tk.X)

    # -- Status bar --
    status_var = tk.StringVar(value="Ready. Try an example, or fill in the left "
                                    "panel and hit Encrypt.")
    status = ttk.Label(root, textvariable=status_var, relief=tk.SUNKEN,
                       anchor=tk.W, padding=(6, 3))
    status.pack(fill=tk.X, side=tk.BOTTOM)

    # -- Handlers --
    def _fake_key_value(i: int) -> str:
        """Return the wrong-key string for fake row i, stripping the
        'key: ' display prefix if present."""
        raw = fake_keys[i].get()
        return raw[5:] if raw.startswith("key: ") else raw

    def _fill_example(phr: str, k: str):
        input_l.delete("1.0", tk.END)
        input_l.insert("1.0", phr)
        key_entry_l.delete(0, tk.END)
        key_entry_l.insert(0, k)
        _set_readonly(output_l, "")
        for kv, (_kv2, ftxt) in zip(fake_keys, fake_widgets):
            kv.set("-")
            _set_readonly(ftxt, "")
        status_var.set("Example loaded. Hit Encrypt.")

    def _set_busy(busy: bool):
        state["busy"] = busy
        s = tk.DISABLED if busy else tk.NORMAL
        encrypt_btn.config(state=s)
        decrypt_btn.config(state=s)

    def _send_to_decrypt(stegotext: str, k: str):
        if state["busy"]:
            status_var.set("Busy, please wait...")
            return
        if not stegotext:
            status_var.set("Nothing to decrypt yet -- run Encrypt first.")
            return
        input_r.delete("1.0", tk.END)
        input_r.insert("1.0", stegotext)
        key_entry_r.delete(0, tk.END)
        key_entry_r.insert(0, k)
        on_decrypt()

    def _ensure_model(callback):
        """Load model if needed, then call callback(model) on the worker
        thread (NOT the main thread)."""
        if state["model"] is not None and state["model_alias"] == alias:
            callback(state["model"])
            return
        root.after(0, lambda: status_var.set(
            f"Loading {alias} (first run downloads ~258 MB)..."))

        def loader():
            try:
                m = load_model(alias, n_gpu_layers=0,
                               n_ctx=DEFAULT_N_CTX, seed=DEFAULT_SEED)
                state["model"] = m
                state["model_alias"] = alias
                callback(m)
            except Exception as exc:
                msg = str(exc)
                root.after(0, lambda: status_var.set(f"ERROR loading: {msg[:160]}"))
                root.after(0, lambda: _set_busy(False))

        threading.Thread(target=loader, daemon=True).start()

    def on_encrypt():
        if state["busy"]:
            status_var.set("Busy, please wait...")
            return
        phr = input_l.get("1.0", tk.END)
        if phr.endswith("\n"):
            phr = phr[:-1]
        k = key_entry_l.get()
        if not phr:
            status_var.set("ERROR: Plaintext required.")
            return
        if not k:
            status_var.set("ERROR: Key required.")
            return

        candidates = [c for c in WRONG_KEY_POOL if c != k]
        random.shuffle(candidates)

        _set_busy(True)
        _set_readonly(output_l, "")
        for kv, (_kv2, ftxt) in zip(fake_keys, fake_widgets):
            kv.set("...")
            _set_readonly(ftxt, "")
        status_var.set("Encrypting...")

        def do_work(m):
            def worker():
                try:
                    stegotext = encrypt(phr, k, prefix, m, top_k=top_k)
                    fakes = []
                    attempted = 0
                    for wk in candidates:
                        if len(fakes) >= 3:
                            break
                        attempted += 1
                        root.after(0, lambda i=len(fakes), a=attempted: status_var.set(
                            f"Found {i}/3 verified alternative(s) ({a} tried)..."))
                        try:
                            out = decrypt(stegotext, wk, prefix, m, top_k=top_k)
                        except Exception:
                            continue
                        if not _is_clean(out):
                            continue
                        # Verify the fake is itself a legitimate plaintext: it
                        # must round-trip through encrypt+decrypt under the same
                        # wrong key. If it doesn't (e.g. rank > top_k on
                        # re-encrypt), an attacker couldn't claim "I wrote this"
                        # so we discard it.
                        try:
                            verify_stego = encrypt(out, wk, prefix, m, top_k=top_k)
                            verify_rec = decrypt(verify_stego, wk, prefix, m,
                                                 top_k=top_k)
                        except Exception:
                            continue
                        if verify_rec != out:
                            continue
                        fakes.append((wk, out))
                    while len(fakes) < 3:
                        fakes.append(("(none found)", ""))

                    def on_done():
                        _set_readonly(output_l, stegotext)
                        for kv, (_kv2, ftxt), (wk, out) in zip(
                                fake_keys, fake_widgets, fakes):
                            kv.set(f"key: {wk}")
                            _set_readonly(ftxt, out)
                        status_var.set("Encrypted. Click -> Decrypt on any "
                                       "row to verify on the right.")
                        _set_busy(False)
                    root.after(0, on_done)

                except Exception as exc:
                    msg = str(exc)
                    def on_err():
                        _set_readonly(output_l, msg)
                        for kv, (_kv2, ftxt) in zip(fake_keys, fake_widgets):
                            kv.set("-")
                            _set_readonly(ftxt, "")
                        status_var.set(f"ERROR: {msg[:160]}")
                        _set_busy(False)
                    root.after(0, on_err)
            threading.Thread(target=worker, daemon=True).start()

        _ensure_model(do_work)

    def on_decrypt():
        if state["busy"]:
            status_var.set("Busy, please wait...")
            return
        phr = input_r.get("1.0", tk.END)
        if phr.endswith("\n"):
            phr = phr[:-1]
        k = key_entry_r.get()
        if not phr:
            status_var.set("ERROR: Stegotext required on the right.")
            return
        if not k:
            status_var.set("ERROR: Key required on the right.")
            return

        _set_busy(True)
        _set_readonly(output_r, "")
        status_var.set("Decrypting...")

        def do_work(m):
            def worker():
                try:
                    rec = decrypt(phr, k, prefix, m, top_k=top_k)
                    def on_done():
                        _set_readonly(output_r, rec)
                        status_var.set("Decrypted.")
                        _set_busy(False)
                    root.after(0, on_done)
                except Exception as exc:
                    msg = str(exc)
                    def on_err():
                        _set_readonly(output_r, msg)
                        status_var.set(f"ERROR: {msg[:160]}")
                        _set_busy(False)
                    root.after(0, on_err)
            threading.Thread(target=worker, daemon=True).start()

        _ensure_model(do_work)

    encrypt_btn.config(command=on_encrypt)
    decrypt_btn.config(command=on_decrypt)

    root.mainloop()
    return 0


def _ask(prompt: str, default: str = "", validator=None) -> str:
    """Ask the user once, with a default shown in [brackets]. Re-prompts on
    validation failure. Returns the chosen value (possibly the default)."""
    suffix = f" [{default}]" if default else ""
    while True:
        try:
            raw = input(f"{prompt}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            raise SystemExit(0)
        value = raw if raw else default
        if not value:
            print("  (this field is required)", file=sys.stderr)
            continue
        if validator is not None:
            err = validator(value)
            if err:
                print(f"  {err}", file=sys.stderr)
                continue
        return value


def _ask_choice(prompt: str, choices: List[str], default: str) -> str:
    """Pick one of `choices`. Shows them numbered and accepts either the
    label or the 1-based index."""
    print(f"{prompt}", file=sys.stderr)
    for i, c in enumerate(choices, 1):
        marker = " (default)" if c == default else ""
        print(f"  [{i}] {c}{marker}", file=sys.stderr)
    while True:
        try:
            raw = input(f"> [{default}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            raise SystemExit(0)
        if not raw:
            return default
        if raw in choices:
            return raw
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        print(f"  pick a label or 1-{len(choices)}", file=sys.stderr)


def _validate_positive_int(s: str):
    if not s.isdigit() or int(s) <= 0:
        return "must be a positive integer"
    return None


def _validate_nonneg_int(s: str):
    if not (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
        return "must be an integer"
    if int(s) < 0:
        return "must be >= 0"
    return None


def interactive() -> int:
    """Prompt-driven flow when the script is invoked with no subcommand.
    Mirrors the encrypt / decrypt CLI but is friendlier for first-time use."""
    print("calgacus -- LLM steganography", file=sys.stderr)
    print("hide a phrase inside a stegotext, or recover one.\n", file=sys.stderr)

    mode = _ask_choice("What do you want to do?", ["encrypt", "decrypt"], "encrypt")

    model_aliases = list(MODEL_CATALOG)
    model = _ask_choice(
        f"\nWhich model? (smaller = faster download, see README for accuracy)",
        model_aliases, DEFAULT_MODEL_ALIAS,
    )

    if mode == "encrypt":
        phrase = _ask("\nPhrase to hide (plaintext)")
    else:
        phrase = _ask("\nStegotext to decode")

    key = _ask(
        "\nKey (shared secret; steers the cover text)",
        validator=lambda s: None,
    )

    prefix = _ask(
        f"\nPrefix (rank context, both sides must share it)",
        default=DEFAULT_PREFIX,
    )
    if prefix == key:
        print("  WARNING: --key equal to --prefix collapses the protocol to identity.",
              file=sys.stderr)

    top_k_str = _ask(
        f"\nTop-K rank clamp (lower = more plausible wrong-key output; 0 disables)",
        default=str(DEFAULT_TOP_K),
        validator=_validate_nonneg_int,
    )
    top_k = int(top_k_str)

    print(f"\nLoading {model}...", file=sys.stderr)
    model_obj = load_model(model_spec=model, n_gpu_layers=0,
                           n_ctx=DEFAULT_N_CTX, seed=DEFAULT_SEED)

    print(file=sys.stderr)
    if mode == "encrypt":
        try:
            stego = encrypt(phrase, key, prefix, model_obj, top_k=top_k)
        except ValueError as exc:
            print(f"\nencrypt failed: {exc}", file=sys.stderr)
            return 1
        print("\nStegotext:", file=sys.stderr, flush=True)
        print(stego, flush=True)
        print("\nKeep --key, --prefix and --top-k identical when you decrypt.",
              file=sys.stderr, flush=True)
    else:
        try:
            plain = decrypt(phrase, key, prefix, model_obj, top_k=top_k)
        except ValueError as exc:
            print(f"\ndecrypt failed: {exc}", file=sys.stderr)
            return 1
        print("\nRecovered:", file=sys.stderr, flush=True)
        print(plain, flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="calgacus",
        description="LLM-based steganography: hide a phrase inside a cover text of the same token length.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The key MUST be identical on both sides, and both sides MUST run\n"
            "the same model on comparable hardware. Different GPUs/CPUs can\n"
            "produce slightly different logits and break decoding.\n\n"
            "Available model aliases (alias - approx download size):\n"
            + "\n".join(
                f"  {alias:<14} {size:>5} MB" for alias, (_r, _f, size) in MODEL_CATALOG.items()
            )
            + "\n"
        ),
    )
    sub = p.add_subparsers(dest="mode", required=False)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--phrase", required=True,
                        help="encrypt: the plaintext to hide. decrypt: the stegotext to crack.")
    common.add_argument("--key", required=True,
                        help="Cover prompt (k). Steers the topic/style of the stegotext. "
                             "Both sides must share it.")
    common.add_argument("--prefix", default=DEFAULT_PREFIX,
                        help=f"Rank context (k'). Used to rank plaintext tokens on encode "
                             f"and reconstruct on decode. Must differ from --key for non-trivial "
                             f"steganography. Both sides must share it. Default: {DEFAULT_PREFIX!r}.")
    common.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Clamp plaintext-side ranks to [1, K]. On encode, refuses tokens "
                             f"whose rank exceeds K (raise --top-k or pick a better --prefix). "
                             f"On decode, wraps recovered ranks into [1, K] so wrong-key "
                             f"decryptions produce natural-looking top-K text from --prefix "
                             f"instead of long-tail gibberish. 0 disables clamping (legacy "
                             f"behaviour, leaks which key is correct). Both sides must use the "
                             f"same value. Default: {DEFAULT_TOP_K}.")
    common.add_argument("--model", default=DEFAULT_MODEL_ALIAS,
                        help=f"Model alias, local .gguf path, or repo_id/filename.gguf. Default: {DEFAULT_MODEL_ALIAS}")
    common.add_argument("--n-gpu-layers", type=int, default=0,
                        help="Layers to offload to GPU. 0 = CPU only. -1 = all. Default: 0.")
    common.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX,
                        help=f"Context window size. Default: {DEFAULT_N_CTX}.")
    common.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"RNG seed for the model. Default: {DEFAULT_SEED}.")

    enc = sub.add_parser("encrypt", parents=[common], help="Hide a phrase inside a stegotext.")
    enc.add_argument("--json", action="store_true",
                     help="Emit JSON {phrase, key, prefix, model, stegotext} on stdout.")

    dec = sub.add_parser("decrypt", parents=[common], help="Recover a phrase from a stegotext.")
    dec.add_argument("--json", action="store_true",
                     help="Emit JSON {stegotext, key, prefix, model, phrase} on stdout.")

    bm = sub.add_parser("benchmark",
                        help="Test round-trip accuracy across catalog models, smallest first. "
                             "Stops at the first model that achieves 100%% on the test set.")
    bm.add_argument("--models", default=None,
                    help="Comma-separated subset of aliases to test. Defaults to all catalog models "
                         "ordered by size (smallest first).")
    bm.add_argument("--prefix", default=DEFAULT_PREFIX,
                    help=f"Rank prefix (k'). Default: {DEFAULT_PREFIX!r}.")
    bm.add_argument("--n-gpu-layers", type=int, default=0)
    bm.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    bm.add_argument("--seed", type=int, default=DEFAULT_SEED)

    sub.add_parser("gui",
                   help="Launch the basic tkinter GUI. Default action when the "
                        "frozen .exe is run without arguments.")

    bmp = sub.add_parser("benchmark-plausibility",
                         help="Probe each catalog model: encrypt at the given --top-k, "
                              "decrypt with several wrong keys, score how plausibly natural "
                              "the wrong-key outputs read. Measures the wrong-key plausibility "
                              "property the top-K clamp is meant to deliver.")
    bmp.add_argument("--models", default=None,
                     help="Comma-separated subset of aliases. Defaults to all catalog models "
                          "ordered by size.")
    bmp.add_argument("--prefix", default=DEFAULT_PREFIX,
                     help=f"Rank prefix (k'). Default: {DEFAULT_PREFIX!r}.")
    bmp.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                     help=f"Top-K clamp. Default: {DEFAULT_TOP_K}.")
    bmp.add_argument("--n-gpu-layers", type=int, default=0)
    bmp.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    bmp.add_argument("--seed", type=int, default=DEFAULT_SEED)

    return p


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    args = build_parser().parse_args()

    # No subcommand:
    #   frozen .exe (double-clicked) -> GUI is friendliest
    #   python from source           -> text-interactive (works headless / SSH)
    if args.mode is None:
        if getattr(sys, "frozen", False):
            return launch_gui()
        return interactive()

    if args.mode == "gui":
        return launch_gui()

    if args.mode in ("benchmark", "benchmark-plausibility"):
        if args.models:
            aliases = [a.strip() for a in args.models.split(",") if a.strip()]
            unknown = [a for a in aliases if a not in MODEL_CATALOG]
            if unknown:
                raise SystemExit(f"unknown model alias(es): {unknown}. "
                                 f"Known: {list(MODEL_CATALOG)}")
        else:
            aliases = sorted(MODEL_CATALOG, key=lambda a: MODEL_CATALOG[a][2])
        if args.mode == "benchmark":
            benchmark(aliases, prefix=args.prefix,
                      n_gpu_layers=args.n_gpu_layers, n_ctx=args.n_ctx,
                      seed=args.seed)
        else:
            benchmark_plausibility(aliases, prefix=args.prefix,
                                   top_k=args.top_k,
                                   n_gpu_layers=args.n_gpu_layers,
                                   n_ctx=args.n_ctx, seed=args.seed)
        return 0

    model = load_model(
        model_spec=args.model,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.n_ctx,
        seed=args.seed,
    )

    if args.mode == "encrypt":
        stegotext = encrypt(args.phrase, args.key, args.prefix, model,
                            top_k=args.top_k)
        if args.json:
            print(json.dumps({
                "phrase": args.phrase,
                "key": args.key,
                "prefix": args.prefix,
                "top_k": args.top_k,
                "model": args.model,
                "stegotext": stegotext,
            }, ensure_ascii=False, indent=2))
        else:
            print(stegotext)
    elif args.mode == "decrypt":
        plaintext = decrypt(args.phrase, args.key, args.prefix, model,
                            top_k=args.top_k)
        if args.json:
            print(json.dumps({
                "stegotext": args.phrase,
                "key": args.key,
                "prefix": args.prefix,
                "top_k": args.top_k,
                "model": args.model,
                "phrase": plaintext,
            }, ensure_ascii=False, indent=2))
        else:
            print(plaintext)
    else:
        raise SystemExit(f"unknown mode: {args.mode}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
