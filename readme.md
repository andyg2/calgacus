# calgacus

LLM steganography in a single Python file. Hide a short phrase inside a
stegotext of the same token length using a local GGUF model; recover it
with the same key. Wrong keys decrypt to _different plausible messages_,
so an observer cannot tell the real plaintext from the decoys.

Based on the protocol from
[_LLMs can hide text in other text of the same length_](https://arxiv.org/abs/2510.20075)
(Pegoraro et al., 2025), with two additions that make it actually round-trip
reliably and give it real deniability:

- a tokenizer round-trip safety filter (without this, no model in the paper
  hits 10/10 round-trip accuracy in our benchmark)
- a top-K rank clamp so wrong-key decryptions read as natural English
  fragments instead of obvious garbage

## Quick demo

GUI (recommended for trying it out):

```bash
python calgacus.py gui
```

The left panel encrypts. The right panel decrypts. Each row on the left
gets a Copy and a `-> Decrypt` button that shuttles the stegotext + the
chosen key into the right panel and runs it, so you can see the
deniability property live: same stegotext, three different keys, three
different sensible plaintexts.

### Left Panel:

<img width="639" height="307" alt="image" src="https://github.com/user-attachments/assets/c9aec677-a1d8-4b50-90ce-b0a8dafd20ec" />

### Right Panel:

<img width="541" height="327" alt="image" src="https://github.com/user-attachments/assets/0c8419f7-c23b-4403-905c-bbb6acdd259e" />

### Fake key generation:

If the wrong key is used a plausible phrase will be produced to prevent brute forcing and to give the user plausible denyability.

<img width="620" height="234" alt="image" src="https://github.com/user-attachments/assets/34aa455f-8e37-4baf-8f78-f42af29184ee" />

### Full GUI

<img width="1181" height="534" alt="image" src="https://github.com/user-attachments/assets/8e471621-5ed8-42e5-baa0-6499ad58e3ac" />


CLI:

```bash
python calgacus.py encrypt --phrase "I love you" --key "blue moon"
# -> " came so quickly"

python calgacus.py decrypt --phrase " came so quickly" --key "blue moon"
# -> "I love you"

# A wrong key still decrypts to a different plausible-looking plaintext:
python calgacus.py decrypt --phrase " came so quickly" --key "rosebud"
# -> something like " often blew softly"
```

## Install

```bash
pip install llama-cpp-python huggingface_hub numpy
```

The first run downloads the default model (`smollm2-360m`, ~258 MB) to
the HuggingFace cache. Optional: drop a `.env` next to `calgacus.py`
with `HF_TOKEN=hf_xxx` for authenticated downloads (avoids rate limits).

## How it works

The protocol uses two prompts the encoder and decoder must share:

- `--key` steers the topic/style of the stegotext.
- `--prefix` (default `"She said:"`) is the rank context used on the
  plaintext side.

Both sides also agree on `--top-k` (default 8192), which clamps how deep
into the model's token distribution the protocol can reach. This is what
keeps wrong-key decryptions looking like natural English.

For each plaintext token the encoder records its rank in the model's
predicted distribution given the prefix; it then picks the token at that
same rank under the cover key to produce a stegotext token. The decoder
reverses the process. A safety filter ensures the chosen tokens
round-trip through `detokenize -> retokenize` so the stegotext is
byte-exact when passed as a string.

## Plausible deniability

The top-K clamp means any key decrypts the stegotext to _some_ clean
plaintext. The right key gives the original message; any other key gives
a different sensible-looking message. Without the sender's key, an
observer cannot tell which decryption is real.

The GUI shows this directly: after encryption you see the real stegotext
plus three plausible alternatives, each one a wrong-key decryption of
the same stegotext that the tool has verified is itself a valid
round-trippable plaintext under that wrong key.

This is steganography (hiding which message is real), not cryptography
(making messages unreadable). Anyone with the model and a list of
candidate keys can brute-force decryptions; the defence is that all
candidate decryptions look equally legitimate.

## Models

Built-in catalog (`MODEL_CATALOG` in `calgacus.py`):

| alias         | size MB | notes                      |
| ------------- | ------: | -------------------------- |
| gpt2          |     108 | tiny, fast, plain English  |
| smollm2-360m  |     258 | default; cleanest covers   |
| qwen3-1.7b    |    1223 | better cover variety       |
| qwen3-1.7b-q6 |    1595 |                            |
| qwen3-1.7b-q8 |    2064 |                            |
| qwen3-8b      |    4794 | slower; richest cover text |
| qwen3-8b-q6   |    6701 |                            |

Select one with `--model qwen3-1.7b`. All seven hit 10/10 on the
round-trip benchmark thanks to the safety filter; the larger ones
produce slightly more natural-looking covers in exchange for slower
inference. You can also pass a local `.gguf` path or
`repo_id/filename.gguf` directly to `--model`.

## CLI subcommands

```txt
encrypt                 hide a phrase inside a stegotext
decrypt                 recover a phrase from a stegotext
gui                     launch the tkinter UI
benchmark               test round-trip accuracy across catalog models
benchmark-plausibility  measure wrong-key decryption naturalness
```

`python calgacus.py <subcommand> --help` for full options.

## Building a single-file Windows exe

```bash
pip install pyinstaller
python build.py
```

Produces `dist/calgacus.exe` (~280 MB) with `smollm2-360m` bundled so
the app runs fully offline. Other catalog models still download from
HuggingFace on first use, unauthenticated (slower than running from
source with `.env`).

## Determinism caveat

The protocol is byte-exact in _token_ space, but different GPUs,
different llama.cpp versions, or different CPUs can produce slightly
different logits for the same input. That difference breaks decoding
across machines. Sender and receiver should use the same GGUF file and
a comparable runtime.

## Credits

Protocol: [Pegoraro et al., 2025](https://arxiv.org/abs/2510.20075).
This implementation adds the round-trip safety filter, the top-K clamp,
and the GUI.
