# MNIST Golf (`model87.jelly`)

An **87-byte** MNIST handwritten digit classifier written in [Jelly](https://github.com/DennisMitchell/jellylanguage) (`41` bytes of code + `46` bytes of weights), achieving **95.00% (`9,500 / 10,000`)** accuracy on the official MNIST `t10k` test set with **0 ties**.

## Summary

| File | Bytes (Jelly code page) | Breakdown | MNIST Test (`t10k`) | MNIST Train (`60k`) | Ties | SHA-256 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| [`model87.jelly`](model87.jelly) | **87** | `41` code + `46` weights | **95.00%** (`9,500 / 10,000`) | 94.44% (`56,662 / 60,000`) | 0 | `9edc093996a1a76d28e27dc0a4d39a0e7ae12526fab63226e641e5c68326ee2a` |

### Code (87 bytes, Jelly code page, no trailing newline)

```text
+ƝZ+ƝµḊ_,IŒċP€µ⁹×þ6÷12ÆSḋþµ⁺Zµ“4Ẓ®ƈ7ß÷ⱮḅḢƒ¤Ị²TỤ¤ʂQṭ6Ẓ&:ẊṄ⁶ð^o¬¥Ä2¬Ȥ@(CẹṾṛrÐ¬V‘*þ⁵ÆSḋFM’
```

## Design & Training

- **Architecture (`×þ6÷12`, 41 bytes of code):** Builds on the 2×2 box-blurred structure-tensor design (`[a², ab, b²]`) from `SanderGi`'s 88-byte Jelly classifier, replacing the 2D sine basis `×þ5÷11` with **`×þ6÷12`** (same 41-byte code length). With `K = 46` weight bytes, all 46 weights map cleanly onto `(k₀ ∈ 1..3) × (k₁ ∈ 1..6)` — providing higher vertical spatial frequency resolution tailored to MNIST digits while keeping feature norms well-balanced for 1-byte `sin(b^k)` quantization (`CE60 = 0.18091` vs `0.18519` for the 88-byte `×þ5÷11` baseline).
- **Weight Optimization (strictly on MNIST train):**
  - 248 unique Jelly-safe byte codewords (`0`, `2..126`, `128..249`; zero forbidden bytes `127`, `250..255`).
  - Zero-mean-centered codebook inside K-Best Block-Cholesky Sphere Decoding (removing null-space ridge bias).
  - Double-Well Sphere-Shell basin mining, Loose-Anchor Full-K Newton jumps (`d ≥ 3`), and exact Softmax Cross-Entropy `1-opt / 2-opt / 3-opt` polish.
- **No Test-Set Leakage:** Architecture selection, training, and weight selection were performed strictly on the 60,000 MNIST training images (`50k` train / `10k` val split: `94.30%` on 50k train, `95.10%` on unseen 10k val, `94.44%` on full 60k train). `model87.jelly` was evaluated on `t10k` once for final verification.

## Verification

Tested with unmodified [DennisMitchell/jellylanguage](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188) (`70c9fd9`) on Python 3.12:

```python
from pathlib import Path
from jelly import interpreter

data = Path("model87.jelly").read_bytes()
assert len(data) == 87
src = "".join(interpreter.code_page[b] for b in data).replace("\u00b6", "\n")
chain = interpreter.parse_code(src)[-1]

# `image` is a 28x28 list of uint8 pixel values (0-255)
pred = interpreter.variadic_chain(chain, [image])
```
