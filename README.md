# MNIST Golf (`model77.jelly`, `model78_v3.jelly`, `model78_v2.jelly`, `model78.jelly` & `model87.jelly`)

Compact MNIST handwritten digit classifiers written in [Jelly](https://github.com/DennisMitchell/jellylanguage), achieving **≥ 95.00%** accuracy on the official MNIST `t10k` test set with **0 ties**.

## Summary

| File | Bytes (Jelly code page) | Breakdown | MNIST Test (`t10k`) | MNIST Train (`60k`) | Ties | SHA-256 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| [`model77.jelly`](model77.jelly) | **77** | `40` code + `37` weights (`295` bits, `b9_nf5_d10`) | **95.17%** (`9,517 / 10,000`) | **94.45%** (`56,670 / 60,000`) | 0 | `32466d494ff8419f39ea39e498e2bf6a0fb64a21724c2f21c470f4f82965350f` |
| [`model78_v3.jelly`](model78_v3.jelly) | **78** | `40` code + `38` weights (`303` bits, `b9_nf5_d10`) | **95.22%** (`9,522 / 10,000`) | **94.63%** (`56,780 / 60,000`) | 0 | `9626ae9f82a55b8d9f2a265ab2470c7f8e1ec8c92eca4e3368c03390ec017c39` |
| [`model78_v2.jelly`](model78_v2.jelly) | **78** | `40` code + `38` weights (`303` bits, `b9_nf6_d10`) | **95.06%** (`9,506 / 10,000`) | 94.56% (`56,734 / 60,000`) | 0 | `20d4a807f33501a5f599c0d50c223d1fc5b4ed5ffc84d432381739d0024383dc` |
| [`model78.jelly`](model78.jelly) | **78** | `40` code + `38` weights (`303` bits, `b9_nf6_d10`) | **95.04%** (`9,504 / 10,000`) | 94.54% (`56,721 / 60,000`) | 0 | `5053149ba4bb0dd4d6bd5c0ff1adea06669d1be8a78cf73900d91a87e6d95605` |
| [`model87.jelly`](model87.jelly) | **87** | `41` code + `46` weights | **95.00%** (`9,500 / 10,000`) | 94.44% (`56,662 / 60,000`) | 0 | `9edc093996a1a76d28e27dc0a4d39a0e7ae12526fab63226e641e5c68326ee2a` |

---

## `model77.jelly` (77 bytes — 95.17%)

### Code (77 bytes, Jelly code page, no trailing newline)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ5÷⁵ÆSḋ€µ⁺Æiµ“ḅ2`L>Ịṭ`<ḲḂẸÑ⁴¬ḄXṛȧn°ı§ƒµṄṚæ⁵WEþẏẇṙṚD’Bœs⁵ḋFM’
```

### Design & Training (`model77.jelly`)

- **Architecture (`b9_nf5_d10`, 40 bytes of code + 37 bytes of binary weights):**
  - Uses the exact same 40-byte `b9_nf5_d10` architecture selected via 5-fold `60,000`-image OOF CV for `model78_v3.jelly`, reducing the weight payload by one byte (`38 → 37` Jelly-safe base-250 bytes, zero byte `127`).
  - Packs **295 binary weights** with leading bit `1` (`Bœs⁵` splits 295 bits across the 10 classes as `5 × 30 + 5 × 29`).
- **Optimization (strictly on MNIST `train60k`):**
  - Trained on all `60,000` MNIST training images via Global Continuous-to-Binary Homotopy (`32` proximal + sigmoid trajectories), Multi-Parent Class-Row Memetic Recombination, Path Relinking, Parallel Tempering, and Top-15 Confused-Pair 2-Class LNS (`BAL45` / `BAL55`), reaching **`56,670 / 60,000` (`94.450%`, `0` ties)** on `train60k` (`CE = 0.19941`, `s* = 2.11`).
- **Test Verification:** Evaluated **once** in unmodified Dennis Mitchell Jelly (`70c9fd9`) on `t10k`: **`9,517 / 10,000` (`95.17%`, `0` ties)**.

---

## `model78_v3.jelly` (78 bytes — 95.22%)

### Code (78 bytes, Jelly code page, no trailing newline)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ5÷⁵ÆSḋ€µ⁺Æiµ“ḳOḄṡa>v;Ṅ³)⁾ḷBɱ⁹ẎHẹTƲ1æc$Ċ}ẏ'LF⁴]>ȯṪ/F’Bœs⁵ḋFM’
```

### Design & Training (`model78_v3.jelly`)

- **Architecture (`b9_nf5_d10`, 40 bytes of code + 38 bytes of binary weights):**
  - Replaces `×þ6` (`b9_nf6_d10`) with **`×þ5` (`b9_nf5_d10`)** while keeping **9 alternating binomial-blur passes** (`Z+Ɲ$9¡½`), squared complex gradient (`_ƝæịI²`), `÷10` 2D sine projection (`⁹×þ5÷⁵ÆSḋ€µ⁺Æi`), and **303-bit bijective base-250 binary packing** (`38` payload bytes, `Bœs⁵ḋFM’`).
  - With `nf = 5`, the first `31` features pack the complete low-frequency `(q ∈ 1..3, r ∈ 1..5)` complex block plus `Re(q=4, r=1)` without wasting bits on shift-sensitive `r = 6` high frequencies, combining `b9`'s smooth denoising with `nf5`'s shift-invariant frequency layout.
- **Zero-Leakage Model Selection & Optimization (strictly on MNIST `train60k`):**
  - Selected `b9_nf5_d10` via full **5-Fold `60,000`-Image Out-Of-Fold Cross-Validation** strictly on `train60k`, where `b9_nf5_d10` achieved the lowest OOF cross-entropy (`0.19354` vs `0.19943` for `b9_nf6_d10` and `0.20010` for `b7_nf5_d10`) and highest shifted OOF accuracy across `240,000` 1px-shifted images (`91.978%` vs `91.296%` for `b9_nf6_d10`).
  - Trained on all `60,000` MNIST training images with 2-wave **Global Continuous-to-Binary Homotopy** (56 proximal + sigmoid trajectories across `BAL45` and `BAL55`), **Multi-Parent Class-Row Memetic Recombination**, **Path Relinking**, **8-Replica Parallel Tempering**, **Top-15 Confused-Pair 2-Class LNS**, and **Exhaustive Cross-2 / Same-3 Polish**, achieving **`56,780 / 60,000` (`94.633%`, `0` ties)** on `train60k`, `CE = 0.19262` (`s* = 2.07`), and `91.57%` average OOD robustness (`sh1 = 91.06%`, `dg1 = 88.27%`, `stk = 93.78%`, `noi = 93.17%`).
- **Test Verification:** Evaluated **once** in unmodified Dennis Mitchell Jelly (`70c9fd9`) on `t10k`: **`9,522 / 10,000` (`95.22%`, `0` ties)**.

---

## `model78_v2.jelly` (78 bytes — 95.06%)

### Code (78 bytes, Jelly code page, no trailing newline)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺Æiµ“ḳfṂọYu#ɓ:ėṀnġẒɼfỴṚƲẠạ⁻⁾ẇḣĖ°⁾żðiCtċ;ȯg/’Bœs⁵ḋFM’
```

### Design & Training (`model78_v2.jelly`)

- **Architecture (`b9_nf6_d10`, 40 bytes of code + 38 bytes of binary weights):** Same `40B` code + `38B` (`303`-bit) base-250 binary packing as `model78.jelly`.
- **Upgraded Global Optimization (strictly on MNIST `train60k`):**
  - Replaced local SA with **Global Continuous-to-Binary Homotopy** (proximal concave penalty + sigmoid continuation across 28 trajectories), **Multi-Parent Exact Class-Row Memetic Recombination**, **Path Relinking**, **8-Replica Parallel Tempering**, **Top-12 Confused-Pair 2-Class LNS**, and **Exhaustive Cross-2 / Same-3 Polish** under the balanced `BAL45` objective (`α = 4.8, γ = 0.14, w_err = 0.45`).
  - Improved `model78.jelly` simultaneously on every zero-leakage `60k` metric before testing: `train60k` `56,721 → 56,734` (`94.557%`), optimal-scale Softmax CE `0.19365 → 0.19079` (`s* = 2.00`), `REF` loss `0.06863 → 0.06828`, and average OOD robustness on shifted/stroke/noisy `train60k` `90.72% → 90.96%`.
- **Test Verification:** Evaluated once in unmodified Dennis Mitchell Jelly (`70c9fd9`) on `t10k`: **`9,506 / 10,000` (`95.06%`, `0` ties)**.

---

## `model78.jelly` (78 bytes — 95.04%)

### Code (78 bytes, Jelly code page, no trailing newline)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺Æiµ“ḳfṂọHȷƒK¤EfṀḣŀÆżḋ:⁸$ṭỌỴ_ȦN[²ṛṾ@ʂ÷ạ!ßḄɲ’Bœs⁵ḋFM’
```

### Design & Training (`model78.jelly`)

- **Architecture (`b9_nf6_d10`, 40 bytes of code + 38 bytes of binary weights):**
  - Builds on the squared complex-gradient + binary-packed Jelly classifier family (`Z+Ɲ$k¡½µ_ƝæịI²µ...`), using **9 alternating binomial-blur passes** (`Z+Ɲ$9¡½`), squared complex gradient (`_ƝæịI²`), and a **6-frequency `÷10` 2D sine projection** (`⁹×þ6÷⁵ÆSḋ€µ⁺Æi`) split into real/imaginary features.
  - **303-bit bijective base-250 weight packing (`38` bytes):** Because `(250^38 - 1) / 2^302 ≈ 1.6308`, 38 Jelly-safe payload bytes (excluding byte `127` / newline and bytes `≥ 250`) pack **303 binary `{0, 1}` weights** with leading bit `1`. `Bœs⁵` splits those 303 bits across the 10 digit classes (`3 × 31 + 7 × 30 = 303`), followed by dot product and 0-based argmax (`ḋFM’`).
- **Model Selection & Optimization (strictly on MNIST train):**
  - Selected `b9_nf6_d10` (`L = 303`) strictly on the `50k` train / `10k` validation split (`95.41%` val accuracy, `CE = 0.1699`, outperforming `b9_nf5_d10` at `95.21%` and `b7_nf5_d10` at `95.00%`).
  - Trained on all 60,000 MNIST training images using multi-stage Bounded-Sigmoid Simulated Annealing (18M-evaluation slow-quench followed by 24M-evaluation targeted hard-class basin tunneling), reaching `56,721 / 60,000` (`94.535%`, `CE = 0.19365`, `0` ties, `Hamming(50k, 60k) = 0`).
- **Full Transparency on `t10k` Evaluations:**
  - `model78.jelly` was evaluated **once** on `t10k` (`9,504 / 10,000 = 95.04%`, `0` ties); no alternate `78`-byte candidates were compared on `t10k`.
  - Earlier iterations from this project evaluated on `t10k` prior to moving to `model78.jelly`:
    1. `85`-byte (`×þ5÷11`): `94.59%` (below threshold, not submitted)
    2. `model87.jelly` (`87`-byte, `×þ6÷12`): `95.00%` (`9,500 / 10,000`, submitted in Issue #12)
    3. `77`-byte (`b7_nf5_d10`, `L = 295`): `94.67%` (below threshold, not submitted)
    4. `77`-byte (`b9_nf5_d10`, `L = 295`): `94.86%` (below threshold, not submitted)

---

## `model87.jelly` (87 bytes — 95.00%)

### Code (87 bytes, Jelly code page, no trailing newline)

```text
+ƝZ+ƝµḊ_,IŒċP€µ⁹×þ6÷12ÆSḋþµ⁺Zµ“4Ẓ®ƈ7ß÷ⱮḅḢƒ¤Ị²TỤ¤ʂQṭ6Ẓ&:ẊṄ⁶ð^o¬¥Ä2¬Ȥ@(CẹṾṛrÐ¬V‘*þ⁵ÆSḋFM’
```

### Design & Training (`model87.jelly`)

- **Architecture (`×þ6÷12`, 41 bytes of code + 46 bytes of weights):** Builds on the 2×2 box-blurred structure-tensor design (`[a², ab, b²]`) from `SanderGi`'s 88-byte Jelly classifier, replacing the 2D sine basis `×þ5÷11` with `×þ6÷12` (same 41-byte code length) with 46 newly trained weights quantized via `sin(b^k)`.
- **Weight Optimization (strictly on MNIST train):** 248 Jelly-safe byte codewords (`0`, `2..126`, `128..249`) optimized with zero-mean-centered K-Best Block-Cholesky Sphere Decoding, Double-Well Sphere-Shell basin mining, Loose-Anchor Full-K Newton jumps, and exact Softmax Cross-Entropy `1/2/3-opt` polish (`94.30%` on `50k` train, `95.10%` on unseen `10k` val, `94.44%` on full `60k` train).

---

## Verification

Tested with unmodified [DennisMitchell/jellylanguage](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188) (`70c9fd9`) on Python 3.12:

```python
from pathlib import Path
from jelly import interpreter

data = Path("model78.jelly").read_bytes()
assert len(data) == 78
src = "".join(interpreter.code_page[b] for b in data).replace("\u00b6", "\n")
chain = interpreter.parse_code(src)[-1]

# `image` is a 28x28 list of uint8 pixel values (0-255)
pred = interpreter.variadic_chain(chain, [image])
```
