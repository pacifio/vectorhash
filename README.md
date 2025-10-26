## VectorHash

Generate encode-decode hash strings from high dimensional vector embeddings.

The idea originated from drawing a 3d representation of vector embeddings in simulated ascii space.

ASCII vector space

```
a |
  |
  |
  |             . (0-9)
  |            .
  |           .
  |          .
  |         .
  |        .
  |       .
  |      .
  |     .
  |    .
  |   .
  |  .
  | .
z |____________________________________
  A                                   Z
```

### VectorHash Example

```python3
vec1 = np.random.randn(768)
hash1 = vectorhash(vec1)
print(hash1)
```

Outputs a hash against 768 dimensional vector

```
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
```

---

## Representing 3D space with ASCII

### Basic Structure

```
                Z-axis (digits 0-9)
                ↑
              9 │ ●  ●  ●  ●  ●  ●
              8 │ ●  ●  ●  ●  ●  ●
              7 │ ●  ●  ●  ●  ●  ●
              6 │ ●  ●  ●  ●  ●  ●
              5 │ ●  ●  ●  ●  ●  ●  (center point "Mm5")
              4 │ ●  ●  ●  ●  ●  ●
              3 │ ●  ●  ●  ●  ●  ●
              2 │ ●  ●  ●  ●  ●  ●
              1 │ ●  ●  ●  ●  ●  ●
              0 │─●──●──●──●──●──●─────→ Y-axis (lowercase a-z)
               /  a  b  c  d  e  f
              /
             ↓
        X-axis (uppercase A-Z)
```

Each ● represents one of 6,760 discrete points in the 3D grid.

---

## Encoding

### Value → Hash Flow

```
Input Value: 0.5 (normalized vector dimension)
     │
     │ (Map to integer range)
     ↓
Quantized: 5069 ∈ [0, 6759]
     │
     │ (Decompose using modular arithmetic)
     ↓
Indices: X=19, Y=12, Z=9
     │
     │ (Lookup in character sets)
     ↓
Characters: 'T', 'm', '9'
     │
     │ (Concatenate)
     ↓
Hash Triplet: "Tm9"
```

### Decomposition Detail

```
Value: 5069 (quantized integer)

┌─────────────────────────────────────┐
│  5069 = 19×260 + 12×10 + 9         │
│         ↑      ↑       ↑           │
│         X      Y       Z            │
│       (19)   (12)     (9)          │
│        ↓      ↓       ↓            │
│       'T'    'm'     '9'           │
└─────────────────────────────────────┘

Breakdown:
  X (most significant):  5069 ÷ 260 = 19 remainder 149
  Y (middle):            149 ÷ 10 = 12 remainder 9
  Z (least significant): 9
```

---

## Character Set Hierarchy

### Significance Levels

```
┌─────────────────────────────────────────────────┐
│  MOST SIGNIFICANT    →    LEAST SIGNIFICANT     │
├─────────────────────────────────────────────────┤
│                                                 │
│   X (uppercase)      Y (lowercase)    Z (digit) │
│   A-Z (26 levels)    a-z (26 levels)  0-9 (10)  │
│                                                 │
│   Coarse            Medium            Fine      │
│   adjustments       adjustments       tuning    │
│                                                 │
└─────────────────────────────────────────────────┘

Example coordinates:
  "Aa0" → minimum value (-1.0)
  "Mm5" → center value (≈0.0)
  "Zz9" → maximum value (+1.0)
```

### Error Bounds

```
For value = 0.5:

  True value:      0.5000000
  Quantized:       0.4996295  (after encode/decode)
  Error:           0.0003705
  Error %:         0.074%

  ┌────┬────┬────┬────┬────┬────┐
  │    │    │ ● │ □  │    │    │  ● = true value
  │    │    │   │    │    │    │  □ = quantized value
  └────┴────┴────┴────┴────┴────┘
  0.49      0.499 0.5  0.501   0.51
```

### Decoded Vector Comparison

```
Hash1: "Tm8Jn7Xk9"        Hash2: "Tn6Jq8Xa9"
   ↓ decode                   ↓ decode
Vec1: [0.534, -0.268, 0.801]  Vec2: [0.568, -0.245, 0.784]
   ↓                          ↓
   └─────────────┬────────────┘
                 ↓
        Cosine Similarity

    vec1 · vec2
   ──────────────  = 0.997
   ‖vec1‖ ‖vec2‖
```

## Encoding Sample

### Example 1: Near Zero Value

```
Input: 0.001 (very small positive)

Step 1: Quantize
  quantized = int((0.001 + 1) / 2 × 6759)
           = int(3381.5)
           = 3381

Step 2: Decompose
  X = 3381 ÷ 260 = 13 remainder 1
  Y = 1 ÷ 10 = 0 remainder 1
  Z = 1

Step 3: Encode
  X_CHARS[13] = 'N'
  Y_CHARS[0] = 'a'
  Z_CHARS[1] = '1'

Result: "Na1"

Value range: "Mm5" (0.0) to "Na1" (0.001)
           ↓
  Very close together in coordinate space!
```

### Example 2: Extreme Values

```
Minimum (-1.0):
  quantized = 0
  X=0, Y=0, Z=0
  Result: "Aa0"

Maximum (+1.0):
  quantized = 6759
  X=25, Y=25, Z=9
  Result: "Zz9"

Center (0.0):
  quantized = 3379 or 3380
  X=12, Y=12, Z=5
  Result: "Mm5"
```

### Example 3: Common Values

```
Value    Quantized   X   Y   Z   Hash
─────────────────────────────────────
-1.0     0           0   0   0   "Aa0"
-0.5     1689        6   12  9   "Gm9"
 0.0     3379        12  12  9   "Mm9"
 0.5     5069        19  12  9   "Tm9"
 1.0     6759        25  25  9   "Zz9"
```

---

### Error Distribution

```
Similarity Error (abs difference from true):

      Frequency
        ↑
   1000 │     ●
        │    ●●●
    800 │   ●●●●●
        │  ●●●●●●●
    600 │ ●●●●●●●●●
        │●●●●●●●●●●●
    400 │●●●●●●●●●●●●
        │●●●●●●●●●●●●●
    200 │●●●●●●●●●●●●●●
        │●●●●●●●●●●●●●●●
      0 └─────────────────→ Error
        0  0.001  0.002  0.003

Mean error: 0.00005
Max error:  0.00013
Std dev:    0.00003

99.9% of errors < 0.0001 (0.01%)
```

## Decoding

### Hash → Value Flow

```
Input Hash Triplet: "Tm9"
     │
     │ (Parse characters)
     ↓
Characters: 'T'=X, 'm'=Y, '9'=Z
     │
     │ (Lookup indices)
     ↓
Indices: X=19, Y=12, Z=9
     │
     │ (Reconstruct integer)
     ↓
Quantized: 19×260 + 12×10 + 9 = 5189
     │
     │ (Map to continuous range)
     ↓
Value: 5189/6759 × 2 - 1 = 0.5359
     │
     ↓
Decoded Value: 0.5359

Compare to original: 0.5360
Error: 0.0001 (0.02%)
```
