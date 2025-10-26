import numpy as np
from typing import List, Tuple

X_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
Y_CHARS = "abcdefghijklmnopqrstuvwxyz"
Z_CHARS = "0123456789"

X_SIZE = len(X_CHARS)
Y_SIZE = len(Y_CHARS)
Z_SIZE = len(Z_CHARS)
TOTAL_LEVELS = X_SIZE * Y_SIZE * Z_SIZE


def _value_to_3d(value: float) -> Tuple[str, str, str]:
    quantized = int((value + 1) / 2 * (TOTAL_LEVELS - 1))
    quantized = max(0, min(TOTAL_LEVELS - 1, quantized))
    z_idx = quantized % Z_SIZE
    y_idx = (quantized // Z_SIZE) % Y_SIZE
    x_idx = quantized // (Z_SIZE * Y_SIZE)
    return X_CHARS[x_idx], Y_CHARS[y_idx], Z_CHARS[z_idx]


def _3d_to_value(x_char: str, y_char: str, z_char: str) -> float:
    x_idx = X_CHARS.index(x_char) if x_char in X_CHARS else 0
    y_idx = Y_CHARS.index(y_char) if y_char in Y_CHARS else 0
    z_idx = Z_CHARS.index(z_char) if z_char in Z_CHARS else 0
    quantized = x_idx * (Z_SIZE * Y_SIZE) + y_idx * Z_SIZE + z_idx
    return (quantized / (TOTAL_LEVELS - 1)) * 2 - 1


def _parse_hash(hash_str: str) -> List[Tuple[str, str, str]]:
    if len(hash_str) % 3 != 0:
        raise ValueError(
            f"Hash length must be multiple of 3, got {len(hash_str)}")
    return [(hash_str[i], hash_str[i+1], hash_str[i+2]) for i in range(0, len(hash_str), 3)]


def vectorhash(vector: np.ndarray) -> str:
    vector = np.array(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return "Mm5" * len(vector)
    normalized = vector / norm
    return "".join("".join(_value_to_3d(v)) for v in normalized)


def vector_from_hash(hash_str: str) -> np.ndarray:
    coords = _parse_hash(hash_str)
    return np.array([_3d_to_value(x, y, z) for x, y, z in coords], dtype=np.float64)


def cosine_sim(hash1: str, hash2: str) -> float:
    vec1 = vector_from_hash(hash1)
    vec2 = vector_from_hash(hash2)
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def hash_stats(hash_str: str) -> dict:
    coords = _parse_hash(hash_str)
    values = vector_from_hash(hash_str)
    return {
        'length': len(hash_str),
        'dimensions': len(coords),
        'quantization_levels': TOTAL_LEVELS,
        'mean_value': float(np.mean(values)),
        'std_value': float(np.std(values)),
        'min_value': float(np.min(values)),
        'max_value': float(np.max(values)),
    }


if __name__ == "__main__":
    np.random.seed(42)

    vec1 = np.random.randn(768)
    vec2 = vec1 + np.random.randn(768) * 0.1
    vec3 = vec1 + np.random.randn(768) * 0.5
    vec4 = np.random.randn(768)

    print("\n1. Generate Hashes")
    print("-" * 80)
    hash1 = vectorhash(vec1)
    hash2 = vectorhash(vec2)
    hash3 = vectorhash(vec3)
    hash4 = vectorhash(vec4)

    print(f"Vector dimension: {len(vec1)}")
    print(f"Hash length: {len(hash1)} chars")
    print(f"Quantization levels: {TOTAL_LEVELS:,}")
    print(f"\nExample hash (first 30 chars): {hash1[:30]}...")

    print("\n1.1. Hash Encode-Decode")
    print("-" * 80)

    decoded = vector_from_hash(hash1)
    original_norm = vec1/np.linalg.norm(vec1)
    print(f"Original: {original_norm}")
    print(f"Hash: {hash1}")
    print(f"Decoded: {decoded}")

    a = original_norm
    b = decoded
    cosine_similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"Cosine: {cosine_similarity}")

    print("\n2. Hash Statistics")
    print("-" * 80)
    stats = hash_stats(hash1)
    for key, value in stats.items():
        print(f"{key:20s}: {value}")

    print("\n3. Vector Reconstruction")
    print("-" * 80)
    reconstructed = vector_from_hash(hash1)
    vec1_norm = vec1 / np.linalg.norm(vec1)
    reconstruction_cosine = np.dot(vec1_norm, reconstructed)
    print(f"Original vector norm: {np.linalg.norm(vec1):.6f}")
    print(f"Reconstructed vector norm: {np.linalg.norm(reconstructed):.6f}")
    print(f"Cosine similarity: {reconstruction_cosine:.6f}")
    print(f"Reconstruction accuracy: {reconstruction_cosine * 100:.4f}%")

    print("\n4. Similarity Comparisons")
    print("-" * 80)
    cos_orig_12 = np.dot(vec1 / np.linalg.norm(vec1),
                         vec2 / np.linalg.norm(vec2))
    cos_orig_13 = np.dot(vec1 / np.linalg.norm(vec1),
                         vec3 / np.linalg.norm(vec3))
    cos_orig_14 = np.dot(vec1 / np.linalg.norm(vec1),
                         vec4 / np.linalg.norm(vec4))
    cos_hash_12 = cosine_sim(hash1, hash2)
    cos_hash_13 = cosine_sim(hash1, hash3)
    cos_hash_14 = cosine_sim(hash1, hash4)
    print(f"{'Comparison':<20} {'Original':<12} {'Hash':<12} {'Diff':<12}")
    print("-" * 60)
    print(f"{'vec1 vs vec2 (sim)':<20} {cos_orig_12:>10.6f}  {cos_hash_12:>10.6f}  {abs(cos_orig_12 - cos_hash_12):>10.6f}")
    print(f"{'vec1 vs vec3 (mod)':<20} {cos_orig_13:>10.6f}  {cos_hash_13:>10.6f}  {abs(cos_orig_13 - cos_hash_13):>10.6f}")
    print(f"{'vec1 vs vec4 (diff)':<20} {cos_orig_14:>10.6f}  {cos_hash_14:>10.6f}  {abs(cos_orig_14 - cos_hash_14):>10.6f}")

    print("\n5. Ranking Preservation")
    print("-" * 80)
    orig_ranking = sorted([
        ('vec2', cos_orig_12),
        ('vec3', cos_orig_13),
        ('vec4', cos_orig_14)
    ], key=lambda x: x[1], reverse=True)
    hash_ranking = sorted([
        ('vec2', cos_hash_12),
        ('vec3', cos_hash_13),
        ('vec4', cos_hash_14)
    ], key=lambda x: x[1], reverse=True)
    print("Original ranking:", [name for name, _ in orig_ranking])
    print("Hash ranking:    ", [name for name, _ in hash_ranking])
