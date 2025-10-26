import numpy as np
import time
from datasets import load_dataset
from vectorhash import vectorhash, cosine_sim


def load_cohere(n_samples=10000, n_queries=20):
    print(f"Loading {n_samples:,} Wikipedia embeddings...")

    dataset = load_dataset(
        "Cohere/wikipedia-22-12-en-embeddings",
        split="train",
        streaming=True
    )

    vectors = []
    texts = []

    for i, item in enumerate(dataset):
        if i >= n_samples + n_queries:
            break
        vectors.append(np.array(item['emb'], dtype=np.float32))
        texts.append(item.get('title', f'doc_{i}'))

        if (i + 1) % 5000 == 0:
            print(f"  Loaded {i+1:,}...")

    vectors = np.array(vectors)

    db_vectors = vectors[:n_samples]
    query_vectors = vectors[n_samples:n_samples + n_queries]
    db_texts = texts[:n_samples]
    query_texts = texts[n_samples:n_samples + n_queries]

    print(
        f"Database: {len(db_vectors):,} vectors, {len(query_vectors)} queries\n")
    return db_vectors, query_vectors, db_texts, query_texts


def brute_force_search(query_vec, vectors, k=20):
    sims = np.dot(vectors, query_vec) / \
        (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vec))
    return np.argsort(sims)[::-1][:k]


def vectorhash_search(query_hash, db_hashes, k=20):
    sims = [(idx, cosine_sim(query_hash, h))
            for idx, h in enumerate(db_hashes)]
    sims.sort(key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in sims[:k]]


def calculate_recall(true_indices, pred_indices, k):
    return len(set(true_indices[:k]) & set(pred_indices[:k])) / k


def main():
    n_samples = 10000
    n_queries = 20
    k_values = [1, 5, 10, 20]

    db_vectors, query_vectors, db_texts, query_texts = load_cohere(
        n_samples, n_queries)

    print("Building VectorHash index...")
    start = time.time()
    db_hashes = [vectorhash(vec) for vec in db_vectors]
    build_time = time.time() - start
    print(f"Built {len(db_hashes):,} hashes in {build_time:.2f}s\n")

    print(f"Running {n_queries} queries...")
    all_recalls = {k: [] for k in k_values}
    total_time = 0

    for i, query_vec in enumerate(query_vectors):
        true_results = brute_force_search(
            query_vec, db_vectors, k=max(k_values))

        query_hash = vectorhash(query_vec)
        start = time.time()
        vh_results = vectorhash_search(query_hash, db_hashes, k=max(k_values))
        total_time += time.time() - start

        for k in k_values:
            all_recalls[k].append(calculate_recall(
                true_results, vh_results, k))

        print(f"  Query {i+1}/{n_queries}", end="\r")

    print(f"{'K':<5} {'Mean':<10} {'Min':<10} {'Max':<10} {'Std':<10}")

    for k in k_values:
        recalls = np.array(all_recalls[k])
        print(f"{k:<5} {recalls.mean()*100:>8.1f}% {recalls.min()*100:>8.1f}% {recalls.max()*100:>8.1f}% {recalls.std()*100:>8.2f}%")

    print("Sample Queries")

    for i in range(min(3, len(query_texts))):
        query_vec = query_vectors[i]
        query_hash = vectorhash(query_vec)

        true_results = brute_force_search(query_vec, db_vectors, k=5)
        vh_results = vectorhash_search(query_hash, db_hashes, k=5)

        overlap = len(set(true_results) & set(vh_results))

        print(f"Query: {query_texts[i]}")
        print(
            f"  Ground truth: {[db_texts[idx][:25] for idx in true_results]}")
        print(f"  VectorHash:   {[db_texts[idx][:25] for idx in vh_results]}")
        print(f"  Match: {overlap}/5\n")

    r1 = np.mean(all_recalls[1]) * 100
    r5 = np.mean(all_recalls[5]) * 100
    r10 = np.mean(all_recalls[10]) * 100

    print(f"Recall@1:  {r1:.1f}%")
    print(f"Recall@5:  {r5:.1f}%")
    print(f"Recall@10: {r10:.1f}%")
    print(f"Query time: {total_time/n_queries*1000:.0f}ms per query")
    print(f"Build time: {build_time/len(db_hashes)*1000:.2f}ms per hash\n")


if __name__ == "__main__":
    main()
