Loading 10,000 Wikipedia embeddings...
Loaded 5,000...
Loaded 10,000...
Database: 10,000 vectors, 20 queries

Building VectorHash index...
Built 10,000 hashes in 4.47s

Running 20 queries...
Query 20/20

## K Mean Min Max Std

| K   | Mean   | Min    | Max    | Std   |
| --- | ------ | ------ | ------ | ----- |
| 1   | 100.0% | 100.0% | 100.0% | 0.00% |
| 5   | 99.0%  | 80.0%  | 100.0% | 4.36% |
| 10  | 100.0% | 100.0% | 100.0% | 0.00% |
| 20  | 100.0% | 100.0% | 100.0% | 0.00% |

# Sample Queries

Query: Winston Churchill
Ground truth: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'World War I', 'Winston Churchill']
VectorHash: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'World War I', 'Winston Churchill']
Match: 5/5

Query: Winston Churchill
Ground truth: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'Winston Churchill']
VectorHash: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'Winston Churchill']
Match: 5/5

Query: Winston Churchill
Ground truth: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'World War I', 'Winston Churchill']
VectorHash: ['Winston Churchill', 'Winston Churchill', 'Winston Churchill', 'World War I', 'Winston Churchill']
Match: 5/5

Recall@1: 100.0%
Recall@5: 99.0%
Recall@10: 100.0%
Query time: 8056ms per query
Build time: 0.45ms per hash
