# Similarity Index vs Uniqueness in FiftyOne

## Uniqueness (`compute_uniqueness`)

**Purpose**: Score each sample on how "unique" it is relative to the entire dataset.

- Returns a **single scalar value per sample** (0 to 1)
- Higher = more unique/isolated in embedding space
- Lower = more similar to other samples (potential duplicate)
- Computed once, stored as a field on each sample

```python
import fiftyone.brain as fob

fob.compute_uniqueness(dataset)

# Now each sample has a 'uniqueness' field
dataset.sort_by("uniqueness", reverse=True)  # Most unique first
```

**Use case**: Find outliers, prioritize diverse samples for annotation, detect near-duplicates.

---

## Similarity Index (`compute_similarity`)

**Purpose**: Build a **queryable index** for finding similar samples.

- Creates a searchable data structure (not a per-sample score)
- Enables queries: "find samples similar to X"
- Supports text queries with CLIP models
- Can find duplicates and unique subsets via methods on the index

```python
import fiftyone.brain as fob

# Build the index
sim_index = fob.compute_similarity(dataset, brain_key="img_sim")

# Query by sample
similar_view = dataset.sort_by_similarity(sample_id, k=10)

# Query by text (if using CLIP)
similar_view = dataset.sort_by_similarity("a photo of a dog", k=10)

# Find duplicates
sim_index.find_duplicates(thresh=0.1)

# Find maximally unique subset
sim_index.find_unique(100)  # Get 100 most unique samples
```

**Use case**: Search your dataset, find similar examples to a failure case, text-based retrieval.

---

## Key Differences

| Aspect | Uniqueness | Similarity Index |
|--------|-----------|------------------|
| Output | Scalar per sample | Queryable index |
| Storage | Field on sample | Separate brain run |
| Query support | No | Yes (by sample, text) |
| Find duplicates | Sort by low uniqueness | `find_duplicates()` method |
| Find unique subset | Sort by high uniqueness | `find_unique(n)` method |
| Recompute needed | Yes, if dataset changes | Can add/remove samples |

---

## When to use which?

- **Uniqueness**: Quick ranking of samples by how "different" they are
- **Similarity Index**: Interactive exploration, searching, finding similar examples to a specific query

You can use both together — uniqueness for a quick overview, similarity index for deeper exploration.
