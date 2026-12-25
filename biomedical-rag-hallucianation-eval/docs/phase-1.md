# Phase 1: Naive RAG

## Pipeline flow

```mermaid
flowchart LR
  A[PubMed abstracts<br/>443] --> B[Chunk<br/>800 chars, 100 overlap]
  B --> C[Embed<br/>MiniLM, 384 dims]
  C --> D[(ChromaDB<br/>1125 chunks)]
  Q[Question] --> E[Embed question] --> F[Top-3 nearest chunks]
  D --> F
```

## What each step does
- **Chunking:** Each abstract is split into pieces of about 800 characters, because the embedding model handles short passages better and the answer is easier to find in a small piece. The 100-character overlap means a sentence that falls on a boundary is not cut in half and lost.
- **Embedding:** An embedding model turns each chunk into a vector, a list of 384 numbers that represents its meaning. Texts with similar meanings get similar vectors, so "close" vectors mean "similar" text.
- **Retrieval:** The question is turned into a vector the same way as the chunks. ChromaDB then returns the 3 chunks whose vectors are closest to the question's vector.

## Equations

Similarity between a question vector $q$ and a chunk vector $d$:

$$\cos(\theta) = \frac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}$$

ChromaDB's default distance is squared Euclidean distance. MiniLM outputs unit-length vectors, so

$$\lVert q - d \rVert^2 = 2 - 2\cos(\theta)$$

which means ranking by smallest distance gives the same order as ranking by highest cosine similarity.

Retrieval hit rate over $N$ questions with top-$k$ results:

$$\text{Hit@}k = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\left[\text{correct PMID}_i \in \text{Top-}k_i\right]$$

With $N=23$ and $k=3$, we got $21/23 = 0.913$.

## Result

| Metric | Value |
|---|---|
| Overall Hit@3 | 21/23 = 91.3% |
| direct_fact | 21/22 |
| synonym_stress_test | 0/1 |

## How reliable is this number?
The standard error is $\sqrt{p(1-p)/n} = \sqrt{0.913 \times 0.087 / 23} \approx 0.059$, so a rough 95% range is about 91.3% ± 12 points. With only 23 questions, each question moves the score by about 4.3 points, so 91.3% is a rough estimate (roughly 79% to 100%), not an exact accuracy.

## What failed and why
The 2 missed questions have not been inspected yet. This section will be filled in after reviewing which chunks were retrieved instead of the correct abstracts. The synonym category is also based on a single question, so it is a signal to investigate rather than a conclusion.