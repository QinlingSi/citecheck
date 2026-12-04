# citecheck

**Checking whether a cited paper actually supports what an answer says.**

Question-answering systems built on retrieval (RAG) often cite real papers, yet the sentence they produce can still misstate them: the wrong drug, the wrong dose, or a conclusion in the opposite direction. A citation existing is not the same as a citation being correct. citecheck is a personal project, inspired by an earlier internship, that builds the pieces needed to catch this kind of error on public PubMed abstracts about diabetes drugs.

The project is also a hands-on companion to the machine-learning module ST340 at the University of Warwick: each method is implemented and compared on real data.

> **Status: v0.1 (data + retrieval).** Claim checking (classifiers, neural models, calibration) is in progress.

## Pipeline

```
PubMed abstracts ──► SQLite database ──► retrieval ──► evidence ──► claim check (planned)
   (E-utilities)        (papers, sections,     (BM25, LSA,
                         evidence view)         embeddings, RRF)
```

## Data

- About 5,000 recent PubMed abstracts on diabetes drugs (metformin, GLP-1 receptor agonists, SGLT2 inhibitors, insulin), downloaded with the NCBI E-utilities API.
- Stored in SQLite: a `papers` table, a `sections` table (abstract sections, each labelled by type, such as conclusion) and an `evidence` view giving each paper's conclusion.
- Funnel: 5,000 retrieved → 4,984 papers → 4,977 with text → 4,915 with a usable conclusion → **4,903** after removing errata and retractions.
- The database is not committed to the repository. `notebooks/01_pubmed_explore.ipynb` documents how it was built.

## Retrieval methods

Each document is its title plus its conclusion. Four retrievers share one interface, `scores(query)`, which returns a score for every document:

| Method | Idea | Notes |
|---|---|---|
| **BM25** | Keyword matching weighted by term frequency, rarity (IDF) and document length | `rank_bm25`'s default IDF floor gave common words more weight than drug names; fixed with `epsilon=0` |
| **LSA** | TF-IDF reduced to 100 latent topics with truncated SVD | Topics found without labels: GLP-1 and weight, metformin and vitamin B12, SGLT2, kidney disease, heart failure |
| **Embeddings** | Sentence embeddings from `all-MiniLM-L6-v2`, ranked by cosine similarity | Matches meaning across wording |
| **RRF** | Reciprocal rank fusion of BM25 and embeddings | Combines ranks rather than scores, which are on different scales |

## Results

Twelve queries were scored with relevance defined by SQL rules on each paper's title and conclusion. Five queries are **lexical** (they share words with the relevant papers); seven are **paraphrases** (everyday wording, while the papers use clinical terms, e.g. "heart attack" vs "myocardial infarction").

| Method | Lexical P@10 | Lexical MRR | Paraphrase P@10 | Paraphrase MRR |
|---|---|---|---|---|
| BM25 | **0.98** | 1.00 | 0.40 | 0.65 |
| LSA | 0.86 | 1.00 | 0.23 | 0.37 |
| Embeddings | 0.88 | 1.00 | **0.56** | **0.91** |
| RRF (BM25 + embeddings) | **0.98** | 1.00 | 0.50 | 0.75 |

- **No single method wins everywhere.** BM25 is best when the query uses the papers' words; embeddings are best when it does not.
- **RRF is the most robust overall:** it matches BM25 on lexical queries and is second on paraphrases.
- **An example of the gap:** for "heart attack", BM25 returned papers on transient ischaemic *attack* and panic *attacks*, LSA drifted towards heart failure, and embeddings found papers on myocardial infarction.

**Limitations.** The query set is small; relevance comes from keyword rules, which miss some relevant papers and include some that mention a term only in passing; and lexical labels share vocabulary with their queries, which favours BM25. The scores are best read as a comparison between methods, not as absolute accuracy.

### Unsupervised structure

A PCA projection of the LSA vectors separates GLP-1, metformin and SGLT2 papers without using any labels. k-means (k = 3) recovers a cluster that is 92% GLP-1. Gaussian mixture models were also tried: with diagonal covariances they did not recover this structure, and in 100 dimensions their posterior probabilities were over-confident, so k-means was preferred. Details are in `notebooks/02_retrieval.ipynb`.

## Repository layout

```
src/citecheck/
  pubmed.py        PubMed search, download and XML parsing
  text.py          text cleaning
  retrieval.py     tokenisers, BM25, LSA, embedding and RRF retrievers
  evaluation.py    precision@k and reciprocal rank
notebooks/
  01_pubmed_explore.ipynb   data collection, SQL and exploratory analysis
  02_retrieval.ipynb        retrieval, clustering and evaluation
tests/             pytest unit tests
```

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/QinlingSi/citecheck.git
cd citecheck
pip install -r requirements.txt
pip install -e .
pytest
```

Example:

```python
from citecheck.retrieval import BM25Retriever, EmbeddingRetriever, RRFRetriever, top_k

texts = ["...", "..."]                      # one string per document
bm25 = BM25Retriever(texts)
emb = EmbeddingRetriever(texts)             # downloads all-MiniLM-L6-v2 on first use
hybrid = RRFRetriever([bm25, emb])

top_k(hybrid.scores("heart attack"), k=5)   # indices of the five best documents
```

## Roadmap

- [x] Data collection and SQL database
- [x] Retrieval: BM25, LSA, embeddings, RRF, evaluation
- [ ] Claim-checking dataset with grouped train/test splits and cross-validation
- [ ] Classifiers: logistic regression from scratch, kNN, SVM, Gaussian processes, gradient boosting
- [ ] Neural models: an MLP with backpropagation in NumPy, self-attention, a fine-tuned cross-encoder
- [ ] Evaluation with bootstrap confidence intervals and probability calibration

## Licence

See [LICENSE](LICENSE).
