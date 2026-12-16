# omnipulse-rag-lab

An experiment: does a more elaborate retrieval setup beat a simple one? On this small dataset, **no**.

| Setup | Recall@3 | MRR | NDCG@3 | Tokens saved by compression |
|---|---|---|---|---|
| Baseline: fixed-size chunks, vector search | 1.0 | 1.0 | 1.0 | 74.6% |
| Heading-aware chunks, hybrid search, reranking | 1.0 | 1.0 | 1.0 | 57.0% |

Both setups find the right document every time, so the test is too easy to separate them. The baseline shows a bigger saving because its chunks are longer to begin with. Telling the two apart would need a larger corpus with harder questions.

The dataset is 4 short documents and 4 questions.

## What is inside

- `chunker.py`: fixed-size chunks, and chunks split on headings and sentences.
- `retriever.py`: BM25 and vector search, rank fusion, phrase boosting, and MMR to avoid near-duplicate results.
- `compressor.py`: keeps only the sentences closest to the question, within a token limit.
- `evals/ablation.py`: produces the table above.
- `api.py`: FastAPI endpoints to load documents and query them.

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m evals.ablation
uvicorn omnipulse.api:app --port 8002
```

## Limitations

- The embeddings are hashed words, so they match wording rather than meaning.
- The index is held in memory and is lost on restart.
- No language model is involved. The project stops at building the context.

---

AI-assisted project.
