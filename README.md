# 02 — PDF RAG & Qdrant Assistant

A RAG system that answers questions over uploaded PDFs, grounding every answer **only in the documents themselves**. Retriever performance is measured with MRR / nDCG@K / Recall@K.

```
PDF → chunk → embedding → Qdrant → semantic search → context → LLM → cited answer
                                          ↓
                                   evaluation (MRR, nDCG@K, Recall@K)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # then fill in .env

docker compose up -d            # Qdrant -> http://localhost:6333/dashboard
```

## Usage

```bash
# 1) Put your PDFs into data/pdfs/, then:
python src/ingest.py

# 2) Launch the UI
python src/app.py               # http://127.0.0.1:7860

# Single question from the CLI:
python src/rag_chain.py "how many days of annual leave"
```

## Evaluation

```bash
# Auto-generate a golden set draft (review it by hand afterward!)
python src/evaluation/make_testset.py --n 30

# Compute metrics
python src/evaluation/run_eval.py --ks 1 3 5 10
python src/evaluation/run_eval.py --with-answers    # also generates answers + abstain signal
```

Output: `data/eval/results_detail.csv` (per question) + `results_summary.csv` (averages).

| Metric | What it tells you |
|---|---|
| `hit@k` | Is the relevant chunk within the first k (0/1) |
| `recall@k` | How many of the relevant chunks made it into the first k |
| `precision@k` | How many of the k retrieved results are relevant |
| `mrr` | Rank position of the first correct result |
| `ndcg@k` | Ranking quality — how high the correct result sits |

**Ground truth can be given two ways:** `relevant_chunk_ids` (precise) or `relevant_pages` (`{source, page}` — more practical). chunk_ids are generated deterministically (`uuid5(source|page|index)`), so they stay stable when the same PDF is re-ingested.

## Configuration experiments

Change these in `.env` and re-run `run_eval.py`, then compare the numbers:

| Variable | Values to try |
|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500/50, 1000/150, 1500/200 |
| `RETRIEVAL_MODE` | `dense` vs `hybrid` (BM25 + dense — makes a noticeable difference on domain-specific terms) |
| `SEARCH_TYPE` | `similarity` vs `mmr` (reduces redundant chunks) |
| `TOP_K` | 3 / 5 / 10 — recall goes up, precision goes down |
| `EMBED_MODEL` | `text-embedding-3-small` vs `-large` |

Note: if you change `RETRIEVAL_MODE` or `EMBED_MODEL`, rebuild the collection: `python src/ingest.py --recreate`.

## Structure

```
src/
  config.py       .env -> single settings object
  vectorstore.py  embedding / LLM / Qdrant factories
  ingest.py       PDF -> cleanup -> chunk -> deterministic id -> Qdrant
  rag_chain.py    retrieve + grounded prompt + cited answer
  app.py          Gradio UI
  evaluation/
    metrics.py       Hit/Recall/Precision/MRR/nDCG
    run_eval.py      run the test set, produce CSVs
    make_testset.py  auto-generate questions from chunks
```

## Notes

- The prompt is forced to say **"This information is not present in the uploaded documents."** whenever the answer isn't in context. Make sure to include `difficulty: negative` cases in your test set — that's the only thing that measures abstain behavior.
- `PyPDFLoader` returns empty text for scanned (image) PDFs. Check with `pdffonts file.pdf`; if there are no fonts, you need OCR.
- `clean_text()` merges line-break hyphenation — noticeably improves chunk quality on PDFs with justified/wrapped text.
