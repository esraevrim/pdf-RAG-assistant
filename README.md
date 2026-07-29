# 02 — PDF RAG & Qdrant Assistant

Yüklenen PDF'ler üzerinde soru-cevap yapan, cevabı **sadece dokümanlardaki bilgiye** dayandıran bir RAG sistemi. Retriever performansı MRR / nDCG@K / Recall@K ile ölçülüyor.

```
PDF → chunk → embedding → Qdrant → semantic search → context → LLM → atıflı cevap
                                          ↓
                                   evaluation (MRR, nDCG@K, Recall@K)
```

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # sonra .env icini doldur

docker compose up -d            # Qdrant -> http://localhost:6333/dashboard
```

## Kullanım

```bash
# 1) PDF'leri data/pdfs/ icine koy, sonra:
python src/ingest.py

# 2) Arayuzu ac
python src/app.py               # http://127.0.0.1:7860

# CLI'dan tek soru:
python src/rag_chain.py "yillik izin kac gun"
```

## Değerlendirme

```bash
# Otomatik golden set taslagi uret (sonra elle duzelt!)
python src/evaluation/make_testset.py --n 30

# Metrikleri hesapla
python src/evaluation/run_eval.py --ks 1 3 5 10
python src/evaluation/run_eval.py --with-answers    # cevap uretimi + abstain sinyali
```

Çıktı: `data/eval/results_detail.csv` (soru bazlı) + `results_summary.csv` (ortalamalar).

| Metrik | Ne söyler |
|---|---|
| `hit@k` | İlgili chunk ilk k içinde var mı (0/1) |
| `recall@k` | İlgili chunk'ların kaçı ilk k'ya girdi |
| `precision@k` | Getirilen k sonucun kaçı ilgili |
| `mrr` | İlk doğru sonucun sıralamadaki yeri |
| `ndcg@k` | Sıralama kalitesi — doğru sonuç ne kadar üstte |

**Ground truth iki şekilde verilebilir:** `relevant_chunk_ids` (hassas) veya `relevant_pages` (`{source, page}` — daha pratik). chunk_id'ler deterministik üretiliyor (`uuid5(source|page|index)`), yani aynı PDF yeniden indekslenince id değişmiyor.

## Ayar deneyleri

`.env` içinden değiştirip `run_eval.py`'ı tekrar çalıştır, sayıları karşılaştır:

| Değişken | Deneyecekler |
|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500/50, 1000/150, 1500/200 |
| `RETRIEVAL_MODE` | `dense` vs `hybrid` (BM25 + dense — Türkçe özel terimlerde belirgin fark yapar) |
| `SEARCH_TYPE` | `similarity` vs `mmr` (tekrar eden chunk'ları azaltır) |
| `TOP_K` | 3 / 5 / 10 — recall artar, precision düşer |
| `EMBED_MODEL` | `text-embedding-3-small` vs `-large` |

Not: `RETRIEVAL_MODE` veya `EMBED_MODEL` değişirse koleksiyonu yeniden kur: `python src/ingest.py --recreate`.

## Yapı

```
src/
  config.py       .env -> tek ayar objesi
  vectorstore.py  embedding / LLM / Qdrant fabrikalari
  ingest.py       PDF -> temizlik -> chunk -> deterministik id -> Qdrant
  rag_chain.py    retrieve + grounded prompt + atifli cevap
  app.py          Gradio arayuzu
  evaluation/
    metrics.py       Hit/Recall/Precision/MRR/nDCG
    run_eval.py      test setini calistir, CSV uret
    make_testset.py  chunk'lardan otomatik soru uretimi
```

## Notlar

- Prompt, bağlamda cevap yoksa **"Bu bilgi yüklenen dokümanlarda bulunmuyor."** demeye zorlanıyor. Test setine mutlaka `difficulty: negative` vakaları koy — abstain davranışını ölçen tek şey o.
- Taranmış (görsel) PDF'lerde `PyPDFLoader` boş döner. `pdffonts dosya.pdf` ile kontrol et; font yoksa OCR gerekir.
- `clean_text()` satır sonu tirelemelerini birleştiriyor — Türkçe PDF'lerde chunk kalitesini gözle görülür artırıyor.
