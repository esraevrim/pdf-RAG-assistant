from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config import settings
from metrics import evaluate_single
from rag_chain import answer, retrieve


def gold_keys(case: dict) -> tuple[set, str]:
    if case.get("relevant_chunk_ids"):
        return set(case["relevant_chunk_ids"]), "chunk_id"
    pages = case.get("relevant_pages") or []
    return {(p["source"], int(p["page"])) for p in pages}, "page"


def doc_key(doc, mode: str):
    if mode == "chunk_id":
        return doc.metadata.get("chunk_id")
    return (doc.metadata.get("source"), int(doc.metadata.get("page", -1)))


def run(testset_path: Path, ks: list[int], with_answers: bool) -> pd.DataFrame:
    cases = json.loads(testset_path.read_text(encoding="utf-8"))
    max_k = max(ks)
    rows = []

    for case in cases:
        gold, mode = gold_keys(case)
        if not gold:
            print(f"[atlandi] {case.get('id')}: ground truth yok")
            continue

        t0 = time.perf_counter()
        docs = retrieve(case["question"], k=max_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        relevance = [1 if doc_key(d, mode) in gold else 0 for d in docs]
        row = {
            "id": case.get("id"),
            "question": case["question"],
            "match_mode": mode,
            "n_relevant": len(gold),
            "retrieval_ms": round(retrieval_ms, 1),
            **evaluate_single(relevance, len(gold), ks),
            "retrieved": " | ".join(
                f"{d.metadata.get('source')}#{d.metadata.get('page')}" for d in docs
            ),
        }

        if with_answers:
            res = answer(case["question"], k=settings.top_k)
            row["answer"] = res.answer
            row["expected_answer"] = case.get("expected_answer", "")
            row["abstained"] = int("bulunmuyor" in res.answer.lower())
            row["answer_ms"] = res.latency_ms

        rows.append(row)

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    cols = ["mrr"] + [
        f"{m}@{k}" for k in ks for m in ("hit", "recall", "precision", "ndcg")
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].mean().round(4).to_frame("mean")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(settings.eval_dir / "testset.json"))
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 3, 5, 10])
    ap.add_argument("--with-answers", action="store_true")
    ap.add_argument("--out", default=str(settings.eval_dir / "results"))
    args = ap.parse_args()

    testset_path = Path(args.testset)
    if not testset_path.exists():
        print(f"Test seti bulunamadi: {testset_path}")
        return

    df = run(testset_path, args.ks, args.with_answers)
    if df.empty:
        print("Degerlendirilecek soru yok.")
        return

    summary = summarize(df, args.ks)

    print("\n=== ORNEK BAZLI ===")
    show = ["id", "mrr"] + [c for c in df.columns if c.startswith(("recall@", "ndcg@"))]
    print(df[show].to_string(index=False))

    print(f"\n=== OZET (n={len(df)}, mod={settings.retrieval_mode}/{settings.search_type}) ===")
    print(summary.to_string())
    print(f"\nOrtalama retrieval suresi: {df['retrieval_ms'].mean():.1f} ms")

    out_base = Path(args.out)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{out_base}_detail.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(f"{out_base}_summary.csv", encoding="utf-8-sig")
    print(f"\nKaydedildi: {out_base}_detail.csv / {out_base}_summary.csv")


if __name__ == "__main__":
    main()
