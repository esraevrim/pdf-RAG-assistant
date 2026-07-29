from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings
from vectorstore import get_client, get_llm

PROMPT = """Asagidaki dokuman parcasindan, cevabi SADECE bu parcada bulunan bir soru uret.

Kurallar:
- Soru parcanin dilinde olsun.
- "Bu metinde", "yukaridaki paragrafta" gibi ifadeler KULLANMA; soru tek basina anlamli olmali.
- Cevap spesifik olsun (sayi, tarih, isim, kural, tanim).
- Parcada boyle bir bilgi yoksa sadece SKIP yaz.

Cikti formati (baska hicbir sey yazma):
SORU: <soru>
CEVAP: <kisa cevap>

PARCA:
{chunk}"""


def fetch_chunks(limit: int) -> list[dict]:
    client = get_client()
    points, _ = client.scroll(
        collection_name=settings.collection, limit=10_000, with_payload=True
    )
    rows = []
    for p in points:
        payload = p.payload or {}
        meta = payload.get("metadata", {})
        text = payload.get("page_content", "")
        if len(text) < 200:
            continue
        rows.append(
            {
                "chunk_id": meta.get("chunk_id", str(p.id)),
                "source": meta.get("source"),
                "page": meta.get("page"),
                "text": text,
            }
        )
    random.shuffle(rows)
    return rows[:limit]


def parse(out: str) -> tuple[str, str] | None:
    if "SKIP" in out.upper():
        return None
    q = a = ""
    for line in out.splitlines():
        if line.upper().startswith("SORU:"):
            q = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CEVAP:"):
            a = line.split(":", 1)[1].strip()
    return (q, a) if q else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=str(settings.eval_dir / "testset.json"))
    args = ap.parse_args()

    llm = get_llm()
    chunks = fetch_chunks(args.n)
    print(f"{len(chunks)} chunk secildi, soru uretiliyor...")

    cases = []
    for i, c in enumerate(chunks, 1):
        raw = llm.invoke(PROMPT.format(chunk=c["text"][:3000])).content
        parsed = parse(str(raw))
        if not parsed:
            continue
        q, a = parsed
        cases.append(
            {
                "id": f"Q{len(cases) + 1:03d}",
                "question": q,
                "expected_answer": a,
                "relevant_chunk_ids": [c["chunk_id"]],
                "relevant_pages": [{"source": c["source"], "page": c["page"]}],
            }
        )
        print(f"  [{i}/{len(chunks)}] {q[:70]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(cases)} soru yazildi -> {out}")
    print("Simdi dosyayi elden gecir: alakasiz/cok kolay sorulari sil, zorluk seviyeleri ekle.")


if __name__ == "__main__":
    main()
