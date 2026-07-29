from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import settings
from vectorstore import get_date_extremes, get_items_by_number, get_llm, get_vectorstore

DATE_RANGE_PATTERN = re.compile(
    r"başlan[gğ]ıç|bitiş|ilk tarih|son tarih|tarih aralığı|"
    r"hangi tarihler|ne zaman başla|ne zaman bit",
    re.IGNORECASE,
)

NUMBERED_ITEM_PATTERN = re.compile(r"(\d{1,2})\s*\.?\s*proje|proje\s*(\d{1,2})\b", re.IGNORECASE)

SYSTEM_PROMPT = """Sen yuklenen PDF dokumanlari uzerinde calisan bir dokuman asistanisin.

KURALLAR:
1. Cevap vermeden once BAGLAM bolumundeki TUM parcalari ([1], [2], [3]... hepsini) dikkatlice oku; parcalar ayni konunun devami olabilir, sadece ilk parcayla yetinme.
2. BAGLAM'da bir liste, madde madde siralama veya birden fazla alt basliga (orn. 1/2/3/4) sahip bir yapi varsa, TUMUNU cevaba dahil et; sadece ilk birkac maddeyi verip durma.
3. Cevabi SADECE BAGLAM bolumundeki bilgilere dayandir. Kendi genel bilgini kullanma.
4. Sorunun cevabi BAGLAM'da hicbir sekilde yoksa SADECE aynen sunu yaz: "Bu bilgi yuklenen dokumanlarda bulunmuyor." Baska hicbir sey ekleme.
5. Cevabi kismen de olsa verebiliyorsan bu cumleyi KESINLIKLE kullanma; bunun yerine bulunan kismi ver ve ayrica neyin bulunamadigini belirt.
6. Her iddianin sonuna kaynak ekle: [dosya_adi.pdf, s.12] (dosya_adi.pdf yerine BAGLAM'daki gercek dosya adini yaz).
7. Baglamdaki sayilari, tarihleri ve isimleri degistirmeden aktar. Tahmin yurutme.
8. Cevabi soruyla ayni dilde yaz.

BAGLAM:
{context}"""

USER_PROMPT = "Soru: {question}"

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
)


@dataclass
class RagResult:
    answer: str
    documents: list[Document] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def sources(self) -> list[dict]:
        return [
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "chunk_id": d.metadata.get("chunk_id"),
                "score": d.metadata.get("_score"),
            }
            for d in self.documents
        ]


def format_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        head = f"[{i}] {d.metadata.get('source')}, s.{d.metadata.get('page')}"
        parts.append(f"{head}\n{d.page_content}")
    return "\n\n---\n\n".join(parts) if parts else "(baglam bos)"


def retrieve(question: str, k: int | None = None) -> list[Document]:
    k = k or settings.top_k
    vs = get_vectorstore()

    if settings.search_type == "mmr":
        docs = vs.max_marginal_relevance_search(
            question, k=k, fetch_k=settings.mmr_fetch_k
        )
        return docs

    scored = vs.similarity_search_with_score(question, k=k)
    docs = []
    for doc, score in scored:
        doc.metadata["_score"] = round(float(score), 4)
        docs.append(doc)
    return docs


def _augment_with_date_extremes(question: str, docs: list[Document]) -> list[Document]:
    if not DATE_RANGE_PATTERN.search(question):
        return docs
    sources = {d.metadata.get("source") for d in docs if d.metadata.get("source")}
    extra: list[Document] = []
    for src in sources:
        earliest, latest = get_date_extremes(src)
        if not earliest or not latest:
            continue
        extra.append(Document(
            page_content=f"Gunluk kayitlara gore baslangic tarihi: {earliest['date']}.",
            metadata={"source": src, "page": earliest["page"], "chunk_id": earliest["chunk_id"]},
        ))
        if latest["chunk_id"] != earliest["chunk_id"]:
            extra.append(Document(
                page_content=f"Gunluk kayitlara gore bitis tarihi: {latest['date']}.",
                metadata={"source": src, "page": latest["page"], "chunk_id": latest["chunk_id"]},
            ))
    return extra if extra else docs


def _augment_with_numbered_item(question: str, docs: list[Document]) -> list[Document]:
    m = NUMBERED_ITEM_PATTERN.search(question)
    if not m:
        return docs
    number = int(m.group(1) or m.group(2))
    sources = [s for s in {d.metadata.get("source") for d in docs} if s]

    items: list[dict] = []
    for src in sources:
        items.extend(get_items_by_number(number, source=src))
    if not items:
        items = get_items_by_number(number)
    if not items:
        return docs

    result = [
        Document(
            page_content=it["text"],
            metadata={"source": it["source"], "page": it["page"], "chunk_id": it["chunk_id"]},
        )
        for it in items
    ]
    first = items[0]
    if first.get("title"):
        bridge = Document(
            page_content=f"{number} numarali madde/proje: {first['title']}.",
            metadata={"source": first["source"], "page": first["page"], "chunk_id": first["chunk_id"]},
        )
        result = [bridge] + result
    return result


def answer(question: str, k: int | None = None) -> RagResult:
    t0 = time.perf_counter()
    docs = retrieve(question, k=k)
    docs = _augment_with_date_extremes(question, docs)
    docs = _augment_with_numbered_item(question, docs)
    chain = prompt | get_llm() | StrOutputParser()
    text = chain.invoke({"context": format_context(docs), "question": question})
    return RagResult(
        answer=text.strip(),
        documents=docs,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Bu dokumanlar ne hakkinda?"
    res = answer(q)
    print(res.answer)
    print("\n--- Kaynaklar ---")
    for s in res.sources:
        print(s)
    print(f"\n{res.latency_ms} ms")
