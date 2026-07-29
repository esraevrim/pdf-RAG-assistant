from __future__ import annotations

import argparse
import re
import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from vectorstore import build_vectorstore_from_documents

NAMESPACE = uuid.UUID("6f1d1b1e-6a4f-5d2e-9c3b-0a1b2c3d4e5f")

SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

_LETTER_SPACED_RUN = re.compile(r"(?<!\S)(?:\w ){2,}\w(?!\S)")


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(?=\w)", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = _LETTER_SPACED_RUN.sub(lambda m: m.group(0).replace(" ", ""), text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


MIN_CHUNK_CHARS = 40

_DATE_TOKEN = re.compile(r"(?<!\d)(\d\s?\d?)[./](\d\s?\d?)[./](\d{2,4})(?!\d)")


def _extract_date(text: str) -> str | None:
    m = _DATE_TOKEN.search(text)
    if not m:
        return None
    day, month = (int(g.replace(" ", "")) for g in m.group(1, 2))
    year = int(m.group(3))
    if year < 100:
        year += 2000
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


_ITEM_HEADING = re.compile(
    r"(?<!\d)(\d{2})\s*[—\-–]\s*(.{3,60}?)(?=\s+Projenin Amac|\s+\d{2}\s*[—\-–]|$)"
)


def _tag_numbered_items(chunks: list[Document]) -> None:
    current: dict[str, dict] = {}
    for c in chunks:
        src = c.metadata["source"]
        matches = list(_ITEM_HEADING.finditer(c.page_content))
        if matches:
            m = matches[-1]
            current[src] = {"number": int(m.group(1)), "title": m.group(2).strip()}
        if src in current:
            c.metadata["item_number"] = current[src]["number"]
            c.metadata["item_title"] = current[src]["title"]


_BOILERPLATE_NGRAM = 8
_BOILERPLATE_MIN_PAGES = 5
_BOILERPLATE_PAGE_FRACTION = 0.4


def _strip_repeated_boilerplate(texts: list[str]) -> list[str]:
    if len(texts) < _BOILERPLATE_MIN_PAGES:
        return texts

    word_lists = [t.split(" ") for t in texts]
    ngram_pages: dict[str, set[int]] = {}
    for pi, words in enumerate(word_lists):
        seen_here = {
            " ".join(words[i : i + _BOILERPLATE_NGRAM])
            for i in range(len(words) - _BOILERPLATE_NGRAM + 1)
        }
        for gram in seen_here:
            ngram_pages.setdefault(gram, set()).add(pi)

    threshold = max(_BOILERPLATE_MIN_PAGES, int(len(texts) * _BOILERPLATE_PAGE_FRACTION))
    boilerplate = {g for g, pages in ngram_pages.items() if len(pages) >= threshold}
    if not boilerplate:
        return texts

    out = []
    for words in word_lists:
        flagged = [False] * len(words)
        for i in range(len(words) - _BOILERPLATE_NGRAM + 1):
            if " ".join(words[i : i + _BOILERPLATE_NGRAM]) in boilerplate:
                for j in range(i, i + _BOILERPLATE_NGRAM):
                    flagged[j] = True
        out.append(" ".join(w for w, f in zip(words, flagged) if not f))
    return out


def load_pdf(path: Path) -> list[Document]:
    pages = PyPDFLoader(str(path)).load()
    texts = _strip_repeated_boilerplate([clean_text(p.page_content) for p in pages])
    docs: list[Document] = []
    for p, content in zip(pages, texts):
        content = re.sub(r"[ \t]{2,}", " ", content).strip()
        if len(content) < 30:
            continue
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                    "page": int(p.metadata.get("page", 0)) + 1,  # 1-indexli
                },
            )
        )
    return docs


def split_documents(docs: list[Document]) -> tuple[list[Document], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    chunks = [c for c in chunks if len(c.page_content) >= MIN_CHUNK_CHARS]

    ids: list[str] = []
    counters: dict[tuple[str, int], int] = {}
    for c in chunks:
        key = (c.metadata["source"], c.metadata["page"])
        idx = counters.get(key, 0)
        counters[key] = idx + 1
        chunk_id = str(uuid.uuid5(NAMESPACE, f"{key[0]}|{key[1]}|{idx}"))
        c.metadata["chunk_id"] = chunk_id
        c.metadata["chunk_index"] = idx
        c.metadata["char_len"] = len(c.page_content)
        date = _extract_date(c.page_content)
        if date:
            c.metadata["date"] = date
        ids.append(chunk_id)
    _tag_numbered_items(chunks)
    return chunks, ids


def ingest(paths: list[Path], recreate: bool = False) -> dict:
    all_docs: list[Document] = []
    for p in paths:
        loaded = load_pdf(p)
        print(f"  {p.name}: {len(loaded)} sayfa okundu")
        all_docs.extend(loaded)

    if not all_docs:
        return {"files": 0, "pages": 0, "chunks": 0}

    chunks, ids = split_documents(all_docs)
    print(f"  toplam {len(chunks)} chunk uretildi -> Qdrant'a yaziliyor...")
    build_vectorstore_from_documents(chunks, ids, force_recreate=recreate)

    return {"files": len(paths), "pages": len(all_docs), "chunks": len(chunks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", help="Belirli PDF yollari")
    ap.add_argument("--recreate", action="store_true", help="Koleksiyonu sil ve yeniden kur")
    args = ap.parse_args()

    if args.files:
        paths = [Path(f) for f in args.files]
    else:
        paths = sorted(settings.pdf_dir.glob("*.pdf"))

    if not paths:
        print(f"PDF bulunamadi: {settings.pdf_dir}")
        return

    print(f"{len(paths)} PDF isleniyor (koleksiyon: {settings.collection})")
    stats = ingest(paths, recreate=args.recreate)
    print(f"Bitti -> {stats}")


if __name__ == "__main__":
    main()
