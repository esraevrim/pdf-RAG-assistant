from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr

from config import settings
from ingest import ingest
from rag_chain import answer
from vectorstore import collection_exists, get_client


def collection_info() -> str:
    if not collection_exists():
        return "Koleksiyon henuz olusturulmadi. PDF yukleyip **Indeksle**'ye bas."
    info = get_client().get_collection(settings.collection)
    return (
        f"**Koleksiyon:** `{settings.collection}` &nbsp;|&nbsp; "
        f"**Chunk:** {info.points_count} &nbsp;|&nbsp; "
        f"**Mod:** {settings.retrieval_mode}/{settings.search_type} &nbsp;|&nbsp; "
        f"**top_k:** {settings.top_k}"
    )


def handle_ingest(files, recreate: bool):
    if not files:
        return "Once PDF sec.", collection_info()

    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        src = Path(f)
        dst = settings.pdf_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy(src, dst)
        paths.append(dst)

    stats = ingest(paths, recreate=recreate)
    msg = (
        f"{stats['files']} PDF islendi -> {stats['pages']} sayfa, "
        f"{stats['chunks']} chunk indekslendi."
    )
    return msg, collection_info()


def handle_chat(message: str, history: list, k: int):
    if not message.strip():
        return history, ""
    try:
        res = answer(message, k=int(k))
    except RuntimeError as e:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": str(e)},
        ]
        return history, ""

    lines = ["| # | Dosya | Sayfa | Skor |", "|---|---|---|---|"]
    for i, s in enumerate(res.sources, 1):
        lines.append(f"| {i} | {s['source']} | {s['page']} | {s['score'] if s['score'] is not None else '-'} |")
    lines.append(f"\n_Sure: {res.latency_ms} ms_")

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": res.answer},
    ]
    return history, "\n".join(lines)


with gr.Blocks(title="PDF RAG & Qdrant Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# PDF RAG & Qdrant Assistant")
    status_md = gr.Markdown(collection_info())

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1) Dokuman yukle")
            file_in = gr.File(
                label="PDF dosyalari", file_count="multiple", file_types=[".pdf"]
            )
            recreate_cb = gr.Checkbox(label="Koleksiyonu sifirla", value=False)
            ingest_btn = gr.Button("Indeksle", variant="primary")
            ingest_out = gr.Textbox(label="Durum", lines=2, interactive=False)

            gr.Markdown("### Ayarlar")
            k_slider = gr.Slider(1, 15, value=settings.top_k, step=1, label="top_k")

        with gr.Column(scale=2):
            gr.Markdown("### 2) Soru sor")
            chatbot = gr.Chatbot(height=430, type="messages", label="Sohbet")
            msg_in = gr.Textbox(
                placeholder="Dokumanlarla ilgili sorunu yaz...", label="", lines=2
            )
            with gr.Row():
                send_btn = gr.Button("Gonder", variant="primary")
                clear_btn = gr.Button("Temizle")
            sources_md = gr.Markdown("_Kaynaklar burada listelenecek._")

    ingest_btn.click(
        handle_ingest, [file_in, recreate_cb], [ingest_out, status_md]
    )
    send_btn.click(handle_chat, [msg_in, chatbot, k_slider], [chatbot, sources_md]).then(
        lambda: "", None, msg_in
    )
    msg_in.submit(handle_chat, [msg_in, chatbot, k_slider], [chatbot, sources_md]).then(
        lambda: "", None, msg_in
    )
    clear_btn.click(lambda: ([], "_Kaynaklar burada listelenecek._"), None, [chatbot, sources_md])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
