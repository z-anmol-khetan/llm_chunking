#!/usr/bin/env python3
"""
PDF semantic chunker using Qwen2.5-VL.

Pipeline:
  PDF → per-page PNG (pypdfium2) → Qwen2.5-VL → typed chunks (heading/text/table/code)

Usage:
  python pdf_chunker.py document.pdf
  python pdf_chunker.py document.pdf --dpi 150 --pages 1-5 --out chunks.json
"""

import argparse
import base64
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

MODEL_PATH = "/opt/models/qwen2.5-vl-7b/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ_PATH = "/opt/models/qwen2.5-vl-7b/mmproj-Qwen_Qwen2.5-VL-7B-Instruct-bf16.gguf"

EXTRACTION_PROMPT = """You are a document parser. Analyze this PDF page image and extract ALL content as structured chunks.

Rules:
- Split content into logical chunks by type
- Types: "heading", "text", "table", "code"
- For tables: preserve as markdown table with | separators
- For code: preserve exactly as-is inside triple backticks
- For headings: just the heading text
- For text: paragraph text, preserving line breaks between paragraphs

Respond with ONLY a JSON array, no explanation. Example format:
[
  {"type": "heading", "content": "Section Title"},
  {"type": "text", "content": "Paragraph of text here."},
  {"type": "table", "content": "| Col1 | Col2 |\\n|------|------|\\n| A    | B    |"},
  {"type": "code", "content": "```python\\nprint('hello')\\n```"}
]

Extract all content from the page now:"""


def load_model():
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler

    print("Loading Qwen2.5-VL...", flush=True)
    chat_handler = Qwen25VLChatHandler(clip_model_path=MMPROJ_PATH, verbose=False)
    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=8192,
        n_gpu_layers=-1,
        n_threads=8,
        verbose=False,
    )
    print("Model ready.\n")
    return llm


def render_page(pdf: pdfium.PdfDocument, page_idx: int, dpi: int) -> Image.Image:
    page = pdf[page_idx]
    scale = dpi / 72
    bitmap = page.render(scale=scale, rotation=0)
    pil_image = bitmap.to_pil()
    page.close()
    return pil_image



def extract_json(text: str) -> list[dict]:
    """Parse JSON array from model output, tolerating extra text around it."""
    # try direct parse first
    text = text.strip()
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # find first [...] block
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # fallback: return the raw text as a single text chunk
    return [{"type": "text", "content": text}]


def image_to_base64(img: Image.Image) -> str:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_page_chunks(llm, img: Image.Image, page_num: int, source: str) -> list[dict[str, Any]]:
    page_b64 = image_to_base64(img)
    data_uri = f"data:image/png;base64,{page_b64}"

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ],
        max_tokens=2048,
        temperature=0.0,
    )
    raw = response["choices"][0]["message"]["content"]
    chunks = extract_json(raw)

    for chunk in chunks:
        chunk["page"] = page_num
        chunk["source"] = source
        chunk["page_image"] = page_b64   # base64 PNG — maps to Weaviate blob property
        chunk.setdefault("type", "text")
        chunk.setdefault("content", "")

    return chunks


def parse_page_range(spec: str, total: int) -> list[int]:
    """Parse '1-5' or '2,4,6' or '3' into 0-based page indices."""
    indices = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            indices.extend(range(int(start) - 1, min(int(end), total)))
        else:
            idx = int(part) - 1
            if 0 <= idx < total:
                indices.append(idx)
    return sorted(set(indices))


def chunk_pdf(
    pdf_path: str,
    dpi: int = 150,
    pages: str | None = None,
    save_images: bool = False,
) -> list[dict[str, Any]]:
    pdf = pdfium.PdfDocument(pdf_path)
    total_pages = len(pdf)
    page_indices = parse_page_range(pages, total_pages) if pages else list(range(total_pages))

    print(f"PDF: {pdf_path}  ({total_pages} pages total, processing {len(page_indices)})\n")

    llm = load_model()
    all_chunks = []

    img_dir = Path(pdf_path).stem + "_pages" if save_images else None
    if img_dir:
        Path(img_dir).mkdir(exist_ok=True)

    for page_idx in page_indices:
        page_num = page_idx + 1
        print(f"[page {page_num}/{total_pages}] rendering...", end=" ", flush=True)

        img = render_page(pdf, page_idx, dpi)

        if img_dir:
            img_path = Path(img_dir) / f"page_{page_num:04d}.png"
            img.save(img_path)

        print("extracting chunks...", end=" ", flush=True)
        chunks = extract_page_chunks(llm, img, page_num, source=Path(pdf_path).name)
        all_chunks.extend(chunks)

        counts = {}
        for c in chunks:
            counts[c["type"]] = counts.get(c["type"], 0) + 1
        summary = ", ".join(f"{v} {k}" for k, v in counts.items())
        print(f"done ({summary})")

    pdf.close()
    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Semantic PDF chunker using Qwen2.5-VL")
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI (default: 150)")
    parser.add_argument("--pages", help="Page range, e.g. '1-5' or '1,3,5' (default: all)")
    parser.add_argument("--out", help="Save chunks to JSON file")
    parser.add_argument("--save-images", action="store_true", help="Save page PNGs alongside output")
    args = parser.parse_args()

    chunks = chunk_pdf(args.pdf, dpi=args.dpi, pages=args.pages, save_images=args.save_images)

    print(f"\nTotal chunks extracted: {len(chunks)}")

    type_counts = {}
    for c in chunks:
        type_counts[c["type"]] = type_counts.get(c["type"], 0) + 1
    for t, n in sorted(type_counts.items()):
        print(f"  {t}: {n}")

    if args.out:
        Path(args.out).write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
        print(f"\nSaved to {args.out}")
    else:
        print("\n--- chunks preview (first 3) ---")
        for c in chunks[:3]:
            print(json.dumps(c, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
