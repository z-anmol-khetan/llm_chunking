"""
pdf_chunker/chunker.py
----------------------
Multimodal PDF chunking pipeline using Qwen2.5-VL via llama-cpp-python.

Input  : PDF file path
Output : JSON file with structured chunks (prose / table / figure)

Usage:
    python chunker.py --pdf report.pdf --output chunks.json
"""

import argparse
import base64
import json
import logging
import sys
import time
from pathlib import Path

import fitz  # pymupdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("chunker")


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

MODEL_PATH  = "/opt/models/qwen2.5-vl-7b/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ_PATH = "/opt/models/qwen2.5-vl-7b/mmproj-Qwen_Qwen2.5-VL-7B-Instruct-bf16.gguf"
PAGE_ZOOM   = 2.0       # render DPI multiplier (2.0 ≈ 150 dpi)
MAX_TOKENS  = 2048
TEMPERATURE = 0.0


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def load_model():
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler

    log.info("Loading Qwen2.5-VL...")
    chat_handler = Qwen25VLChatHandler(clip_model_path=MMPROJ_PATH, verbose=False)
    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=8192,
        n_gpu_layers=-1,
        n_threads=8,
        verbose=False,
    )
    log.info("Model ready.")
    return llm


def llm_call(llm, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
    """Call Qwen2.5-VL via llama-cpp-python and return text response."""
    for attempt in range(3):
        try:
            response = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=TEMPERATURE,
            )
            return response["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log.warning(f"LLM call attempt {attempt+1} failed: {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError("LLM call failed after 3 attempts")


def safe_json(text: str) -> list | dict | None:
    """Parse JSON, stripping markdown fences if present."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text  = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract first JSON array/object
        for start, end in [("[", "]"), ("{", "}")]:
            s = text.find(start)
            e = text.rfind(end)
            if s != -1 and e != -1 and e > s:
                try:
                    return json.loads(text[s:e+1])
                except json.JSONDecodeError:
                    pass
    log.warning("Could not parse JSON from LLM response")
    return None


# ─────────────────────────────────────────────
# Stage 1 — Render PDF pages as images
# ─────────────────────────────────────────────

def render_pages(pdf_path: str, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc   = fitz.open(pdf_path)
    pages = []
    mat   = fitz.Matrix(PAGE_ZOOM, PAGE_ZOOM)

    for i, page in enumerate(doc):
        img_path = out_dir / f"page_{i:04d}.png"
        if not img_path.exists():
            pix = page.get_pixmap(matrix=mat)
            pix.save(str(img_path))
        pages.append({"page_num": i, "image_path": str(img_path)})
        log.info(f"Rendered page {i+1}/{len(doc)}")

    doc.close()
    return pages


# ─────────────────────────────────────────────
# Stage 2 — Layout analysis per page
# ─────────────────────────────────────────────

LAYOUT_PROMPT = """You are a document layout analyzer.
Look at this page and identify every distinct content block from top to bottom.

For each block return:
- "type": one of [prose, table, figure, equation, heading, caption, footer, header]
- "description": one sentence describing the content
- "topic": subject matter keyword (e.g. "revenue", "methodology", "abstract")

Rules:
- heading/header/footer/caption are metadata; mark them but they will be attached to adjacent blocks
- Every table, figure, and equation is a separate block even if small
- Prose blocks separated by a clear topic shift should be listed as separate blocks

Return ONLY a valid JSON array. No explanation, no markdown fences."""


def analyze_layout(image_path: str, llm) -> list[dict]:
    img_b64 = encode_image(image_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": LAYOUT_PROMPT},
        ],
    }]
    raw    = llm_call(llm, messages, max_tokens=1024)
    blocks = safe_json(raw)
    if not isinstance(blocks, list):
        log.warning("Layout analysis returned unexpected format; treating page as single prose block")
        return [{"type": "prose", "description": "Full page content", "topic": "unknown"}]
    return blocks


# ─────────────────────────────────────────────
# Stage 3a — Semantic prose chunking
# ─────────────────────────────────────────────

PROSE_CHUNK_PROMPT = """Split the following document text into semantic chunks.

Rules:
- Split at natural topic boundaries, NOT at fixed token counts
- Each chunk must be self-contained and meaningful on its own
- Minimum 2 sentences per chunk, maximum ~15 sentences
- Do NOT cut mid-argument or mid-explanation

For each chunk return:
- "chunk_text": the text of the chunk
- "context": one sentence summary (used for embedding enrichment)
- "topic": subject matter keyword

Text to split:
{text}

Return ONLY a valid JSON array. No explanation, no markdown fences."""


def chunk_prose(text: str, llm) -> list[dict]:
    if len(text.strip()) < 100:
        return [{"chunk_text": text, "context": text[:80], "topic": "unknown"}]

    prompt   = PROSE_CHUNK_PROMPT.format(text=text)
    messages = [{"role": "user", "content": prompt}]
    raw      = llm_call(llm, messages, max_tokens=2048)
    chunks   = safe_json(raw)

    if not isinstance(chunks, list) or not chunks:
        return [{"chunk_text": text, "context": text[:80], "topic": "unknown"}]
    return chunks


# ─────────────────────────────────────────────
# Stage 3b — Table extraction
# ─────────────────────────────────────────────

TABLE_PROMPT = """This page contains a table.
Extract it completely and return a JSON object with exactly two fields:
- "summary": 2-3 sentences describing what the table shows, key values, and trends
- "table_json": the full table as {"headers": [...], "rows": [[...], ...]}

Return ONLY the JSON object. No explanation, no markdown fences."""


def process_table(image_path: str, topic: str, llm) -> dict:
    img_b64  = encode_image(image_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": TABLE_PROMPT},
        ],
    }]
    raw  = llm_call(llm, messages)
    data = safe_json(raw)

    if not isinstance(data, dict):
        data = {"summary": "Table extraction failed", "table_json": {}}

    return {
        "chunk_type": "table",
        "chunk_text": data.get("summary", ""),
        "table_json": json.dumps(data.get("table_json", {})),
        "topic":      topic,
    }


# ─────────────────────────────────────────────
# Stage 3c — Figure captioning
# ─────────────────────────────────────────────

FIGURE_PROMPT = """Describe this figure/chart for use in a semantic search index.
Be specific and dense with information. Include:
- Chart/figure type and what it measures
- All axis labels, units, and legend entries
- Key data values, peaks, trends, or anomalies
- The main takeaway a reader would note

Write 3-5 sentences. No vague language — use the actual numbers and labels you see."""


def process_figure(image_path: str, topic: str, llm) -> dict:
    img_b64  = encode_image(image_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": FIGURE_PROMPT},
        ],
    }]
    caption = llm_call(llm, messages, max_tokens=512)

    return {
        "chunk_type": "figure",
        "chunk_text": caption,
        "image_data": img_b64,
        "image_mime": "image/png",
        "topic":      topic,
    }


# ─────────────────────────────────────────────
# Stage 3d — Equation extraction
# ─────────────────────────────────────────────

EQUATION_PROMPT = """Extract the equation(s) from this image.
Return a JSON object:
- "latex": the equation in LaTeX notation
- "description": one sentence plain-English explanation of what the equation represents

Return ONLY the JSON object."""


def process_equation(image_path: str, topic: str, llm) -> dict:
    img_b64  = encode_image(image_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": EQUATION_PROMPT},
        ],
    }]
    raw  = llm_call(llm, messages, max_tokens=256)
    data = safe_json(raw)

    if not isinstance(data, dict):
        data = {"latex": "", "description": raw}

    chunk_text = f"{data.get('description', '')} LaTeX: {data.get('latex', '')}"
    return {
        "chunk_type": "equation",
        "chunk_text": chunk_text.strip(),
        "topic":      topic,
    }


# ─────────────────────────────────────────────
# Stage 4 — Contextual enrichment text
#           (used for embedding, not stored)
# ─────────────────────────────────────────────

def build_embed_text(chunk: dict, doc_title: str, section: str, page: int) -> str:
    return (
        f"Document: {doc_title}\n"
        f"Section: {section}\n"
        f"Page: {page + 1}\n"
        f"Type: {chunk['chunk_type']}\n"
        f"{chunk['chunk_text']}"
    )


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def extract_prose_text(pdf_path: str, page_num: int) -> str:
    """Fallback: extract raw text from PDF page for prose chunking."""
    doc  = fitz.open(pdf_path)
    text = doc[page_num].get_text("text")
    doc.close()
    return text.strip()


def run_pipeline(pdf_path: str, output_path: str) -> list[dict]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_title = pdf_path.stem
    tmp_dir   = Path("/tmp") / f"chunker_{pdf_path.stem}"

    log.info(f"=== Starting pipeline for: {pdf_path.name} ===")

    llm = load_model()

    # ── Stage 1: render pages ──
    pages = render_pages(str(pdf_path), tmp_dir)
    log.info(f"Rendered {len(pages)} pages")

    all_chunks   = []
    chunk_id     = 0
    current_section = "Introduction"
    pending_heading = None
    prose_done_pages = set()  # track pages already prose-chunked

    for page in pages:
        page_num   = page["page_num"]
        image_path = page["image_path"]
        log.info(f"── Page {page_num + 1}/{len(pages)} ──")

        # ── Stage 2: layout analysis ──
        blocks = analyze_layout(image_path, llm)
        log.info(f"   Found {len(blocks)} blocks: {[b['type'] for b in blocks]}")

        for block in blocks:
            btype = block.get("type", "prose")
            topic = block.get("topic", "unknown")

            # Track section headings
            if btype == "heading":
                pending_heading  = block.get("description", "")
                current_section  = pending_heading
                continue

            # Attach pending heading as context, skip standalone header/footer/caption
            if btype in ("header", "footer"):
                continue

            if btype == "caption":
                # Attach to last chunk
                if all_chunks:
                    all_chunks[-1]["caption"] = block.get("description", "")
                continue

            # ── Stage 3: route by block type ──
            if btype == "prose":
                # Only chunk prose once per page — multiple prose blocks on the
                # same page share the same raw text, re-chunking duplicates output
                if page_num in prose_done_pages:
                    log.info(f"   Skipping duplicate prose block on page {page_num+1}")
                    continue
                raw_text = extract_prose_text(str(pdf_path), page_num)
                if not raw_text:
                    log.warning(f"   No text extracted from page {page_num+1}, skipping prose")
                    continue
                prose_done_pages.add(page_num)
                sub_chunks = chunk_prose(raw_text, llm)
                for sc in sub_chunks:
                    chunk = {
                        "chunk_id":    chunk_id,
                        "chunk_type":  "prose",
                        "chunk_text":  sc.get("chunk_text", ""),
                        "context":     sc.get("context", ""),
                        "topic":       sc.get("topic", topic),
                        "section":     current_section,
                        "page":        page_num,
                        "doc_id":      doc_title,
                        "embed_text":  build_embed_text(
                            {"chunk_type": "prose", "chunk_text": sc.get("chunk_text", "")},
                            doc_title, current_section, page_num
                        ),
                    }
                    all_chunks.append(chunk)
                    chunk_id += 1

            elif btype == "table":
                chunk = process_table(image_path, topic, llm)
                chunk.update({
                    "chunk_id":   chunk_id,
                    "section":    current_section,
                    "page":       page_num,
                    "doc_id":     doc_title,
                    "embed_text": build_embed_text(chunk, doc_title, current_section, page_num),
                })
                all_chunks.append(chunk)
                chunk_id += 1
                log.info(f"   Table chunk extracted")

            elif btype == "figure":
                chunk = process_figure(image_path, topic, llm)
                chunk.update({
                    "chunk_id":   chunk_id,
                    "section":    current_section,
                    "page":       page_num,
                    "doc_id":     doc_title,
                    "embed_text": build_embed_text(chunk, doc_title, current_section, page_num),
                })
                all_chunks.append(chunk)
                chunk_id += 1
                log.info(f"   Figure chunk extracted")

            elif btype == "equation":
                chunk = process_equation(image_path, topic, llm)
                chunk.update({
                    "chunk_id":   chunk_id,
                    "section":    current_section,
                    "page":       page_num,
                    "doc_id":     doc_title,
                    "embed_text": build_embed_text(chunk, doc_title, current_section, page_num),
                })
                all_chunks.append(chunk)
                chunk_id += 1

    # ── Write output ──
    output = {
        "doc_id":      doc_title,
        "source_file": str(pdf_path),
        "total_chunks": len(all_chunks),
        "chunks":      all_chunks,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    log.info(f"=== Done: {len(all_chunks)} chunks → {output_path} ===")
    return all_chunks


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal PDF chunker using Qwen2.5-VL")
    parser.add_argument("--pdf",    required=True,          help="Path to input PDF")
    parser.add_argument("--output", default="chunks.json", help="Output JSON path")
    args = parser.parse_args()

    try:
        run_pipeline(args.pdf, args.output)
    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        sys.exit(1)