#!/usr/bin/env python3
"""Ask questions about an image using Qwen2.5-VL via llama-cpp-python."""

import base64
import sys

MODEL_PATH = "/opt/models/qwen2.5-vl-7b/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ_PATH = "/opt/models/qwen2.5-vl-7b/mmproj-Qwen_Qwen2.5-VL-7B-Instruct-bf16.gguf"


def load_model():
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen25VLChatHandler

    chat_handler = Qwen25VLChatHandler(
        clip_model_path=MMPROJ_PATH,
        verbose=False,
    )
    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=4096,
        n_gpu_layers=-1,
        n_threads=8,
        verbose=False,
    )
    return llm


def image_uri(image_path: str) -> str:
    ext = image_path.rsplit(".", 1)[-1].lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/png")
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{data}"


def ask(llm, image_path: str, question: str, max_tokens: int = 512) -> str:
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri(image_path)}},
                    {"type": "text", "text": question},
                ],
            }
        ],
        max_tokens=max_tokens,
    )
    return response["choices"][0]["message"]["content"].strip()


def interactive(llm, image_path: str):
    print(f"Image: {image_path}")
    print("Type your question and press Enter. Ctrl+C or 'exit' to quit.\n")
    while True:
        try:
            question = input("Q: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not question or question.lower() == "exit":
            break
        print(f"A: {ask(llm, image_path, question)}\n")


def main():
    args = sys.argv[1:]

    if not args:
        print("Usage:")
        print("  ask_image.py <image> <question>   # single question")
        print("  ask_image.py <image>              # interactive mode")
        sys.exit(1)

    image_path = args[0]
    question = " ".join(args[1:]) if len(args) > 1 else None

    print("Loading model...", flush=True)
    llm = load_model()
    print("Model ready.\n")

    if question:
        print(ask(llm, image_path, question))
    else:
        interactive(llm, image_path)


if __name__ == "__main__":
    main()
