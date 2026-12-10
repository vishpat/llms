import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

MODEL_PATH = "/home/vishpat/models/Qwen3-0.6B/"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reply with local Qwen3-0.6B.")
    parser.add_argument("prompt", help="Prompt text (quote it if it contains spaces)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tokenizer is None:
        raise RuntimeError(f"Could not load the tokenizer from {MODEL_PATH}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=dtype, local_files_only=True
    ).to(device).eval()

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if not isinstance(inputs, BatchEncoding):
        raise TypeError("Expected the chat template to return tokenized inputs")
    inputs = inputs.to(device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.8)

    new_tokens = output[:, inputs["input_ids"].shape[-1]:]
    reply = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
    print(reply.strip())


if __name__ == "__main__":
    main()
