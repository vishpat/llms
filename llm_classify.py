"""Fine-tune Qwen3-0.6B as a spam/ham classifier on the SMS Spam Collection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import transformers
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_PATH = "/home/vishpat/models/Qwen3-0.6B/"
ADAPTER_DIR = Path(__file__).resolve().parent / "spam_classifier_adapter"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

# ── data loading ──────────────────────────────────────────────────────

def load_examples(path: Path) -> list[tuple[str, int]]:
    """Parse the SMSSpamCollection file.

    Returns deduplicated (text, label) tuples where label is 0 (ham) or 1 (spam).
    Conflicting labels for the same normalized text cause all copies to be dropped.
    """
    seen: dict[str, tuple[str, int]] = {}  # normalized → (original, label)
    conflicts: set[str] = set()

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        label, sep, text = stripped.partition("\t")
        if not sep or label not in ("ham", "spam"):
            continue
        text = text.strip()
        key = " ".join(text.casefold().split())

        if key in seen:
            if seen[key][1] != (1 if label == "spam" else 0):
                conflicts.add(key)
        else:
            seen[key] = (text, 1 if label == "spam" else 0)

    for key in conflicts:
        seen.pop(key, None)

    return list(seen.values())


# ── dataset ────────────────────────────────────────────────────────────

class SmsDataset(Dataset):
    def __init__(self, examples: list[tuple[str, int]], tokenizer, max_length: int = 128):
        self.texts = [text for text, _ in examples]
        self.labels = [label for _, label in examples]
        self.encodings = tokenizer(
            self.texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── training ───────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset)
    examples = load_examples(dataset_path)
    print(f"Loaded {len(examples)} examples ({Counter(l for _, l in examples)})")

    # Stratified split
    train_exs, test_exs = train_test_split(
        examples,
        test_size=0.2,
        random_state=42,
        stratify=[label for _, label in examples],
    )
    print(f"Train: {len(train_exs)}  Test: {len(test_exs)}")

    # Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=2,
        dtype=DTYPE,
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(DEVICE)

    # DataLoaders
    train_ds = SmsDataset(train_exs, tokenizer, max_length=args.max_length)
    test_ds = SmsDataset(test_exs, tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # Class weights for imbalance
    label_counts = Counter(l for _, l in train_exs)
    total = sum(label_counts.values())
    weights = torch.tensor(
        [total / label_counts[0], total / label_counts[1]], dtype=DTYPE, device=DEVICE
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0.0
    best_state: dict | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Evaluate
        model.eval()
        all_preds, all_labels = [], []
        with torch.inference_mode():
            for batch in test_loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                outputs = model(**batch)
                preds = outputs.logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(batch["labels"].cpu().tolist())

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)
        prec = precision_score(all_labels, all_preds, pos_label=1, zero_division=0)
        rec = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)

        print(
            f"Epoch {epoch:2d}  loss={total_loss / len(train_loader):.4f}  "
            f"acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            # Snapshot LoRA weights in memory
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    print(f"\nBest validation F1: {best_f1:.4f}")

    # Restore best weights and save
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # Print classification report
    print("\nClassification report (best model):")
    model.eval()
    all_preds, all_labels = [], []
    with torch.inference_mode():
        for batch in test_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())
    print(classification_report(all_labels, all_preds, target_names=["ham", "spam"], digits=4))

    print(f"Adapter saved to {ADAPTER_DIR}")


# ── prediction ─────────────────────────────────────────────────────────

def predict(args: argparse.Namespace) -> None:
    import logging
    logging.getLogger("transformers").setLevel(logging.WARNING)
    transformers.logging.set_verbosity_error()

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"Adapter not found at {ADAPTER_DIR}. Run `train` first.")

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=2,
        dtype=DTYPE,
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.to(DEVICE)
    model.eval()

    encodings = tokenizer(
        list(args.text),
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**encodings)
        preds = outputs.logits.argmax(dim=-1).cpu().tolist()

    for text, pred in zip(args.text, preds):
        label = "spam" if pred == 1 else "ham"
        print(f"[{label}] {text}")


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    # train
    train_parser = sub.add_parser("train")
    train_parser.add_argument(
        "--dataset",
        default="data/SMSSpamCollection",
        help="Path to SMSSpamCollection file",
    )
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--lr", type=float, default=2e-4)
    train_parser.add_argument("--max-length", type=int, default=128)
    train_parser.add_argument("--lora-r", type=int, default=8)
    train_parser.add_argument("--lora-alpha", type=int, default=16)
    train_parser.add_argument("--lora-dropout", type=float, default=0.05)

    # predict
    pred_parser = sub.add_parser("predict")
    pred_parser.add_argument("text", nargs="+", help="Text(s) to classify")

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
