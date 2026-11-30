"""LoRA fine-tuning of the extractor (data from training_data.py).

Loss only on the contract, not the prompt. Chat template + `enable_thinking=false` match inference
(`end_to_end.nl_to_ir`). bf16 + gradient checkpointing fit the 9B model on one 32 GB GPU.

    CUDA_VISIBLE_DEVICES=0 python -m experiments.finetune.train_lora --train data/finetune/sft_sql.jsonl \
        --base Qwen/Qwen3.5-9B --out data/models/adapter_sql --epochs 4 --seed 1337
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import runlog as R  # noqa: E402

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          Trainer, TrainingArguments)

IGNORE = -100


def _chat_ids(tok, system: str, user: str, target: str | None):
    """Prompt ids, and full-sequence ids if `target` is given.

    Renders text then tokenizes, since `apply_chat_template(tokenize=True)` returns a BatchEncoding in
    Transformers 5.x. The prompt ends right where the assistant reply starts."""
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user}]
    kw = {}
    try:
        prompt_text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        kw["enable_thinking"] = False
    except TypeError:
        prompt_text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    if target is None:
        return prompt_ids, None
    full_msgs = msgs + [{"role": "assistant", "content": target}]
    full_text = tok.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, **kw)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    return prompt_ids, full_ids


def build_examples(tok, rows, maxlen):
    out = []
    kept = dropped = 0
    for r in rows:
        prompt_ids, full_ids = _chat_ids(tok, r["system"], r["user"], r["target"])
        if len(full_ids) > maxlen:
            dropped += 1
            continue
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = IGNORE
        out.append({"input_ids": full_ids, "labels": labels})
        kept += 1
    print(f"examples kept={kept} dropped_over_maxlen={dropped}")
    return out


class Collator:
    """Padding collator; takes lists, arrays, tensors, whatever the Trainer hands over."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        # list of example dicts, or one columnar dict
        if isinstance(batch, dict):
            seq_src, lab_src = batch["input_ids"], batch["labels"]
        else:
            seq_src = [b["input_ids"] for b in batch]
            lab_src = [b["labels"] for b in batch]
        seqs = [torch.as_tensor(x, dtype=torch.long).flatten() for x in seq_src]
        labs = [torch.as_tensor(x, dtype=torch.long).flatten() for x in lab_src]
        maxlen = max(int(s.shape[0]) for s in seqs)
        n = len(batch)
        input_ids = torch.full((n, maxlen), self.pad_id, dtype=torch.long)
        labels = torch.full((n, maxlen), IGNORE, dtype=torch.long)
        attn = torch.zeros((n, maxlen), dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            k = int(s.shape[0])
            input_ids[i, :k] = s
            labels[i, :k] = l
            attn[i, :k] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--maxlen", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--load-4bit", action="store_true",
                    help="load the base in 4-bit NF4 (QLoRA), for bases that do not fit one GPU in bf16")
    args = ap.parse_args()
    run = R.start("finetune.train_ir_lora", args, inputs=[args.train])

    rows = [json.loads(l) for l in args.train.read_text().splitlines() if l.strip()]
    print(f"loaded {len(rows)} SFT rows; base={args.base}")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    examples = build_examples(tok, rows, args.maxlen)

    load_kw = dict(torch_dtype=torch.bfloat16, trust_remote_code=True,
                   attn_implementation="eager")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig  # noqa: PLC0415
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kw)
    model.config.use_cache = False
    if args.load_4bit:
        from peft import prepare_model_for_kbit_training  # noqa: PLC0415
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=str(args.out) + "_ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        bf16=True,
        save_strategy="no",
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=examples,
                      data_collator=Collator(tok.pad_token_id))
    trainer.train()

    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    print(f"saved adapter -> {args.out}")
    R.finish(run, outputs=[args.out], counts={"rows": len(rows), "examples": len(examples)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
