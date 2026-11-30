"""Put the fine-tuned text weights back into the full Qwen3.5-9B checkpoint so vLLM can serve it.

We fine-tune the text-only view (`Qwen3_5ForCausalLM`) but vLLM only knows the multimodal arch. So: copy
`model.X` -> `model.language_model.X` (lm_head as is), keep the base vision tower, save with the base
tokenizer/processor files. CPU only.

    python -m experiments.finetune.inject_text_weights --base Qwen/Qwen3.5-9B \
        --merged-text data/models/merged_sql --out data/models/qwen3.5-9b-ft-sql
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import runlog as R  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

import torch  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,  # noqa: E402
                          AutoTokenizer)


PROCESSOR_FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "merges.txt", "vocab.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--merged-text", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run = R.start("finetune.inject_text_weights", args)      # inputs are model dirs, already in args

    print("loading full multimodal base ...")
    full = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="eager")
    print("loading merged text tower ...")
    text = AutoModelForCausalLM.from_pretrained(
        args.merged_text, dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="eager")

    full_keys = set(full.state_dict().keys())
    update = {}
    missing = []
    for k, v in text.state_dict().items():
        fk = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
        if fk in full_keys:
            update[fk] = v
        else:
            missing.append((k, fk))
    print(f"mapped {len(update)}/{len(text.state_dict())} text params "
          f"(unmapped: {len(missing)})")
    if missing[:3]:
        print("  sample unmapped:", missing[:3])

    res = full.load_state_dict(update, strict=False)
    # vision tower + connector stay from base; only those should be missing, never text keys
    still_missing = [k for k in res.missing_keys if "language_model" in k]
    print(f"language-model keys NOT overwritten (should be 0): {len(still_missing)}")
    if still_missing[:3]:
        print("  ", still_missing[:3])

    args.out.mkdir(parents=True, exist_ok=True)
    full.save_pretrained(str(args.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(str(args.out))
    # vLLM needs these for the multimodal arch
    for name in PROCESSOR_FILES:
        if not (args.out / name).exists():
            src = Path(args.base) / name if Path(args.base).is_dir() else \
                Path(hf_hub_download(args.base, name, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1"))
            shutil.copyfile(src, args.out / name)
    print(f"saved full fine-tuned multimodal checkpoint -> {args.out}")
    R.finish(run, outputs=[args.out], counts={"mapped": len(update), "unmapped": len(missing),
                                              "language_keys_not_overwritten": len(still_missing)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
