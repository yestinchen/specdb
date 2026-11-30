"""Merge a LoRA adapter into its base and save the merged text model (input of inject_text_weights.py).

    python -m experiments.finetune.merge_adapter --base Qwen/Qwen3.5-9B --adapter data/models/adapter_sql \
        --out data/models/merged_sql
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import runlog as R  # noqa: E402

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def _dequantize_4bit(model):
    """Turn merged Linear4bit layers back into plain bf16 Linear.

    merge_and_unload on a 4-bit model merges into the quantized layers and bnb won't `.to(dtype)`. This gives
    a normal checkpoint and keeps what was actually trained (NF4 base + adapter, not bf16 base + adapter).
    Layers go to CPU one at a time so GPU peak is the 4-bit model + one layer."""
    import bitsandbytes as bnb  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415

    n = 0
    for mod in list(model.modules()):
        for child_name, child in list(mod.named_children()):
            if not isinstance(child, bnb.nn.Linear4bit):
                continue
            w = bnb.functional.dequantize_4bit(
                child.weight.data, child.weight.quant_state).to(torch.bfloat16)
            lin = nn.Linear(child.in_features, child.out_features,
                            bias=child.bias is not None, dtype=torch.bfloat16)
            lin.weight.data = w.cpu()
            if child.bias is not None:
                lin.bias.data = child.bias.data.to(torch.bfloat16).cpu()
            setattr(mod, child_name, lin)
            n += 1
            del w
    torch.cuda.empty_cache()
    print(f"dequantized {n} Linear4bit layers -> bf16")
    # transformers still flags the model as quantized (refuses .to(dtype), writes a 4-bit config); clear that
    for attr in ("quantization_config", "_pre_quantization_dtype"):
        if hasattr(model.config, attr):
            delattr(model.config, attr)
    for attr in ("hf_quantizer", "is_quantized", "is_loaded_in_4bit"):
        if hasattr(model, attr):
            try:
                setattr(model, attr, None if attr == "hf_quantizer" else False)
            except AttributeError:
                pass
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--from-4bit", action="store_true",
                    help="the adapter was trained with --load-4bit (QLoRA). A LoRA "
                         "trained against NF4 weights partly encodes a correction "
                         "for that quantization, so merging it into the bf16 base "
                         "yields a DIFFERENT model: measured on Coder-14B, IR-exact "
                         "fell 0.75 -> 0.438 with 85 unparseable outputs. This loads "
                         "the base in NF4, merges there, and saves the dequantized "
                         "result, which is the function that was actually trained.")
    args = ap.parse_args()
    run = R.start("finetune.merge_adapter", args)      # base/adapter are dirs, already in args

    print(f"loading base {args.base}" + (" (NF4)" if args.from_4bit else ""))
    load_kw = dict(dtype=torch.bfloat16, trust_remote_code=True,
                   attn_implementation="eager")
    if args.from_4bit:
        from transformers import BitsAndBytesConfig  # noqa: PLC0415
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        load_kw["device_map"] = {"": 0}
    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kw)
    print(f"applying adapter {args.adapter}")
    model = PeftModel.from_pretrained(base, str(args.adapter))
    print("merging ...")
    model = model.merge_and_unload()
    if args.from_4bit:
        model = _dequantize_4bit(model)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(str(args.out))
    print(f"saved merged model -> {args.out}")
    R.finish(run, outputs=[args.out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
