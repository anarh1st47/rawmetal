#!/usr/bin/env python3
"""Compare rawmetal top logits & argmax directly against MLX (Qwen3.8) or MTPLX (Inkling 2 Mini)."""
import argparse
import json
import math
import os
import subprocess
import sys


def resolve_tokens(model_dir, tokens_csv, prompt):
    if tokens_csv is not None:
        toks = [int(x.strip()) for x in tokens_csv.split(",") if x.strip()]
        if not toks:
            raise SystemExit("Error: --tokens produced an empty token list.")
        return toks
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        try:
            from tokenizers import Tokenizer as HFTokenizer
            ids = HFTokenizer.from_file(tok_json).encode(prompt, add_special_tokens=False).ids
            if ids:
                return ids
        except ImportError:
            pass
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(model_dir).encode(prompt, add_special_tokens=False)
    if not ids:
        raise SystemExit(f"Error: prompt {prompt!r} tokenized to 0 tokens.")
    return ids


def run_rawmetal(binary, model_dir, tokens, top=10, extra_args=None):
    cmd = [binary, "verify", "--model", model_dir, "--tokens", ",".join(map(str, tokens)), "--top", str(top)]
    if extra_args:
        cmd.extend(extra_args)
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    json_lines = [l for l in out.splitlines() if l.strip().startswith("{")]
    if not json_lines:
        raise RuntimeError(f"No JSON payload in rawmetal verify output:\n{out}")
    return json.loads(json_lines[-1])


def run_qwen_ref(model_dir, tokens, top_k=10):
    import mlx.core as mx
    try:
        from mlx_vlm import load
        model, _ = load(model_dir)
    except Exception:
        from mlx_lm import load
        model, _ = load(model_dir)
    x = mx.array([tokens], dtype=mx.int32)
    lm = getattr(model, "language_model", model)
    out = lm(x)
    logits = (out.logits if hasattr(out, "logits") else out)[0, -1].astype(mx.float32)
    mx.eval(logits)
    arr = logits.tolist()
    top = sorted(enumerate(arr), key=lambda kv: kv[1], reverse=True)[:top_k]
    return {"top": [[i, round(v, 6)] for i, v in top], "argmax": top[0][0]}


def run_inkling_ref(model_dir, tokens, top_k=10):
    import mlx.core as mx
    from mtplx.models.inkling.model import load_target
    model, _, _ = load_target(model_dir)
    x = mx.array([tokens], dtype=mx.int32)
    logits = model(x)[0, -1].astype(mx.float32)
    mx.eval(logits)
    arr = logits.tolist()
    top = sorted(enumerate(arr), key=lambda kv: kv[1], reverse=True)[:top_k]
    return {"top": [[i, round(v, 6)] for i, v in top], "argmax": top[0][0]}


def main():
    ap = argparse.ArgumentParser(description="Verify rawmetal logits against MLX/MTPLX reference.")
    ap.add_argument("--binary", default="./build/rawmetal")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", choices=["qwen38", "inkling2"], required=True)
    ap.add_argument("--prompt", default="Hello, how are you?", help="Prompt tokenized with target model's tokenizer when --tokens is omitted")
    ap.add_argument("--tokens", default=None, help="Optional comma-separated token IDs overriding --prompt")
    ap.add_argument("--top", type=int, default=10, help="Number of top logits to compare")
    ap.add_argument("--kv-bits", type=int, default=16, choices=[4, 8, 16], help="KV cache precision for rawmetal (default: 16 for exact FP16 parity)")
    ane_grp = ap.add_mutually_exclusive_group()
    ane_grp.add_argument("--no-ane-share", dest="ane_share", action="store_false", help="Disable ANE-Share for exact GPU parity (default)")
    ane_grp.add_argument("--ane-share", dest="ane_share", action="store_true", help="Enable ANE-Share when comparing against reference")
    ap.set_defaults(ane_share=False)
    ap.add_argument("--ane-tag", default=None, help="Optional --ane-tag forwarded to rawmetal when --ane-share is set")
    ap.add_argument("--max-diff", type=float, default=None, help="Max allowed abs logit diff on shared top-5 (default: 0.25 GPU / 1.5 ANE-Share)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to rawmetal verify (repeatable)")
    args = ap.parse_args()

    toks = resolve_tokens(args.model, args.tokens, args.prompt)
    extra = ["--kv-bits", str(args.kv_bits)]
    if args.ane_share:
        extra.append("--ane-share")
        if args.ane_tag:
            extra.extend(["--ane-tag", args.ane_tag])
    else:
        extra.extend(["--no-ane-share", "--ane-models", "none"])
    extra.extend(args.extra_arg)

    max_diff_limit = args.max_diff if args.max_diff is not None else (1.5 if args.ane_share else 0.25)

    mi = run_rawmetal(args.binary, args.model, toks, top=args.top, extra_args=extra)
    ref = run_qwen_ref(args.model, toks, top_k=args.top) if args.arch == "qwen38" else run_inkling_ref(args.model, toks, top_k=args.top)

    print("tokens:", toks)
    print("rawmetal   argmax:", mi["gpu_argmax"], "top5:", mi["top"][:5])
    print("reference argmax:", ref["argmax"], "top5:", ref["top"][:5])
    mi_map = dict(mi["top"])
    ref_top5 = ref["top"][:5]
    finite_ok = (
        all(math.isfinite(v) for _, v in mi["top"])
        and all(math.isfinite(v) for _, v in ref_top5)
    )
    diffs = [abs(mi_map[i] - v) for i, v in ref_top5 if i in mi_map]
    max_diff = max(diffs) if (diffs and finite_ok) else float("inf")
    argmax_ok = (
        finite_ok
        and len(mi["top"]) > 0
        and (mi["gpu_argmax"] == mi["top"][0][0])
        and (mi["gpu_argmax"] == ref["argmax"])
    )
    diff_ok = finite_ok and (len(diffs) == len(ref_top5)) and math.isfinite(max_diff) and (max_diff <= max_diff_limit)
    print(
        f"top-1 match: {argmax_ok} | finite: {finite_ok} | shared top5: {len(diffs)}/{len(ref_top5)} | "
        f"max diff: {max_diff:.6f} (limit {max_diff_limit:.6f}, pass={diff_ok})"
    )
    sys.exit(0 if (argmax_ok and diff_ok) else 1)


if __name__ == "__main__":
    main()
