#!/usr/bin/env python3
"""
Quality & Long-Context Evaluation for Quest Query-Aware Block-Sparse Attention:
  1. Exact 4k Dense baseline check (needle strictly outside 128-token sink window)
  2. 32k-prefix WikiText-2 PPL + Top-256+Tail KL + Top-1/Top-5 (Dense vs Quest-8192 vs Quest-12288)
  3. Isolated fresh-server sweep at 32k / 64k / 128k for Quest(8192) with 10%-depth (>=512 tok) + 50%-mid needles
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harden_suite as hs


def run_single_ctx(label, n_tok, corpus_ids, tok, sparse_budget, mid_needle=True, kv_bits=8, use_ane_share=True):
    cmd = [
        hs.BIN, "serve", "--model", hs.MODEL,
        "--max-seq", "131072", "--kv-bits", str(kv_bits),
        "--host", "127.0.0.1", "--port", str(hs.PORT),
    ]
    if use_ane_share:
        cmd += ["--ane-tag", "auto", "--ane-share"]
    else:
        cmd += ["--ane-models", "none", "--no-ane-share"]
    if sparse_budget > 0:
        cmd += ["--sparse-kv-budget", str(sparse_budget)]
    tag = f"dense_{label}" if sparse_budget == 0 else f"quest{sparse_budget}_{label}"
    log_path = os.path.join(hs.OUT_DIR, f"long_ctx_{tag}.log")
    # Place needle_top strictly outside Quest's 128-token dense sink window (>=512 tok / 10% depth)
    # and needle_mid at 50% depth (strictly outside the 2048-token dense recent window).
    top_pos = max(512, n_tok // 10)
    mid_pos = n_tok // 2
    if top_pos >= mid_pos - 256:
        top_pos = max(512, min(n_tok - 2560, n_tok // 4))
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            mid, load_s = hs.wait_ready(proc)
            if not mid:
                raise RuntimeError(f"Failed to start server for {tag}")
            if use_ane_share:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as lf_chk:
                    hs.assert_ane_share_active(lf_chk.read(), f"quest:{tag}", require_ane_share=True)
            hs.stream_chat(mid, [{"role": "user", "content": "Reply OK."}], 8, temp=0.0)

            needle_top = f"NEEDLE_CODE_{label}_7391"
            needle_mid = f"MID_VAULT_{label}_4928"
            if mid_needle:
                body = (
                    tok.decode(corpus_ids[:top_pos], skip_special_tokens=True)
                    + f"\n\nEditor's note: the opening archive reference identifier is {needle_top}.\n\n"
                    + tok.decode(corpus_ids[top_pos:mid_pos], skip_special_tokens=True)
                    + f"\n\nSecondary record: the midpoint storage vault identifier is {needle_mid}.\n\n"
                    + tok.decode(corpus_ids[mid_pos:n_tok], skip_special_tokens=True)
                )
                prompt = (
                    f"[ctx_sweep_{label}_{int(time.time())}]\n\n"
                    f"{body}\n\n"
                    f"First state both exact identifiers embedded in the document (the earlier reference code and the later vault code), "
                    f"then write a concise 200-word technical summary of the themes above."
                )
            else:
                body = (
                    tok.decode(corpus_ids[:top_pos], skip_special_tokens=True)
                    + f"\n\nEditor's note: the opening archive reference identifier is {needle_top}.\n\n"
                    + tok.decode(corpus_ids[top_pos:n_tok], skip_special_tokens=True)
                )
                prompt = (
                    f"[ctx_sweep_{label}_{int(time.time())}]\n\n"
                    f"{body}\n\n"
                    f"First state the exact reference identifier embedded earlier in the document, then write a concise 200-word technical summary of the themes above."
                )
            r = hs.stream_chat(mid, [{"role": "user", "content": prompt}], 256, temp=0.0, timeout=1500)
            mem = hs.measure_mem(proc.pid)
            hit_top = needle_top in r["text"]
            hit_mid = (needle_mid in r["text"]) if mid_needle else True
        finally:
            hs.kill_tree(proc)

    st = hs.parse_spec_stats(log_path, r["ptok"], r["ctok"], r["dec_tps"])
    row = {
        "label": label,
        "sparse_kv_budget": sparse_budget,
        "kv_bits": kv_bits,
        "ane_share": use_ane_share,
        "prompt_tokens": r["ptok"],
        "gen_tokens": r["ctok"],
        "ttft_s": round(r["ttft"], 2),
        "prefill_tps": round(r["pf_tps"], 1),
        "decode_tps": round(r["dec_tps"], 1),
        "rounds": st["rounds"],
        "ms_per_round": st["ms_per_round"],
        "tok_per_round": st["tok_per_round"],
        "avg_m": st["avg_m"],
        "spec_accepted": st["acc"],
        "spec_drafted": st["dft"],
        "pld_hits": st["pld"],
        "needle_top_tok_offset": top_pos,
        "needle_mid_tok_offset": mid_pos if mid_needle else None,
        "needle_top_recalled": hit_top,
        "needle_mid_recalled": hit_mid,
        "needle_recalled": hit_top and hit_mid,
        "phys_footprint_gib": mem["phys_footprint_gib"],
        "phys_footprint_peak_gib": mem["phys_footprint_peak_gib"],
        "neural_gib": mem["neural_gib"],
        "total_phys_gib": mem["total_phys_gib"],
        "rss_gib": mem["rss_gib"],
        "sample_head": r["text"].strip()[:160],
    }
    print(
        f"  [{tag:<14}] ptok={row['prompt_tokens']:>6} | PF={row['prefill_tps']:>5.1f} tok/s ({row['ttft_s']:>6.2f}s)"
        f" | Dec={row['decode_tps']:>5.1f} tok/s ({st['ms_per_round']:>5.1f} ms/rnd, {st['tok_per_round']:.2f} tok/rnd, M={st['avg_m']:.2f}, pld={st['pld']})"
        f" | top@{top_pos}={hit_top} mid@{mid_pos}={hit_mid} | FP={mem['phys_footprint_gib']:.2f} (pk {mem['phys_footprint_peak_gib']:.2f}) + Neu={mem['neural_gib']:.2f} = {mem['total_phys_gib']:.2f} GiB",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser(description="Evaluate Quest block-sparse attention quality & long-context scaling.")
    ap.add_argument("--model", default=hs.MODEL, help="Path to local model directory (or set RAWMETAL_MODEL)")
    ap.add_argument("--binary", default=hs.BIN, help="Path to rawmetal binary")
    ap.add_argument("--port", type=int, default=hs.PORT, help="Local HTTP server port")
    ap.add_argument("--out-dir", default=hs.OUT_DIR, help="Output directory for logs and JSON results")
    ap.add_argument("--kv-bits", type=int, default=8, choices=[4, 8, 16], help="KV cache precision (default: 8)")
    ap.add_argument("--no-ane-share", action="store_true", help="Run GPU-only without ANE-Share")
    ap.add_argument("--allow-gpu-fallback", action="store_true", help="Do not fail if --ane-share falls back to GPU-only")
    args = ap.parse_args()
    hs.MODEL = args.model
    hs.BIN = args.binary
    hs.PORT = args.port
    hs.URL = f"http://127.0.0.1:{hs.PORT}"
    hs.OUT_DIR = args.out_dir
    hs.ALLOW_GPU_FALLBACK = args.allow_gpu_fallback
    os.makedirs(hs.OUT_DIR, exist_ok=True)
    hs.require_model()
    use_ane_share = not args.no_ane_share

    tok = hs.AutoTokenizer.from_pretrained(hs.MODEL)
    ds = hs.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    raw_text = "\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 60)
    corpus_ids = tok.encode(raw_text, add_special_tokens=False)
    while len(corpus_ids) < 135000:
        corpus_ids = corpus_ids + corpus_ids

    out_path = os.path.join(hs.OUT_DIR, "quest_full_results.json")
    full = hs.load_json_if_exists(out_path)

    # 1. Exact 4k Dense baseline check (does not overwrite hardening_results.json from a different split)
    print("\n=== [1] EXACT 4k DENSE BASELINE ===", flush=True)
    r4k = run_single_ctx("4k", 4000, corpus_ids, tok, sparse_budget=0, mid_needle=False,
                         kv_bits=args.kv_bits, use_ane_share=use_ane_share)
    full["dense_4k_recheck"] = r4k
    hs.write_json_atomic(out_path, full)

    # 2. 32k-Prefix WikiText-2 PPL + Top-256+Tail KL + Top-1/Top-5
    print("\n=== [2] 32k-PREFIX WIKITEXT-2 PPL + TOP256-TAIL KL (Dense vs Quest 8192 vs Quest 12288) ===", flush=True)
    wt32_path = os.path.join(hs.OUT_DIR, "wt2_32k.txt")
    ref32_path = os.path.join(hs.OUT_DIR, "wt2_32k_dense.ref")
    # 32768 prefix + 256 scored = 33024 tokens
    with open(wt32_path, "w", encoding="utf-8") as f:
        f.write(",".join(str(x) for x in corpus_ids[:33024]) + "\n")
    ppl32 = {}
    try:
        for budget in [0, 8192, 12288]:
            cmd = [
                hs.BIN, "eval-ppl", "--model", hs.MODEL, "--kv-bits", str(args.kv_bits),
                "--max-seq", "36864", "--tokens-file", wt32_path, "--prefix-len", "32768",
            ]
            if use_ane_share:
                cmd += ["--ane-tag", "auto", "--ane-share"]
            else:
                cmd += ["--ane-models", "none", "--no-ane-share"]
            if budget == 0:
                cmd += ["--save-ref", ref32_path]
            else:
                cmd += ["--sparse-kv-budget", str(budget), "--eval-ref", ref32_path]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
            if use_ane_share:
                hs.assert_ane_share_active(out, f"eval-ppl:quest{budget}", require_ane_share=True)
            json_lines = [l for l in out.splitlines() if l.strip().startswith("{")]
            if not json_lines:
                raise RuntimeError(f"No JSON output from eval-ppl for budget={budget}")
            res = json.loads(json_lines[-1])
            if "mean_kl" in res:
                res["mean_kl_top256_tail"] = res["mean_kl"]
                res["kl_method"] = "top256_plus_tail_lower_bound"
            ppl32[str(budget)] = res
            lbl = "Dense (Exact)" if budget == 0 else f"Quest({budget})"
            extra = ""
            if budget > 0:
                dppl = res["ppl"] - ppl32["0"]["ppl"]
                extra = (
                    f" | dPPL={dppl:+.4f} | meanKL(top256+tail)={res.get('mean_kl',0):.5f}"
                    f" | Top1={res.get('top1_agree_pct',0):.2f}% | Top5={res.get('ref_top1_in_top5_pct',0):.2f}%"
                )
            print(f"  {lbl:14s}: PPL={res['ppl']:.4f}{extra} | elapsed={res['elapsed_s']:.1f}s", flush=True)
    finally:
        if os.path.exists(ref32_path):
            try:
                os.remove(ref32_path)
            except OSError:
                pass
    full["ppl_32k"] = ppl32
    hs.write_json_atomic(out_path, full)

    # 3. Clean Isolated Quest(8192) Sweep (32k / 64k / 128k) with 10%-depth + 50%-mid needles
    print("\n=== [3] QUEST(8192) CLEAN ISOLATED SWEEP (32k / 64k / 128k, 10% + 50% Mid Needles) ===", flush=True)
    sweep_rows = []
    for label, n_tok in [("32k", 32500), ("64k", 65000), ("128k", 126500)]:
        sweep_rows.append(run_single_ctx(label, n_tok, corpus_ids, tok, sparse_budget=8192, mid_needle=True,
                                         kv_bits=args.kv_bits, use_ane_share=use_ane_share))
        full["quest_8192_sweep"] = sweep_rows
        hs.write_json_atomic(out_path, full)

    print(f"\nSaved complete Quest results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
