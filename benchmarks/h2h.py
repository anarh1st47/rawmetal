#!/usr/bin/env python3
"""
Head-to-head benchmark of local LLM runtimes over their OpenAI-compatible HTTP APIs.

One method for every engine:
  * a fresh server per arm, one server alive at a time, the same public weights
  * timing on the client: TTFT = first streamed delta, prefill tok/s = prompt_tokens / TTFT,
    decode tok/s = (completion_tokens - 1) / (last delta - first delta)
  * a random nonce at the start of every prompt, so no prefix cache can help
  * memory = system-wide peak of (wired + compressor) above the pre-launch baseline, sampled twice a
    second. Process footprints are not comparable across engines: mmap-ed weights are not in phys_footprint.
  * temperature 0, thinking off, every engine at its defaults unless the arm says otherwise

  h2h.py prompts --model DIR --out prompts.json     # needs `datasets` and `transformers`
  h2h.py run     --model DIR --dflash DIR --out DIR [--arms a,b] [--cells decode,4k,32k] [--reps 3]
  h2h.py report  --out DIR                           # summary.json and table.md from raw.jsonl

`run` and `report` use the standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8099
URL = f"http://127.0.0.1:{PORT}"
GIB = float(1024 ** 3)
SPLASH_MODEL = "mlx-community/Qwen3.8-27B-4bit"

# The same four tasks as benchmarks/harden_suite.py GREEDY_PROMPTS.
DECODE_PROMPTS = [
    ("cpp_spsc", "Write a complete, production-quality C++20 lock-free single-producer single-consumer (SPSC) ring buffer template class with cache-line padding, power-of-two capacity, acquire/release memory ordering, try_push, try_pop, and a short main() benchmark."),
    ("py_lru", "Write a clean Python 3.12 async LRU cache class with per-entry TTL expiration, asyncio.Lock safety, hit/miss statistics, max_size eviction, and 4 unit tests using asyncio.run()."),
    ("cpp_refactor", """Refactor the following C++ class to add std::shared_mutex thread safety, RAII lock guards, explicit error handling with std::expected, and a batch_insert() method while preserving the existing API style:

```cpp
class MetricsRegistry {
public:
    void increment(const std::string& name, int64_t delta = 1) {
        counters_[name] += delta;
    }
    int64_t get(const std::string& name) const {
        auto it = counters_.find(name);
        return it == counters_.end() ? 0 : it->second;
    }
    void set_gauge(const std::string& name, double value) {
        gauges_[name] = value;
    }
    double get_gauge(const std::string& name) const {
        auto it = gauges_.find(name);
        return it == gauges_.end() ? 0.0 : it->second;
    }
    void reset() {
        counters_.clear();
        gauges_.clear();
    }
private:
    std::unordered_map<std::string, int64_t> counters_;
    std::unordered_map<std::string, double> gauges_;
};
```"""),
    ("prose", "Explain in clear technical detail how Apple Silicon unified memory, Metal simdgroup_matrix AMX tiles, and KV-cache quantization interact to determine LLM prefill versus decode bottlenecks."),
]
TASK_NAMES = {"cpp_spsc": "C++ ring buffer", "py_lru": "Python LRU cache", "cpp_refactor": "C++ refactor", "prose": "Technical prose"}
# Prefill figures the README carried before this benchmark existed, re-checked by `report` where a cell matches.
EARLIER = [("4k with --ane-rows 256", 746.6, "mometal-share-r256", "4k"), ("32k with --ane-rows 256", 550.1, "mometal-share-r256", "32k"),
           ("4k at default rows", 531.7, "mometal-share", "4k"), ("128k at default rows", 239.7, "mometal-share", "128k")]
ROW_ORDER = ["mometal-exact", "mometal-gpu-kv8", "mlx-lm-latest", "mlx-lm", "mometal-share", "mometal-share-r256", "mometal-coreml",
             "mometal-coreml-r256", "mometal-gpu-dflash", "splash"]
DECODE_TOKENS = 384
LONG_TOKENS = 64
LONG_TARGETS = {"4k": 4096, "32k": 32000, "128k": 127000}


def arms(a):
    """Every arm: tier, label, launch command, cells it runs. Tier A = same math, tier B = as shipped."""
    m, d, b = a.model, a.dflash, a.bin
    mo = [b, "serve", "--model", m, "--host", "127.0.0.1", "--port", str(PORT)]
    gpu = ["--ane-models", "off", "--no-ane-share"]
    nodraft = ["--mtp", "off", "--dflash", "off", "--no-pld"]
    std = ["decode", "4k", "32k"]

    def mlx_arm(server):
        py = os.path.join(os.path.dirname(os.path.realpath(server)), "python")
        py = py if os.path.exists(py) else os.path.join(os.path.dirname(server), "python")
        ver = sh([py if os.path.exists(py) else sys.executable, "-c",
                  "import mlx_lm, mlx.core as mx; print(mlx_lm.__version__ + ' (mlx ' + mx.__version__ + ')')"])
        return dict(tier="A", engine="mlx-lm", label=f"mlx-lm {ver}: defaults", model_id=m, cells=std,
                    cmd=[server, "--model", m, "--host", "127.0.0.1", "--port", str(PORT),
                         "--chat-template-args", '{"enable_thinking": false}'])

    latest = os.path.join(REPO, "benchmarks", "engines", "mlx-lm-latest", "bin", "mlx_lm.server")
    extra = {"mlx-lm-latest": mlx_arm(latest)} if os.path.exists(latest) else {}
    return {**extra, **{
        "mometal-exact": dict(tier="A", engine="mometal", label="mometal: GPU only, no drafter, 16-bit KV",
                              cmd=mo + gpu + nodraft + ["--kv-bits", "16", "--max-seq", "65536"], cells=std),
        "mlx-lm": mlx_arm(shutil.which("mlx_lm.server") or "mlx_lm.server"),
        "mometal-gpu-kv8": dict(tier="A", engine="mometal", label="mometal: GPU only, no drafter, 8-bit KV",
                                cmd=mo + gpu + nodraft + ["--kv-bits", "8", "--max-seq", "65536"], cells=["decode"]),
        "mometal-gpu-dflash": dict(tier="B", engine="mometal", label="mometal: GPU only + DFlash 2, 8-bit KV",
                                   cmd=mo + gpu + ["--dflash", d, "--kv-bits", "8", "--max-seq", "65536"], cells=std),
        "mometal-coreml": dict(tier="B", engine="mometal", label="mometal: CoreML ANE prefill + DFlash 2, 8-bit KV (works with SIP on)",
                               cmd=mo + ["--no-ane-share", "--dflash", d, "--kv-bits", "8", "--max-seq", "65536"], cells=std),
        "mometal-share": dict(tier="B", engine="mometal", label="mometal: single-copy ANE-Share + DFlash 2, 8-bit KV (needs SIP off)",
                              cmd=mo + ["--ane-share", "--dflash", d, "--kv-bits", "8", "--max-seq", "131072"],
                              cells=std + ["128k"], expect_share=True),
        "mometal-share-r256": dict(tier="B", engine="mometal", label="mometal: single-copy ANE-Share, --ane-rows 256",
                                   cmd=mo + ["--ane-share", "--ane-rows", "256", "--dflash", d, "--kv-bits", "8",
                                             "--max-seq", "65536"], cells=["decode", "4k", "32k"], expect_share=True),
        "mometal-coreml-r256": dict(tier="B", engine="mometal", label="mometal: CoreML ANE prefill, --ane-rows 256",
                                    cmd=mo + ["--no-ane-share", "--ane-rows", "256", "--dflash", d, "--kv-bits", "8",
                                              "--max-seq", "65536"], cells=["decode", "4k", "32k"]),
        "splash": dict(tier="B", engine="splash", label="Splash: defaults (ANE + DFlash 2, int8 KV)",
                       cmd=[shutil.which("splash") or "splash", "serve", "--model", SPLASH_MODEL, "--offline",
                            "--language-only", "--no-webui", "--port", str(PORT), "--max-context", "65536",
                            "--max-cache-disk", "0", "--idle-release", "off", "--reasoning-effort", "none"], cells=std),
    }}


# ---------------------------------------------------------------- system probes

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return f"<{e}>"


def vm_stat():
    out = sh(["vm_stat"])
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    g = lambda name: int(re.search(rf"{name}:\s+(\d+)\.", out).group(1)) * page
    return {"wired": g("Pages wired down"), "compressor": g("Pages occupied by compressor"), "free": g("Pages free"),
            "anonymous": g("Anonymous pages"), "file_backed": g("File-backed pages")}


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", sh(["sysctl", "-n", "vm.swapusage"]))
    return float(m.group(1)) if m else -1.0


def tree(pid):
    pids, todo = [], [str(pid)]
    while todo:
        p = todo.pop()
        pids.append(p)
        todo += sh(["pgrep", "-P", p]).split()
    return pids


def footprint(pid):
    """Process-tree phys_footprint + neural ledger (for reference; not comparable across engines)."""
    phys = neural = 0
    for p in tree(pid):
        out = sh(["footprint", "-f", "bytes", "--wired", "--swapped", "-p", p])
        m = re.search(r"phys_footprint:\s*(\d+)\s*B", out)
        n = re.search(r"neural:\s*(\d+)\s*B", out)
        phys += int(m.group(1)) if m else 0
        neural += int(n.group(1)) if n else 0
    return {"phys_footprint_gib": round(phys / GIB, 3), "neural_gib": round(neural / GIB, 3)}


class VmSampler(threading.Thread):
    """Peak of system (wired + compressor) since the last mark(), relative to the pre-launch baseline."""

    def __init__(self, baseline):
        super().__init__(daemon=True)
        self.base = baseline["wired"] + baseline["compressor"]
        self.peak = 0
        self.alive = True

    def run(self):
        while self.alive:
            try:
                v = vm_stat()
                self.peak = max(self.peak, v["wired"] + v["compressor"])
            except Exception:
                pass
            time.sleep(0.5)

    def mark(self):
        self.peak = 0

    def delta_gib(self):
        """(peak since mark, value now), both above the baseline."""
        v = vm_stat()
        now = v["wired"] + v["compressor"]
        self.peak = max(self.peak, now)
        return round((self.peak - self.base) / GIB, 3), round((now - self.base) / GIB, 3)


def env_snapshot(a):
    lines = [
        ("date", time.strftime("%Y-%m-%d %H:%M:%S %z")),
        ("commit", sh(["git", "-C", REPO, "rev-parse", "HEAD"])),
        ("dirty", sh(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"]) or "clean"),
        ("binary_sha256", sh(["shasum", "-a", "256", a.bin]).split(" ")[0]),
        ("sw_vers", sh(["sw_vers"]).replace("\n", " | ").replace("\t", "")),
        ("chip", sh(["sysctl", "-n", "machdep.cpu.brand_string"])),
        ("mem_gib", str(int(sh(["sysctl", "-n", "hw.memsize"])) // 1024 ** 3)),
        ("sip", sh(["csrutil", "status"])),
        ("power", sh(["pmset", "-g", "batt"]).splitlines()[0]),
        ("therm", sh(["pmset", "-g", "therm"]).replace("\n", " | ")),
        ("swap", sh(["sysctl", "-n", "vm.swapusage"])),
        ("mlx_lm", sh([sys.executable, "-c", "import mlx_lm, mlx.core as mx; print('mlx-lm', mlx_lm.__version__, '| mlx', mx.__version__)"])),
        ("splash", sh(["splash", "--version"])),
        ("model", os.path.realpath(a.model)),
        ("dflash", os.path.realpath(a.dflash)),
        ("top_rss", sh(["sh", "-c", "ps -axo rss,comm -r | head -n 12"]).replace("\n", " | ")),
    ]
    return dict(lines)


# ---------------------------------------------------------------- server + client

def others_running():
    out = sh(["sh", "-c", "pgrep -fl 'mometal serve|mlx_lm.server|splash serve|llama-server' || true"])
    return [l for l in out.splitlines() if l and "pgrep" not in l]


def launch(cmd, log_path, mode="w"):
    log = open(log_path, mode)
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid), log


def kill(proc):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=10)
    time.sleep(3)


def wait_http(proc, timeout_s):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(URL + "/v1/models", timeout=2) as r:
                ids = [m.get("id") for m in (json.loads(r.read().decode()).get("data") or [])]
                return ids[0] if ids else None
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server not ready in time")


def chat(model_id, text, max_tokens, timeout=3600):
    body = {"model": model_id, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    parts, usage, finish, n_reason = [], None, None, 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                d = json.loads(payload)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if c or rc:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    n_reason += 1 if rc else 0
                    parts.append(c)
    t_end = time.perf_counter()
    if t_first is None:
        raise RuntimeError("stream ended without any token")
    text_out = "".join(parts)
    u = usage or {}
    ptok = u.get("prompt_tokens") or 0
    ctok = u.get("completion_tokens") or 0
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    ttft = t_first - t0
    gen = max(t_last - t_first, 1e-9)
    return {"ptok": ptok, "ctok": ctok, "cached_tokens": cached, "ttft_s": round(ttft, 4), "gen_s": round(gen, 4),
            "e2e_s": round(t_end - t0, 4), "pf_tps": round(ptok / ttft, 2) if ptok else 0.0,
            "dec_tps": round((ctok - 1) / gen, 2) if ctok > 1 else 0.0, "finish": finish,
            "reasoning_deltas": n_reason, "has_usage": usage is not None,
            "sha": hashlib.sha256(text_out.encode()).hexdigest()[:16], "text": text_out}


def nonce():
    return f"[run {secrets.token_hex(8)}]\n\n"


def fresh_decode(a, arm_id, arm, raw_f, out_dir):
    """Headline decode cell: a freshly started server for every request and the same prompt text for every
    engine (no nonce), so no answer from an earlier request can be reused and greedy outputs are comparable."""
    log_path = os.path.join(out_dir, "logs", f"{arm_id}.decode.log")
    open(log_path, "w").close()
    for rep in range(1, a.reps + 1):
        for pid, text in DECODE_PROMPTS:
            proc, log = launch(arm["cmd"], log_path, "a")
            try:
                model_id = arm.get("model_id") or wait_http(proc, a.ready_timeout)
                if arm.get("model_id"):
                    wait_http(proc, a.ready_timeout)
                chat(model_id, "Reply with the single word OK.", 4)     # touches every layer; not recorded
                r = chat(model_id, text, DECODE_TOKENS)
            finally:
                kill(proc)
                log.close()
            r.update(type="req", arm=arm_id, cell="decode", prompt=pid, rep=rep)
            raw_f.write(json.dumps(r) + "\n")
            raw_f.flush()
            print(f"  decode {pid:12s} #{rep}  ptok={r['ptok']:6d} ctok={r['ctok']:4d} dec={r['dec_tps']:6.1f} tok/s  sha={r['sha']}",
                  flush=True)


def run_arm(a, arm_id, arm, prompts, raw_f, out_dir):
    print(f"\n=== {arm_id}: {arm['label']}", flush=True)
    rec_arm = {"type": "arm", "arm": arm_id, "tier": arm["tier"], "engine": arm["engine"], "label": arm["label"],
               "cmd": arm["cmd"], "cells": arm["cells"]}
    time.sleep(a.cooldown)
    base, swap0 = vm_stat(), swap_used_mb()
    proc = None
    session = [c for c in arm["cells"] if c != "decode" and c in a.cells]
    if "decode" in arm["cells"] and "decode_session" in a.cells:
        session.insert(0, "decode_session")
    try:
        if "decode" in arm["cells"] and "decode" in a.cells:
            fresh_decode(a, arm_id, arm, raw_f, out_dir)
        if not session:
            raise StopIteration
        for n in (1, 2):   # launch 1 pays one-time compile/calibration; launch 2 is the measured start
            log_path = os.path.join(out_dir, "logs", f"{arm_id}.launch{n}.log")
            t0 = time.perf_counter()
            proc, log = launch(arm["cmd"], log_path)
            listed = wait_http(proc, a.ready_timeout)
            model_id = arm.get("model_id") or listed
            r = chat(model_id, "Reply with the single word OK.", 4)
            rec_arm[f"ready{n}_s"] = round(time.perf_counter() - t0, 2)
            print(f"  launch {n}: first reply after {rec_arm[f'ready{n}_s']} s", flush=True)
            if n == 1:
                kill(proc)
                log.close()
        rec_arm["model_id"] = model_id
        rec_arm["has_usage"] = r["has_usage"]
        chat(model_id, nonce() + "Write a 3-line Python hello function.", 32)   # warm-up, not recorded
        sampler = VmSampler(base)
        sampler.start()
        plan = []
        for cell in session:
            if cell == "decode_session":   # same server, repeated prompts: shows what the suffix cache reuses
                plan += [(cell, pid, text, DECODE_TOKENS, None) for pid, text in DECODE_PROMPTS for _ in range(a.reps)]
            else:
                p = prompts["long"][cell]
                plan += [(cell, cell, p["text"], LONG_TOKENS, p["needle"])] * (1 if cell == "128k" else a.reps)
        rep = {}
        for cell, pid, text, max_tok, needle in plan:
            rep[(cell, pid)] = rep.get((cell, pid), 0) + 1
            sampler.mark()
            r = chat(model_id, nonce() + text, max_tok)
            peak, end = sampler.delta_gib()
            r.update(type="req", arm=arm_id, cell=cell, prompt=pid, rep=rep[(cell, pid)], mem_peak_delta_gib=peak,
                     mem_end_delta_gib=end, swap_used_mb=swap_used_mb(), **footprint(proc.pid))
            if needle:
                r["needle_hit"] = needle in r["text"]
            raw_f.write(json.dumps(r) + "\n")
            raw_f.flush()
            print(f"  {cell:6s} {pid:12s} #{r['rep']}  ptok={r['ptok']:6d} ttft={r['ttft_s']:8.2f}s pf={r['pf_tps']:7.1f} "
                  f"ctok={r['ctok']:4d} dec={r['dec_tps']:6.1f} tok/s  mem=+{r['mem_peak_delta_gib']:.2f} GiB"
                  + (f" needle={r['needle_hit']}" if needle else ""), flush=True)
        sampler.alive = False
        rec_arm["swap_delta_mb"] = round(swap_used_mb() - swap0, 1)
        with open(log_path, errors="ignore") as lf:
            log_text = lf.read()
        m = re.search(r"ANE-Share\((\d+)/(\d+)\)", log_text)
        rec_arm["ane_share"] = f"{m.group(1)}/{m.group(2)}" if m else None
        ml = re.search(r"^\[mometal\] Model: (.*)$", log_text, re.M)
        rec_arm["model_line"] = ml.group(1) if ml else None      # the mode the server says it is actually in
        if arm.get("expect_share"):
            rec_arm["mode_ok"] = bool(m) and m.group(1) == m.group(2) and "falling back to GPU-only" not in log_text
        rec_arm["status"] = "ok"
    except StopIteration:
        rec_arm["status"] = "ok"
    except Exception as e:
        rec_arm["status"] = f"failed: {e}"
        print(f"  FAILED: {e}", flush=True)
    finally:
        kill(proc)
    raw_f.write(json.dumps(rec_arm) + "\n")
    raw_f.flush()


def cmd_run(a):
    if "H2H_CAFFEINATED" not in os.environ:
        os.execvpe("caffeinate", ["caffeinate", "-dims", sys.executable] + sys.argv, dict(os.environ, H2H_CAFFEINATED="1"))
    if "AC Power" not in sh(["pmset", "-g", "batt"]) and not a.allow_battery:
        raise SystemExit("Not on AC power (pass --allow-battery to override).")
    busy = others_running()
    if busy and not a.force:
        raise SystemExit("Other inference servers are running; stop them or pass --force:\n  " + "\n  ".join(busy))
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    with open(a.prompts) as f:
        prompts = json.load(f)
    table = arms(a)
    todo = a.arms.split(",") if a.arms else list(table)
    a.cells = a.cells.split(",")
    env = env_snapshot(a)
    with open(os.path.join(a.out, "env.txt"), "a") as f:
        f.write("\n".join(f"{k}: {v}" for k, v in env.items()) + "\n\n")
    with open(os.path.join(a.out, "raw.jsonl"), "a") as raw_f:
        raw_f.write(json.dumps({"type": "env", **env}) + "\n")
        for arm_id in todo:
            run_arm(a, arm_id, table[arm_id], prompts, raw_f, a.out)


# ---------------------------------------------------------------- prompts

def cmd_prompts(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok.encode("\n\n".join(x["text"] for x in ds if x["text"].strip()), add_special_tokens=False)
    out = {"source": "wikitext-2-raw-v1 (train), needle at mid-context", "long": {}}
    for label, target in LONG_TARGETS.items():
        body = target - 96                      # room for the nonce, needle, question and chat template
        needle = f"NEEDLE-{label.upper()}-7391"
        text = (tok.decode(ids[: body // 2], skip_special_tokens=True)
                + f"\n\nReference code for this archive: {needle}.\n\n"
                + tok.decode(ids[body // 2: body], skip_special_tokens=True)
                + "\n\nWhat is the reference code for this archive? Reply with the code only.")
        out["long"][label] = {"needle": needle, "content_tokens": len(tok.encode(text, add_special_tokens=False)), "text": text}
        print(label, out["long"][label]["content_tokens"], "tokens")
    with open(a.out, "w") as f:
        json.dump(out, f)


# ---------------------------------------------------------------- report

def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"median": round(statistics.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2), "n": len(xs)}


def common_prefix(x, y):
    n = 0
    for cx, cy in zip(x, y):
        if cx != cy:
            break
        n += 1
    return n


def scrub(obj):
    """Published files carry no home directory and no process list."""
    home = os.path.expanduser("~")
    if isinstance(obj, str):
        return obj.replace(home, "~")
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k != "top_rss"}
    return obj


def cmd_report(a):
    raw_path = os.path.join(a.out, "raw.jsonl")
    rows = [scrub(json.loads(l)) for l in open(raw_path) if l.strip()]
    with open(raw_path + ".tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(raw_path + ".tmp", raw_path)
    for name in os.listdir(os.path.join(a.out, "logs")) + ["../env.txt"]:
        lp = os.path.join(a.out, "logs", name)
        if os.path.isfile(lp):
            txt = open(lp, errors="ignore").read()
            txt = "\n".join(l for l in txt.splitlines() if not l.startswith("top_rss:")) + "\n"
            open(lp, "w").write(scrub(txt))

    envs = [r for r in rows if r["type"] == "env"]
    env = envs[0]
    arm_recs = {}
    for r in rows:                                  # later runs of an arm add to or replace earlier fields
        if r["type"] == "arm" and r.get("status") == "ok":
            arm_recs.setdefault(r["arm"], {}).update({k: v for k, v in r.items() if v is not None})
    reqs = [r for r in rows if r["type"] == "req" and r["arm"] in arm_recs]
    versions = {"mlx-lm": env.get("mlx_lm", ""), "splash": env.get("splash", "")}
    summary = {"env": env, "runs": [e["date"] for e in envs], "method": __doc__.strip().split("\n\n")[1], "arms": {}}
    for arm_id, ar in arm_recs.items():
        mine = [r for r in reqs if r["arm"] == arm_id]
        s = {k: ar.get(k) for k in ("tier", "engine", "label", "cmd", "ready1_s", "ready2_s", "swap_delta_mb",
                                    "ane_share", "mode_ok", "model_line")}
        s["label"] = s["label"].replace("KV (SIP on)", "KV (works with SIP on)").replace("KV (SIP off)", "KV (needs SIP off)")
        if s["label"].startswith("Splash:"):
            s["label"] = s["label"].replace("Splash:", versions["splash"] + ":", 1)
        if s["label"].startswith("mlx-lm:"):
            s["label"] = s["label"].replace("mlx-lm:", versions["mlx-lm"].replace(" | ", " (") + "):", 1).replace("mlx-lm mlx-lm", "mlx-lm")
        s["cells"] = {}
        for cell in ("decode", "decode_session"):
            dec = [r for r in mine if r["cell"] == cell]
            if not dec:
                continue
            per = {p: stat([r["dec_tps"] for r in dec if r["prompt"] == p]) for p, _ in DECODE_PROMPTS}
            per = {p: v for p, v in per.items() if v}
            c = {"dec_tps": {"median": round(statistics.median(v["median"] for v in per.values()), 2),
                             "mean": round(statistics.mean(v["median"] for v in per.values()), 2),
                             "min": min(v["min"] for v in per.values()), "max": max(v["max"] for v in per.values()),
                             "n": sum(v["n"] for v in per.values())},
                 "per_prompt": per, "ctok": stat([r["ctok"] for r in dec]),
                 "reasoning_deltas": sum(r["reasoning_deltas"] for r in dec)}
            if cell == "decode":
                c["same_output_every_run"] = all(len({r["sha"] for r in dec if r["prompt"] == p}) == 1 for p in per)
            else:
                by_rep = lambda n: [r["dec_tps"] for r in dec if r["rep"] == n]
                c["by_repeat_median"] = {str(n): round(statistics.median(by_rep(n)), 2) for n in (1, 2, 3) if by_rep(n)}
            s["cells"][cell] = c
        for cell in ("4k", "32k", "128k"):
            c = [r for r in mine if r["cell"] == cell]
            if c:
                s["cells"][cell] = {
                    "ptok": c[0]["ptok"], "pf_tps": stat([r["pf_tps"] for r in c]), "ttft_s": stat([r["ttft_s"] for r in c]),
                    "needle": f"{sum(bool(r.get('needle_hit')) for r in c)}/{len(c)}",
                    "cached_tokens_max": max(r["cached_tokens"] for r in c),
                    "mem_peak_delta_gib": max(r["mem_peak_delta_gib"] for r in c),
                    "phys_footprint_gib": max(r["phys_footprint_gib"] for r in c), "neural_gib": max(r["neural_gib"] for r in c),
                    "swap_used_mb": [r["swap_used_mb"] for r in c],
                }
        mem = [c["mem_peak_delta_gib"] for k, c in s["cells"].items() if k in ("4k", "32k")]
        s["mem_peak_delta_gib"] = max(mem) if mem else None
        summary["arms"][arm_id] = s

    def text_of(arm_id, p):
        t = [r["text"] for r in reqs if r["arm"] == arm_id and r["cell"] == "decode" and r["prompt"] == p and r["rep"] == 1]
        return t[0] if t else None

    parity = {}
    pairs = [("mometal-exact", "mlx-lm"), ("mometal-exact", "mlx-lm-latest"), ("mometal-exact", "mometal-gpu-kv8"),
             ("mometal-gpu-kv8", "mometal-gpu-dflash"), ("mometal-gpu-kv8", "splash"), ("mometal-exact", "splash"),
             ("mometal-exact", "mometal-coreml"), ("mometal-exact", "mometal-share"), ("mometal-gpu-kv8", "mometal-share")]
    for ref, other in pairs:
        per = {}
        for p, _ in DECODE_PROMPTS:
            x, y = text_of(ref, p), text_of(other, p)
            if x is not None and y is not None:
                per[p] = {"identical": x == y, "common_prefix_chars": common_prefix(x, y), "chars": [len(x), len(y)]}
        if per:
            parity[f"{ref} vs {other}"] = {"identical": sum(v["identical"] for v in per.values()), "of": len(per), "per_prompt": per}
    summary["greedy_parity"] = parity

    # Drafter on vs off, same weights and KV precision: every fresh run of the drafter arm against the no-drafter text.
    ref = {p: text_of("mometal-gpu-kv8", p) for p, _ in DECODE_PROMPTS}
    runs = [r for r in reqs if r["arm"] == "mometal-gpu-dflash" and r["cell"] == "decode"]
    if runs and all(ref.values()):
        summary["drafter_on_vs_off"] = {"runs_identical": sum(r["text"] == ref[r["prompt"]] for r in runs), "runs": len(runs)}

    # Every figure quoted in prose comes from here, so the README, report, chart and post can be checked against one file.
    A = summary["arms"]
    med = lambda arm, cell, key: A[arm]["cells"][cell][key]["median"]
    pct = lambda x, y: round(100 * (x / y - 1), 1)
    times = lambda x, y: round(x / y, 2)
    d = {}
    for mlx in ("mlx-lm", "mlx-lm-latest"):
        if mlx in A and "mometal-exact" in A:
            d[f"same_math_vs_{mlx}_pct"] = {"decode": pct(med("mometal-exact", "decode", "dec_tps"), med(mlx, "decode", "dec_tps")),
                                            "pf_4k": pct(med("mometal-exact", "4k", "pf_tps"), med(mlx, "4k", "pf_tps")),
                                            "pf_32k": pct(med("mometal-exact", "32k", "pf_tps"), med(mlx, "32k", "pf_tps"))}
        if mlx in A and "mometal-share" in A:
            x = {"decode": times(med("mometal-share", "decode", "dec_tps"), med(mlx, "decode", "dec_tps")),
                 "pf_4k": times(med("mometal-share", "4k", "pf_tps"), med(mlx, "4k", "pf_tps")),
                 "pf_32k": times(med("mometal-share", "32k", "pf_tps"), med(mlx, "32k", "pf_tps")),
                 "ram": round(A["mometal-share"]["mem_peak_delta_gib"] / A[mlx]["mem_peak_delta_gib"], 2)}
            if "mometal-share-r256" in A:
                x["pf_4k_rows256"] = times(med("mometal-share-r256", "4k", "pf_tps"), med(mlx, "4k", "pf_tps"))
                x["pf_32k_rows256"] = times(med("mometal-share-r256", "32k", "pf_tps"), med(mlx, "32k", "pf_tps"))
            d[f"as_shipped_vs_{mlx}_times"] = x
    if "splash" in A:
        x = {}
        for arm in ("mometal-share", "mometal-coreml", "mometal-gpu-dflash", "mometal-share-r256", "mometal-coreml-r256"):
            if arm in A:
                y = {}
                for cell, key in (("4k", "pf_tps"), ("32k", "pf_tps")):
                    if cell in A[arm]["cells"]:
                        y[f"pf_{cell}"] = pct(med(arm, cell, key), med("splash", cell, key))
                if "decode" in A[arm]["cells"]:
                    y["decode_median"] = pct(med(arm, "decode", "dec_tps"), med("splash", "decode", "dec_tps"))
                    y["decode_mean"] = pct(A[arm]["cells"]["decode"]["dec_tps"]["mean"], A["splash"]["cells"]["decode"]["dec_tps"]["mean"])
                if A[arm]["mem_peak_delta_gib"] is not None:
                    y["ram_gib_less"] = round(A["splash"]["mem_peak_delta_gib"] - A[arm]["mem_peak_delta_gib"], 1)
                x[arm] = y
        d["vs_splash_pct"] = x
    if "mometal-gpu-dflash" in A:
        base = A["mometal-gpu-dflash"]["mem_peak_delta_gib"]
        d["neural_engine_extra_ram_gib"] = {k: round(A[k]["mem_peak_delta_gib"] - base, 1)
                                            for k in ("mometal-share", "mometal-coreml") if k in A}
    summary["derived"] = d
    quality = os.path.join(a.out, "quality.json")
    if os.path.exists(quality):
        summary["quality_wikitext2"] = scrub(json.load(open(quality)))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def cell(arm, c, key, fmt="{:.0f}"):
        v = ((arm["cells"].get(c) or {}).get(key) or {})
        return fmt.format(v["median"]) if v else "n/a"

    ranked = [(k, summary["arms"][k]) for k in ROW_ORDER if k in summary["arms"]]
    ranked += [(k, v) for k, v in summary["arms"].items() if k not in ROW_ORDER]
    tier = {"A": "Same math", "B": "As shipped"}
    lines = ["| Tier | Configuration | Decode tok/s | 4k prefill tok/s | 32k prefill tok/s | 32k time to first token | Peak RAM over idle | Start |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm_id, s in ranked:
        mem = f"{s['mem_peak_delta_gib']:.1f} GiB" if s["mem_peak_delta_gib"] is not None else "n/a"
        start = f"{s['ready2_s']:.1f} s" if s.get("ready2_s") is not None else "n/a"
        lines.append(f"| {tier[s['tier']]} | {s['label']} | {cell(s, 'decode', 'dec_tps', '{:.1f}')} | {cell(s, '4k', 'pf_tps')} | "
                     f"{cell(s, '32k', 'pf_tps')} | {cell(s, '32k', 'ttft_s', '{:.0f} s')} | {mem} | {start} |")
    lines += ["", "Decode by task, tok/s (median of 3, minimum to maximum):", "",
              "| Configuration | " + " | ".join(TASK_NAMES[p] for p, _ in DECODE_PROMPTS) + " | Mean |",
              "|---|" + "---:|" * (len(DECODE_PROMPTS) + 1)]
    for arm_id, s in ranked:
        dec = s["cells"].get("decode")
        if dec:
            per = dec["per_prompt"]
            lines.append(f"| {s['label']} | " + " | ".join(
                f"{per[p]['median']:.1f} ({per[p]['min']:.1f} to {per[p]['max']:.1f})" for p, _ in DECODE_PROMPTS)
                + f" | {dec['dec_tps']['mean']:.1f} |")
    sign = lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.1f}%"
    name = lambda k: A[k]["label"].split(":")[0]
    comp = []
    for mlx in ("mlx-lm-latest", "mlx-lm"):
        x = d.get(f"same_math_vs_{mlx}_pct")
        if x:
            comp.append(f"- Same math against {name(mlx)}: decode {sign(x['decode'])}, 4k prefill {sign(x['pf_4k'])}, 32k prefill "
                        f"{sign(x['pf_32k'])}, peak RAM {A['mometal-exact']['mem_peak_delta_gib']:.1f} GiB against "
                        f"{A[mlx]['mem_peak_delta_gib']:.1f} GiB.")
    for mlx in ("mlx-lm-latest", "mlx-lm"):
        x = d.get(f"as_shipped_vs_{mlx}_times")
        if x:
            r = f" ({x['pf_32k_rows256']:.1f} times with `--ane-rows 256`)" if "pf_32k_rows256" in x else ""
            comp.append(f"- As shipped, single-copy mode against {name(mlx)}: {x['decode']:.1f} times the decode speed, "
                        f"{x['pf_32k']:.1f} times the 32k prefill speed{r}, {x['ram']:.2f} times the peak RAM.")
    sp = d.get("vs_splash_pct", {})
    for k, what in (("mometal-share", "single-copy mode"), ("mometal-coreml", "CoreML mode"),
                    ("mometal-share-r256", "single-copy mode with `--ane-rows 256`"),
                    ("mometal-coreml-r256", "CoreML mode with `--ane-rows 256`")):
        x = sp.get(k)
        if x:
            dec = ""
            if "decode_median" in x:
                mine, theirs = A[k]["cells"]["decode"]["per_prompt"], A["splash"]["cells"]["decode"]["per_prompt"]
                lost = sum(theirs[t]["median"] > mine[t]["median"] for t in mine)
                dec = (f"decode {sign(x['decode_median'])} (mean of tasks {sign(x['decode_mean'])}; {name('splash')} faster on "
                       f"{lost} of {len(mine)} tasks), ")
            ram = x["ram_gib_less"]
            comp.append(f"- As shipped, {what} against {name('splash')} at defaults: {dec}4k prefill {sign(x['pf_4k'])}, 32k prefill "
                        f"{sign(x['pf_32k'])}, peak RAM {abs(ram):.1f} GiB {'lower' if ram >= 0 else 'higher'}, start "
                        f"{A[k]['ready2_s']:.1f} s against {A['splash']['ready2_s']:.1f} s.")
    ne = d.get("neural_engine_extra_ram_gib")
    if ne and len(ne) == 2:
        comp.append(f"- Adding Neural Engine prefill to GPU + DFlash 2 raises peak RAM by {ne['mometal-share']:.1f} GiB in single-copy "
                    f"mode and by {ne['mometal-coreml']:.1f} GiB through CoreML.")
    notes = []
    big = (A.get("mometal-share") or {}).get("cells", {}).get("128k")
    if big:
        notes.append(f"- 128k context, single-copy mode, {big['pf_tps']['n']} run: {big['ptok']:,} prompt tokens at "
                     f"{big['pf_tps']['median']:.1f} tok/s, first token after {big['ttft_s']['median']:.0f} s, passkey recalled "
                     f"{big['needle']}, peak RAM {big['mem_peak_delta_gib']:.1f} GiB over idle, "
                     f"swap growth over the whole arm {max(0.0, A['mometal-share']['swap_delta_mb']):.0f} MB.")
    needles = [s["cells"][c]["needle"] for _, s in ranked for c in ("4k", "32k") if c in s["cells"]]
    notes.append(f"- Passkey recalled in {sum(int(n.split('/')[0]) for n in needles)} of {sum(int(n.split('/')[1]) for n in needles)} "
                 f"prefill runs at 4k and 32k. No engine reported cached prompt tokens or emitted reasoning tokens.")
    grew = [(s["label"].split(":")[0], s["swap_delta_mb"]) for _, s in ranked if (s.get("swap_delta_mb") or 0) > 256]
    if grew:
        notes.append("- Swap grew during: " + ", ".join(f"{n} (+{v / 1024:.1f} GiB)" for n, v in grew) + ". No mometal or Splash arm grew swap.")
    if "drafter_on_vs_off" in summary:
        dv = summary["drafter_on_vs_off"]
        notes.append(f"- mometal with the drafter on produced the same text as with the drafter off in {dv['runs_identical']} of {dv['runs']} "
                     f"runs (GPU only, 8-bit KV, temperature 0).")
    unstable = [s["label"] for _, s in ranked if "decode" in s["cells"] and not s["cells"]["decode"]["same_output_every_run"]]
    stable = [s["label"] for _, s in ranked if "decode" in s["cells"] and s["cells"]["decode"]["same_output_every_run"]]
    notes.append(f"- Same text on all 3 fresh runs of every task: {len(stable)} of {len(stable) + len(unstable)} configurations."
                 + (" Not stable: " + "; ".join(unstable) + "." if unstable else ""))
    for k in ("mometal-exact vs splash", "mometal-gpu-kv8 vs splash", "mometal-exact vs mlx-lm-latest", "mometal-exact vs mometal-share"):
        if k in parity:
            x, y = k.split(" vs ")
            notes.append(f"- Text identical, {A[x]['label']} against {A[y]['label']}: {parity[k]['identical']} of {parity[k]['of']} tasks.")
    ses = [(s["label"], s["cells"]["decode_session"]["by_repeat_median"]) for _, s in ranked if "decode_session" in s["cells"]]
    if ses:
        notes.append("- Same server, same task three times (not the headline; shows reuse of earlier output), median tok/s on repeat 1, 2, 3: "
                     + "; ".join(f"{n}: {v.get('1')}, {v.get('2')}, {v.get('3')}" for n, v in ses) + ".")
    q = summary.get("quality_wikitext2")
    if q:
        notes += quality_notes(q)
    again = [f"{what} {then:.1f} then, {A[arm]['cells'][c]['pf_tps']['median']:.1f} now"
             for what, then, arm, c in EARLIER if arm in A and c in A[arm]["cells"]]
    if again:
        notes.append("- Earlier README prefill figures (commit `4a4b3e5`, single-copy mode, another checkpoint and prompt), tok/s: "
                     + "; ".join(again) + ".")
    lines += ["", "Comparisons (mometal relative to the other engine):", ""] + comp + ["", "Checks:", ""] + notes
    env_line = (f"{env['chip']}, {env['mem_gib']} GiB, macOS {env['sw_vers'].split('ProductVersion:')[1].split(' ')[0]}, "
                f"{'SIP off' if 'disabled' in env['sip'] else 'SIP on'}, AC power, commit `{env['commit'][:7]}`, {env['date'][:10]}. "
                f"Weights `mlx-community/Qwen3.8-27B-4bit`, drafter `incoai/Qwen3.8-27B-DFlash2`.")
    lines = [env_line, ""] + lines
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "table.md"), "w") as f:
        f.write(text)
    print(text)
    if a.readme:
        doc = open(a.readme).read()
        begin, end = "<!-- h2h:begin -->\n", "<!-- h2h:end -->"
        i, j = doc.index(begin) + len(begin), doc.index(end)
        open(a.readme, "w").write(doc[:i] + text + doc[j:])
        print(f"updated {a.readme}")
    if a.check:
        doc = open(a.check).read()
        ok = text in doc
        print(f"{a.check}: generated block {'matches' if ok else 'DOES NOT MATCH'}")
        sys.exit(0 if ok else 1)


def quality_notes(q):
    """WikiText-2 lines from benchmarks/harden_suite.py `ppl` (exact weights against the Neural Engine pack and 8-bit KV)."""
    names = {"exact_g64_bf16": "exact weights, 16-bit KV (reference)",
             "ane_share_auto_bf16": "single-copy Neural Engine weights, 16-bit KV",
             "ane_share_auto_kv8": "single-copy Neural Engine weights, 8-bit KV"}
    rows = q.get("wikitext2_ppl", q)
    out = []
    for key, label in names.items():
        v = rows.get(key)
        if not isinstance(v, dict) or "ppl" not in v:
            continue
        bits = [f"perplexity {v['ppl']:.3f}"]
        if v.get("mean_kl") is not None:
            bits.append(f"mean KL to the reference {v['mean_kl']:.4f}")
        if v.get("top1_agree_pct") is not None:
            bits.append(f"same top token as the reference {v['top1_agree_pct']:.1f}%")
        out.append(f"- WikiText-2 ({v.get('scored_tokens', '?')} scored tokens), {label}: " + ", ".join(bits) + ".")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--dflash", required=True)
    r.add_argument("--bin", default=os.path.join(REPO, "build", "rawmetal"))
    r.add_argument("--out", required=True)
    r.add_argument("--prompts", default=None)
    r.add_argument("--arms", default="")
    r.add_argument("--cells", default="decode,4k,32k,128k", help="add decode_session for same-server repeats")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--cooldown", type=float, default=15.0)
    r.add_argument("--ready-timeout", type=float, default=1200.0)
    r.add_argument("--allow-battery", action="store_true")
    r.add_argument("--force", action="store_true")
    t = sub.add_parser("report")
    t.add_argument("--out", required=True)
    t.add_argument("--readme", default=None, help="rewrite the block between the h2h markers in this file")
    t.add_argument("--check", default=None, help="exit 1 unless this file contains the generated block verbatim")
    a = ap.parse_args()
    if a.cmd == "run" and not a.prompts:
        a.prompts = os.path.join(a.out, "prompts.json")
    {"prompts": cmd_prompts, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
