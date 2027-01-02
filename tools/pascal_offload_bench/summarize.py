#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize pascal_offload_bench logs + bench result JSONs into a markdown table.

Usage: summarize.py BENCH_DIR [TAG ...]

Reads BENCH_DIR/logs/<tag>.{cmd,status,server.log,vram-load.csv} and
BENCH_DIR/results/<tag>.json produced by pascal_offload_bench.sh run/matrix.
"""

import json
import os
import re
import shlex
import sys


def split_q(text):
    """Split a line written by `printf '%q'` (fallback to whitespace)."""
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def parse_cmd(path):
    info = {
        "serve_args": [],
        "extra_env": [],
        "model": "",
        "gpus": "",
        "util": "",
        "bench": {},
    }
    if not os.path.exists(path):
        return info
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("IMG="):
                for kv in line.split():
                    k, _, v = kv.partition("=")
                    if k in ("MODEL", "GPUS", "UTIL", "PORT", "NAME"):
                        info[k.lower()] = v
            elif line.startswith("BENCH "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    info["bench"][k] = v
            elif line.startswith("SERVE_ARGS:"):
                info["serve_args"] = split_q(line.split(":", 1)[1])
            elif line.startswith("EXTRA_ENV:"):
                tokens = split_q(line.split(":", 1)[1])
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok in ("-e", "--extra-env"):
                        i += 1
                        if i < len(tokens):
                            info["extra_env"].append(tokens[i])
                    elif tok and "=" in tok:
                        info["extra_env"].append(tok)
                    i += 1
    return info


def parse_status(path):
    st = {}
    if not os.path.exists(path):
        return st
    with open(path) as f:
        for line in f:
            k, _, v = line.strip().partition("=")
            st[k] = v
    return st


def parse_server_log(path):
    out = {}
    if not os.path.exists(path):
        return out
    errs = []
    err_re = re.compile(
        r"(OutOfMemoryError|out of memory|No available memory for the cache blocks|"
        r"CUDA error|RuntimeError|ValueError|ChildFailedError|EngineDeadError|"
        r"Engine core initialization failed|Traceback|AssertionError)"
    )
    with open(path, errors="replace") as f:
        for line in f:
            m = re.search(r"Offloader set to (\w+)", line)
            if m:
                out["offloader"] = m.group(1)
            m = re.search(r"Total CPU offloaded parameters: ([\d.]+)", line)
            if m:
                out["offloaded_gib"] = m.group(1)
            m = re.search(
                r"\[PrefetchOffloader\] Initialized (\d+) modules\. "
                r"Total GPU memory saved: ([\d.]+) GB, Static buffer pool: ([\d.]+) GB",
                line,
            )
            if m:
                out["prefetch_modules"] = m.group(1)
                out["saved_gb"] = m.group(2)
                out["pool_gb"] = m.group(3)
            m = re.search(r"prefetch_step=(\d+)", line)
            if m:
                out["prefetch_step"] = m.group(1)
            m = re.search(
                r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", line
            )
            if m:
                out["model_load_gib"] = m.group(1)
                out["model_load_s"] = m.group(2)
            m = re.search(r"Available KV cache memory: ([\d.]+) GiB", line)
            if m:
                out["kv_gib"] = m.group(1)
            m = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
            if m:
                out["kv_tokens"] = m.group(1)
            m = re.search(
                r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x", line
            )
            if m:
                out["kv_max_conc"] = m.group(1)
            m = re.search(r"Using (\S+) attention backend", line)
            if m:
                out["attention"] = m.group(1)
            if "Using TRITON backend for Unquantized MoE" in line:
                out["moe_backend"] = "TRITON"
            if err_re.search(line) and "Skipping Python custom op" not in line:
                msg = line.strip()
                # keep the informative tail instead of the logger prefix
                msg = re.sub(r"^.*?\]\s*", "", msg)
                if msg and msg not in errs:
                    errs.append(msg)
    if errs:
        out["errors"] = errs[:6]
    return out


def parse_vram(path):
    if not os.path.exists(path):
        return ""
    used = []
    with open(path) as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                m = re.match(r"(\d+)\s*MiB", parts[1])
                if m and int(m.group(1)) > 100:
                    used.append(int(m.group(1)))
    if not used:
        return ""
    return f"{len(used)}x{max(used)}MiB"


def parse_result(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def describe_flags(info):
    args = info["serve_args"]
    tp = 1
    for i, a in enumerate(args):
        if a == "--tensor-parallel-size" and i + 1 < len(args):
            tp = int(args[i + 1])
    parts = []
    backend = None
    offload_gb = None
    offload_params = []
    group = None
    num = None
    step = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--offload-backend" and i + 1 < len(args):
            backend = args[i + 1]
            i += 2
            continue
        if a == "--cpu-offload-gb" and i + 1 < len(args):
            offload_gb = args[i + 1]
            i += 2
            continue
        if a == "--cpu-offload-params":
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                offload_params.append(args[i])
                i += 1
            continue
        if a == "--offload-group-size" and i + 1 < len(args):
            group = args[i + 1]
            i += 2
            continue
        if a == "--offload-num-in-group" and i + 1 < len(args):
            num = args[i + 1]
            i += 2
            continue
        if a == "--offload-prefetch-step" and i + 1 < len(args):
            step = args[i + 1]
            i += 2
            continue
        if a == "--offload-params":
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                offload_params.append(args[i])
                i += 1
            continue
        i += (
            2
            if a.startswith("--")
            and i + 1 < len(args)
            and not args[i + 1].startswith("--")
            else 1
        )
    if backend is None:
        parts.append("resident")
    elif backend == "uva":
        p = f"UVA {offload_gb}GiB"
        if offload_params:
            p += " " + " ".join(offload_params)
        parts.append(p)
    elif backend == "prefetch":
        p = f"Prefetch g{group}/n{num}/s{step}"
        if offload_params:
            p += " " + " ".join(offload_params)
        parts.append(p)
    else:
        parts.append(backend)
    for env in info.get("extra_env", []):
        parts.append(f"env:{env}")
    return tp, " ".join(parts)


def fmt(v, nd=2):
    if v is None:
        return "-"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    bench_dir = sys.argv[1]
    only = set(sys.argv[2:])
    logdir = os.path.join(bench_dir, "logs")
    resdir = os.path.join(bench_dir, "results")
    if not os.path.isdir(logdir):
        print(f"no logs directory at {logdir}", file=sys.stderr)
        sys.exit(1)
    tags = sorted(f[:-4] for f in os.listdir(logdir) if f.endswith(".cmd"))
    tags = [t for t in tags if not only or t in only]

    cols = [
        "tag",
        "model",
        "TP",
        "backend/flags",
        "util",
        "startup",
        "offload/saved",
        "loadGiB",
        "KVGiB",
        "toks/s",
        "req/s",
        "TTFTms",
        "TPOTms",
        "E2Ems",
        "conc",
        "out/prompts",
        "notes",
    ]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    err_sections = []
    for tag in tags:
        info = parse_cmd(os.path.join(logdir, f"{tag}.cmd"))
        st = parse_status(os.path.join(logdir, f"{tag}.status"))
        srv = parse_server_log(os.path.join(logdir, f"{tag}.server.log"))
        res = parse_result(os.path.join(resdir, f"{tag}.json"))
        tp, flags = describe_flags(info)
        model = os.path.basename(info.get("model", ""))
        health = st.get("health_ok", "?")
        startup = f"OK {st.get('startup_seconds', '?')}s" if health == "1" else "FAIL"
        offload = "-"
        if "offloaded_gib" in srv:
            offload = f"UVA {srv['offloaded_gib']} GiB"
        elif "saved_gb" in srv:
            offload = (
                f"{srv['prefetch_modules']} mod, {srv['saved_gb']} GB, "
                f"pool {srv['pool_gb']} GB"
            )
        bench = info["bench"]
        notes = []
        if srv.get("offloader"):
            notes.append(srv["offloader"])
        if srv.get("attention"):
            notes.append(srv["attention"])
        if srv.get("moe_backend"):
            notes.append(f"MoE={srv['moe_backend']}")
        vram = parse_vram(os.path.join(logdir, f"{tag}.vram-load.csv"))
        if vram:
            notes.append(f"VRAM@load {vram}")
        if health != "1" and srv.get("errors"):
            notes.append("ERR: " + " / ".join(srv["errors"])[:220])
        if res and res.get("failed"):
            notes.append(f"failed={res['failed']}")
        if st.get("client_rc") not in (None, "0"):
            notes.append(f"client_rc={st['client_rc']}")
        if res:
            notes.append(f"tok={res.get('total_output_tokens')}")
        row = [
            tag,
            model,
            str(tp),
            flags,
            info.get("util", "-"),
            startup,
            offload,
            fmt(srv.get("model_load_gib")),
            fmt(srv.get("kv_gib")),
            fmt(res.get("output_throughput")) if res else "-",
            fmt(res.get("request_throughput")) if res else "-",
            fmt(res.get("mean_ttft_ms"), 0) if res else "-",
            fmt(res.get("mean_tpot_ms"), 0) if res else "-",
            fmt(res.get("mean_e2el_ms"), 0) if res else "-",
            bench.get("concurrency", "-"),
            f"{bench.get('output_len', '-')}/{bench.get('num_prompts', '-')}",
            "; ".join(notes),
        ]
        print("| " + " | ".join(row) + " |")
        if (
            health != "1"
            or srv.get("errors")
            or (st.get("client_rc") not in (None, "0"))
        ):
            err_sections.append((tag, srv.get("errors", []), st))

    if err_sections:
        print("\n### Error details\n")
        for tag, errs, st in err_sections:
            print(f"- **{tag}** status={st}")
            for e in errs:
                print(f"  - {e[:400]}")


if __name__ == "__main__":
    main()
