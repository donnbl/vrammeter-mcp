#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRAMMeter MCP Server (Zero-Dependency stdio JSON-RPC 2.0)
Lets Claude Desktop, Cursor, Windsurf, Claude Code & Antigravity check exact
GPU VRAM, GQA KV-cache memory, tokens/sec speed & hardware recommendations
using live data from https://vrammeter.com/api/.
"""
import json
import sys
import urllib.request

API_BASE = "https://vrammeter.com/api"
SITE_URL = "https://vrammeter.com"

QUANT_BITS = {
    "FP16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q6_K": 6.6,
    "Q5_K_M": 5.7, "Q4_K_M": 4.85, "IQ4_XS": 4.35, "Q3_K_M": 3.9,
}
KV_BYTES = {"FP16": 2.0, "Q8_0": 1.0, "Q4_0": 0.5}

FALLBACK_MODELS = [
    {"id": "qwen-4-35b-a3b", "slug": "qwen-4-35b-a3b", "name": "Qwen 4 35B-A3B (MoE)", "params_b": 35.0, "active_params_b": 3.0, "layers": 40, "kv_heads": 2, "head_dim": 256, "ollama_tag": "qwen4:35b-a3b", "hf_repo": "Qwen/Qwen4-35B-A3B"},
    {"id": "deepseek-r1-32b", "slug": "deepseek-r1-32b", "name": "DeepSeek-R1 Distill Qwen 32B", "params_b": 32.8, "active_params_b": 32.8, "layers": 64, "kv_heads": 8, "head_dim": 128, "ollama_tag": "deepseek-r1:32b", "hf_repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"},
    {"id": "llama-33-70b", "slug": "llama-33-70b", "name": "Llama 3.3 70B Instruct", "params_b": 70.6, "active_params_b": 70.6, "layers": 80, "kv_heads": 8, "head_dim": 128, "ollama_tag": "llama3.3:70b", "hf_repo": "meta-llama/Llama-3.3-70B-Instruct"},
    {"id": "llama-31-8b", "slug": "llama-31-8b", "name": "Llama 3.1 8B Instruct", "params_b": 8.03, "active_params_b": 8.03, "layers": 32, "kv_heads": 8, "head_dim": 128, "ollama_tag": "llama3.1:8b", "hf_repo": "meta-llama/Llama-3.1-8B-Instruct"},
    {"id": "qwen-3-32b", "slug": "qwen-3-32b", "name": "Qwen 3 32B", "params_b": 32.8, "active_params_b": 32.8, "layers": 64, "kv_heads": 8, "head_dim": 128, "ollama_tag": "qwen3:32b", "hf_repo": "Qwen/Qwen3-32B"},
]
FALLBACK_GPUS = [
    {"id": "rtx-5090", "slug": "rtx-5090", "name": "NVIDIA RTX 5090", "vram_gb": 32, "usable_vram_gb": 31.2, "bandwidth_gbs": 1792, "price_usd": 1999},
    {"id": "rtx-5080", "slug": "rtx-5080", "name": "NVIDIA RTX 5080", "vram_gb": 16, "usable_vram_gb": 15.5, "bandwidth_gbs": 960, "price_usd": 999},
    {"id": "rtx-5070-ti", "slug": "rtx-5070-ti", "name": "NVIDIA RTX 5070 Ti", "vram_gb": 16, "usable_vram_gb": 15.5, "bandwidth_gbs": 896, "price_usd": 749},
    {"id": "rtx-5060-ti-16gb", "slug": "rtx-5060-ti-16gb", "name": "NVIDIA RTX 5060 Ti 16GB", "vram_gb": 16, "usable_vram_gb": 15.5, "bandwidth_gbs": 448, "price_usd": 429},
    {"id": "rtx-4090", "slug": "rtx-4090", "name": "NVIDIA RTX 4090", "vram_gb": 24, "usable_vram_gb": 23.4, "bandwidth_gbs": 1008, "price_usd": 1799},
    {"id": "rtx-3090", "slug": "rtx-3090", "name": "NVIDIA RTX 3090", "vram_gb": 24, "usable_vram_gb": 23.4, "bandwidth_gbs": 936, "price_usd": 799},
    {"id": "dual-rtx-3090", "slug": "dual-rtx-3090", "name": "Dual NVIDIA RTX 3090 (2x 24GB)", "vram_gb": 48, "usable_vram_gb": 46.8, "bandwidth_gbs": 1680, "price_usd": 1598},
    {"id": "mac-mini-m4-pro-48gb", "slug": "mac-mini-m4-pro-48gb", "name": "Apple Mac Mini M4 Pro (48GB Unified)", "vram_gb": 48, "usable_vram_gb": 36.0, "bandwidth_gbs": 273, "price_usd": 1799},
    {"id": "mac-studio-m4-max-128gb", "slug": "mac-studio-m4-max-128gb", "name": "Apple Mac Studio M4 Max (128GB Unified)", "vram_gb": 128, "usable_vram_gb": 96.0, "bandwidth_gbs": 546, "price_usd": 3499},
]

_CACHE = {"models": None, "gpus": None}


def _fetch_json(name: str, fallback: list) -> list:
    if _CACHE.get(name):
        return _CACHE[name]
    try:
        req = urllib.request.Request(f"{API_BASE}/{name}.json", headers={"User-Agent": "VRAMMeter-MCP/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
            if isinstance(data, list) and data:
                _CACHE[name] = data
                return data
    except Exception:
        pass
    _CACHE[name] = fallback
    return fallback


def _match_item(items: list, query: str) -> dict:
    q = (query or "").strip().lower()
    if not q:
        return items[0]
    for it in items:
        if q == (it.get("slug") or "").lower() or q == (it.get("id") or "").lower():
            return it
    for it in items:
        hay = f"{it.get('slug','')} {it.get('name','')} {it.get('ollama_tag','')}".lower()
        if q in hay:
            return it
    toks = [t for t in q.replace("-", " ").split() if t]
    best = None
    best_s = 0
    for it in items:
        hay = f"{it.get('slug','')} {it.get('name','')}".lower()
        sc = sum(1 for t in toks if t in hay)
        if sc > best_s:
            best_s = sc
            best = it
    return best if best else items[0]


def compute_vram(model: dict, gpu: dict, quant: str = "Q4_K_M", ctx: int = 8192, kv_dtype: str = "Q8_0") -> dict:
    q = quant.upper() if quant.upper() in QUANT_BITS else "Q4_K_M"
    kv_k = kv_dtype.upper() if kv_dtype.upper() in KV_BYTES else "Q8_0"
    bpw = QUANT_BITS[q]
    kv_b = KV_BYTES[kv_k]
    params_b = float(model.get("params_b", 8.0))
    active_b = float(model.get("active_params_b", params_b))
    layers = int(model.get("layers", 32))
    kv_heads = int(model.get("kv_heads", 8))
    head_dim = int(model.get("head_dim", 128))

    weights_gb = (params_b * bpw) / 8.0 * 1.04
    active_w_gb = (active_b * bpw) / 8.0 * 1.04
    kv_gb = (2 * layers * kv_heads * head_dim * kv_b * int(ctx)) / (1024 ** 3)
    overhead_gb = 0.95
    total_gb = weights_gb + kv_gb + overhead_gb

    usable_gb = float(gpu.get("usable_vram_gb", 23.4))
    bw = float(gpu.get("bandwidth_gbs", 936))
    margin = usable_gb - total_gb
    status = "FIT" if margin >= 1.2 else ("TIGHT" if margin >= 0 else "OOM")
    tok_s = (bw * 0.72) / max(active_w_gb, 0.5)
    if status == "OOM":
        tok_s *= 0.22
    return {
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "overhead_gb": overhead_gb,
        "total_vram_gb": round(total_gb, 2),
        "usable_vram_gb": usable_gb,
        "margin_gb": round(margin, 2),
        "status": status,
        "est_tok_s": round(tok_s, 1),
    }


TOOLS = [
    {
        "name": "check_vram",
        "description": "Check exact GPU VRAM, GQA KV-cache memory, FIT/TIGHT/OOM verdict, and tokens/sec for running an open-weight LLM on a specific GPU or Apple Silicon Mac.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Model name or slug (e.g. 'deepseek-r1-32b', 'qwen-4-35b-a3b', 'llama-33-70b')"},
                "gpu": {"type": "string", "description": "GPU or Mac slug/name (e.g. 'rtx-5090', 'rtx-4090', 'rtx-3090', 'rtx-5070-ti', 'mac-studio-m4-max-128gb')"},
                "quant": {"type": "string", "default": "Q4_K_M", "description": "Quantization: Q4_K_M, IQ4_XS, Q5_K_M, Q6_K, Q8_0, FP16"},
                "ctx": {"type": "integer", "default": 8192, "description": "Context window length in tokens"},
                "kv_dtype": {"type": "string", "default": "Q8_0", "description": "KV-cache dtype: FP16, Q8_0, or Q4_0"},
            },
            "required": ["model", "gpu"],
        },
    },
    {
        "name": "recommend_gpu",
        "description": "Find the cheapest local GPUs and Apple Silicon Macs that fit a given LLM without CPU offloading.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Model name or slug"},
                "quant": {"type": "string", "default": "Q4_K_M"},
                "ctx": {"type": "integer", "default": 8192},
                "budget_usd": {"type": "number", "description": "Optional max budget in USD"},
            },
            "required": ["model"],
        },
    },
    {
        "name": "compare_gpus",
        "description": "Head-to-head local LLM VRAM and speed comparison between two GPUs or Macs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gpu_a": {"type": "string"},
                "gpu_b": {"type": "string"},
                "quant": {"type": "string", "default": "Q4_K_M"},
                "ctx": {"type": "integer", "default": 8192},
            },
            "required": ["gpu_a", "gpu_b"],
        },
    },
    {
        "name": "list_models",
        "description": "Search open-weight models tracked live on VRAMMeter.com.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": "", "description": "Optional filter keyword (e.g. 'qwen', 'deepseek', 'llama')"},
            },
        },
    },
]


def _call_tool(name: str, args: dict) -> dict:
    models = _fetch_json("models", FALLBACK_MODELS)
    gpus = _fetch_json("gpus", FALLBACK_GPUS)

    if name == "check_vram":
        m = _match_item(models, args.get("model", "deepseek-r1-32b"))
        g = _match_item(gpus, args.get("gpu", "rtx-4090"))
        quant = args.get("quant", "Q4_K_M")
        ctx = int(args.get("ctx", 8192))
        kv_dtype = args.get("kv_dtype", "Q8_0")
        res = compute_vram(m, g, quant, ctx, kv_dtype)
        return {
            "model": m["name"],
            "gpu": g["name"],
            "quant": quant,
            "context_tokens": ctx,
            "kv_dtype": kv_dtype,
            **res,
            "ollama_command": f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={kv_dtype.lower()} ollama run {m.get('ollama_tag', m['slug'])}",
            "calculator_url": f"{SITE_URL}/model/{m.get('slug', '')}/",
            "gpu_comparisons_url": f"{SITE_URL}/compare/",
            "setup_kit_url": f"{SITE_URL}/pro-kit/",
        }

    if name == "recommend_gpu":
        m = _match_item(models, args.get("model", "deepseek-r1-32b"))
        quant = args.get("quant", "Q4_K_M")
        ctx = int(args.get("ctx", 8192))
        budget = args.get("budget_usd")
        recs = []
        for g in gpus:
            if budget is not None and float(g.get("price_usd", 99999)) > float(budget):
                continue
            r = compute_vram(m, g, quant, ctx, "Q8_0")
            if r["status"] in ("FIT", "TIGHT"):
                recs.append({
                    "gpu": g["name"],
                    "slug": g["slug"],
                    "price_usd": g.get("price_usd"),
                    "usable_vram_gb": g.get("usable_vram_gb"),
                    "status": r["status"],
                    "est_tok_s": r["est_tok_s"],
                })
        recs.sort(key=lambda x: (x["price_usd"] or 99999))
        return {
            "model": m["name"],
            "quant": quant,
            "context_tokens": ctx,
            "cheapest_fitting": recs[:5],
            "interactive_url": f"{SITE_URL}/model/{m.get('slug', '')}/",
            "compare_url": f"{SITE_URL}/compare/",
        }

    if name == "compare_gpus":
        ga = _match_item(gpus, args.get("gpu_a", "rtx-5090"))
        gb = _match_item(gpus, args.get("gpu_b", "rtx-4090"))
        quant = args.get("quant", "Q4_K_M")
        ctx = int(args.get("ctx", 8192))
        sample = [m for m in models if m.get("slug") in ("qwen-4-35b-a3b", "deepseek-r1-32b", "llama-33-70b", "qwen-3-14b", "llama-31-8b")] or models[:5]
        matrix = []
        for m in sample:
            ra = compute_vram(m, ga, quant, ctx, "Q8_0")
            rb = compute_vram(m, gb, quant, ctx, "Q8_0")
            matrix.append({"model": m["name"], "total_vram_gb": ra["total_vram_gb"], ga["name"]: f"{ra['status']} (~{ra['est_tok_s']} tok/s)", gb["name"]: f"{rb['status']} (~{rb['est_tok_s']} tok/s)"})
        return {
            "gpu_a": {"name": ga["name"], "usable_vram_gb": ga.get("usable_vram_gb"), "bandwidth_gbs": ga.get("bandwidth_gbs"), "price_usd": ga.get("price_usd")},
            "gpu_b": {"name": gb["name"], "usable_vram_gb": gb.get("usable_vram_gb"), "bandwidth_gbs": gb.get("bandwidth_gbs"), "price_usd": gb.get("price_usd")},
            "benchmarks": matrix,
            "more_comparisons_url": f"{SITE_URL}/compare/",
        }

    if name == "list_models":
        q = (args.get("query") or "").strip().lower()
        hits = [
            {"slug": m["slug"], "name": m["name"], "params_b": m.get("params_b"), "url": f"{SITE_URL}/model/{m['slug']}/"}
            for m in models
            if not q or q in f"{m.get('slug','')} {m.get('name','')}".lower()
        ]
        return {"count": len(hits), "models": hits[:25], "all_models_url": f"{SITE_URL}/models/"}

    raise ValueError(f"Unknown tool: {name}")


def _handle_request(msg: dict):
    method = msg.get("method", "")
    req_id = msg.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vrammeter-mcp", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            out = _call_tool(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    if req_id is not None:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return None


def main():
    for line in sys.stdin:
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = _handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
