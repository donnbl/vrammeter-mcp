# VRAMMeter MCP Server

Zero-dependency Python MCP server (`stdio` JSON-RPC 2.0) that gives **Claude Desktop, Cursor, Windsurf, Claude Code, and Google Antigravity** live GPU VRAM, GQA KV-cache, and `tokens/sec` sizing powered by **[VRAMMeter.com](https://vrammeter.com/)**.

No `pip install` required — pure Python 3.10+ standard library.

## Tools Exposed

| Tool | What It Does |
|---|---|
| `check_vram` | Exact weights GB, GQA KV-cache GB, FIT/TIGHT/OOM verdict, est `tok/s`, and tuned `ollama run` command. |
| `recommend_gpu` | Finds the cheapest local GPUs / Apple Silicon Macs that fit a model without CPU offloading. |
| `compare_gpus` | Head-to-head comparison across flagship open-weight models. |
| `list_models` | Searches 64+ live open-weight models tracked on VRAMMeter.com. |

## Quick Setup

### Claude Desktop (`claude_desktop_config.json`) / Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "vrammeter": {
      "command": "python3",
      "args": ["/ABSOLUTE/PATH/TO/vrammeter_mcp.py"]
    }
  }
}
```

## Example Prompts

- *"Can my RTX 4090 run Qwen 4 35B-A3B at 16K context with Q8_0 KV-cache?"*
- *"What is the cheapest GPU to run DeepSeek-R1 32B locally without offloading?"*
- *"Compare RTX 5090 vs Dual RTX 3090 for 70B local LLMs."*

## Useful Links

- **Live Web Calculator:** [https://vrammeter.com/](https://vrammeter.com/)
- **24 GPU Showdowns:** [https://vrammeter.com/compare/](https://vrammeter.com/compare/)
- **One-Click Docker & Modelfile Setup Kit ($14 Instant ZIP):** [Preview & Details](https://vrammeter.com/pro-kit/) | [Stripe Checkout](https://buy.stripe.com/8x2bJ15mS5RrewR5uh97G0h)
- **Standalone CLI:** [donnbl/llm-vram-calculator](https://github.com/donnbl/llm-vram-calculator)

## License

MIT License
