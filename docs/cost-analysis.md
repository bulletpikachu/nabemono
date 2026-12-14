# Cache Efficiency & Gemini 4 Hydrogen Cost Analysis

Quantitative model of the 100/40 watermark caching system and real-world cost projections from `nabemono`'s logged response analytics.

## 1. Theoretical Cache Efficiency (Sliding 40 vs. Watermark 100/40)

Let:
- $S \approx 4{,}650$ tokens — static prefix (`tools` $\approx 4{,}150$ + static `system_prompt.txt` $\approx 515$)
- $D \approx 100$ tokens — dynamic `<turn_context>` metadata
- $t$ — average tokens per stored channel message (header + text + amortized replies/tool steps)
- $k$ — average channel messages between bot replies ($N = \frac{100 - 40}{k} = \frac{60}{k}$ replies per watermark cycle)

### Baseline: Sliding Window (40 messages) + Dynamic `system_instruction`

Every new message shifts `contents[0]` and dynamic `system_instruction` fields invalidate `contents`, leaving **0% cache hit on chat history** (only $S$ hits):

| Avg tokens/msg ($t$) | Total input (40 msgs) | Cached ($S$) | Uncached ($D + 40t$) | Overall hit rate | Chat-history hit rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 30 tok/msg | ~5,950 | ~4,650 | ~1,300 | **78.2%** | **0.0%** |
| 50 tok/msg (typical) | ~6,750 | ~4,650 | ~2,100 | **68.9%** | **0.0%** |
| 100 tok/msg (heavy) | ~8,750 | ~4,650 | ~4,100 | **53.1%** | **0.0%** |

### Watermark (High = 100, Low = 40) + `<turn_context>` Tail

During active chat (within Gemini's implicit cache TTL), average messages sent per request is $\bar{M} = 70 - \frac{k}{2}$, and average uncached chat tokens per request is $\frac{100 - k}{60/k} \cdot t$ (1 full miss of $40t$ after compaction + $(N - 1)$ incremental hits of $kt$):

| Cadence ($k$ msgs/reply) | Avg msgs/req | Chat-history hit rate | $t = 30$ Overall Hit | $t = 50$ Overall Hit | $t = 100$ Overall Hit |
| :--- | ---: | ---: | :---: | :---: | :---: |
| $k = 1$ (60 replies/cycle) | 69.5 | **97.6%** | **97.8%** | **97.8%** | **97.7%** |
| $k = 3$ (20 replies/cycle) | 68.5 | **92.9%** | **96.4%** | **95.8%** | **95.0%** |
| $k = 5$ (12 replies/cycle) | 67.5 | **88.3%** | **95.0%** | **93.9%** | **92.2%** |

> **Note:** Watermarking without moving dynamic fields out of `system_instruction` keeps chat-history hits at **0%** while raising average context from 40 to ~70 messages, which *increases* uncached input tokens by ~75%.

---

## 2. Gemini 4 Hydrogen Pricing (Standard Paid Tier)

| Token Type | Price per 1M Tokens | Notes |
| :--- | ---: | :--- |
| **Standard Input** | **\$1.50** | Cache writes move to **1.25× (\$1.875/1M)** starting **Jan 12, 2027**, paired with a guaranteed **5-minute TTL** |
| **Cache Read** | **\$0.075** | **95% discount** off standard input |
| **Output + Thinking** | **\$7.50** | Internal reasoning/thinking tokens are billed as output |

---

## 3. Real-World Cost & \$10/Month Budget (From Logged Analytics)

Measured from `/app/data/response_analytics.jsonl` (snapshot taken Dec 14, 2026):

- **Total rows:** `1,702` → **`910` unique LLM turns** (deduplicated by `request_message_id`, since split Discord reply bubbles log the same turn's token counts).
- **`gemini-4-hydrogen` subset:** **`683` unique turns** (remaining turns were earlier `mistral-large`, `glm-5`, and `deepseek` runs).
- **Token averages (`gemini-4-hydrogen`, $n = 683$):**
  - Input: **9,871** tokens mean (median `7,836`)
  - Output: **32.6** tokens mean (median `17`)
  - Thinking: **116.0** tokens mean (median `96`) — combined output + thinking = **148.7** tokens
  - Tool steps: **0.23** mean
- **Observed 5-minute TTL warm rate:** **597 / 674 (88.6%)** of consecutive replies in the same channel occurred within 5 minutes of the previous reply.

Because historical rows predate `cached_tokens` logging (all `0`), the table below shows the exact uncached cost alongside modeled cache tiers using the observed 88.6% 5-minute warm rate:

| Scenario (`gemini-4-hydrogen`, $n = 683$) | Avg Cost / Reply | Replies per \$10/mo | Replies / Day |
| :--- | ---: | ---: | ---: |
| **Uncached (0% hit / raw logged)** | **\$0.01592** | **~628** | ~21/day |
| **Pre-watermark** *(est., static prefix only)* | **\$0.00772** | **~1,296** | ~43/day |
| **100/40 watermark + `<turn_context>`** *(est., 88.6% 5m TTL)* | **\$0.00435** | **~2,299** | ~77/day |
| **Post–Jan 12, 2027** *(1.25× = \$1.875/1M cache write)* | **\$0.00497** | **~2,012** | ~67/day |

*(Across all **910** unique turns including older models: **\$0.01476/reply** uncached → **~678/mo**, and **\$0.00422/reply** post-watermark → **~2,369/mo**.)*

### Re-running on Live Docker Logs

Once the bot has accumulated new rows with `cached_tokens` populated, compute exact realized costs directly from the container:

```sh
docker compose exec -T nabemono python -c '
import json
rows = [json.loads(l) for l in open("/app/data/response_analytics.jsonl") if l.strip()]
turns = list({r["request_message_id"]: r for r in rows}.values())
def cost(r):
    inp, cached = r.get("input_tokens", 0), r.get("cached_tokens", 0)
    out = r.get("output_tokens", 0) + r.get("thought_tokens", 0)
    return ((inp - cached) * 1.50 + cached * 0.075 + out * 7.50) / 1e6
avg = sum(cost(r) for r in turns) / len(turns)
hit = sum(r.get("cached_tokens", 0) for r in turns) / max(1, sum(r.get("input_tokens", 0) for r in turns)) * 100
print(f"turns={len(turns)}, cache_hit={hit:.1f}%, avg=${avg:.5f}/turn, $10/mo -> {10/avg:,.0f} turns (~{10/avg/30:.0f}/day)")
'
```
