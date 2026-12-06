# mini-agent-core

**一个可观测、可评测、零运行时依赖的 AI Agent 最小内核。**

[![CI](https://github.com/zhoubiao188/mini-agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/zhoubiao188/mini-agent-core/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

30 行 ReAct 可以跑通 Demo，但它通常缺少四样东西：**停止条件、工具边界、可观测性、可回归的评测**。这个仓库用不到 1000 行 Python 把它们补齐，并且只用标准库，方便你复制、改造、嵌入现有服务。

```text
agent.run(task)
  ├─ 预算检查（步数 / token / 金额 / 墙钟时间）
  ├─ LLM 调用（可替换任意 OpenAI-compatible 端点）
  ├─ 工具执行（参数校验 / 超时 / 可控重试 / 错误回传给模型）
  ├─ 循环检测（相同工具+参数重复调用）
  ├─ 整轮记忆压缩（不会拆散 tool_call 与 tool 结果）
  └─ 每个 span 落一行 JSONL（便于回放、统计、定位）
```

## 为什么不是 30 行 ReAct

| 常见故障 | 30 行 Demo | 本项目 |
| --- | --- | --- |
| 模型反复调用同一个工具 | `while True` 卡死 | 相同调用超过阈值 → `repeated_tool_call` |
| 工具卡住 | 整个请求挂起 | 每次工具调用都有 deadline，超时变成可重试错误 |
| 工具报错后模型崩溃 | 异常冒泡 | 错误作为 `tool` 消息回传，连续失败触发熔断 |
| 上下文越聊越长 | 直接超限 / 费用失控 | 按“用户轮次”压缩，token/金额/步数硬预算 |
| 改个 prompt 不知道有没有变差 | 靠感觉 | JSONL 数据集 + pass@k + 回归门禁 |
| 线上出了问题无法复盘 | print 日志 | 一条 trace 包含完整参数、耗时、token、停止原因 |

## 特性

- **零运行时依赖**：核心只用 Python 标准库；`pytest` 仅在开发时需要。
- **工具即函数**：`@tool` 从类型注解自动生成 JSON Schema，做必填/类型/枚举校验。
- **失败是数据**：`ToolOutcome(ok, error, attempts, retryable, duration_ms)`，不会把异常抛进主循环。
- **可控重试**：只有显式 `ToolRetryableError` 和超时才重试，避免把写操作重试成事故。
- **硬预算**：`max_steps` / `max_total_tokens` / `max_cost_usd` / `max_wall_s` / `max_tool_calls`。
- **整轮记忆压缩**：不会把 `assistant(tool_calls)` 和对应的 `tool` 消息拆开。
- **可插拔 LLM**：`OpenAICompatibleLLM`（标准库实现）或自定义 `LLM` 协议实现。
- **确定性测试**：`FakeLLM` 让 agent loop 和 eval 在 CI 里完全可复现。
- **回归门禁**：报告 JSON 可比对，整体通过率下降或单个用例由过变挂都会失败。

## 快速开始

```bash
git clone https://github.com/zhoubiao188/mini-agent-core.git
cd mini-agent-core
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                  # 36 个测试，全部离线
python examples/demo.py # 不需要 API Key
```

`examples/demo.py` 的输出（`trace_id` 每次不同）：

```json
{
  "answer": "12*(3+4) = 84。",
  "stop_reason": "final",
  "steps": 2,
  "usage": {
    "prompt_tokens": 420,
    "completion_tokens": 36
  },
  "cost_usd": 8.5e-05,
  "trace_id": "7f3c9a1b2d4e",
  "tool_calls": ["calculator"],
  "error": null
}
```

同一次运行还会写出 `runs/demo.jsonl`：

```json
{"ts":"2026-12-06T08:00:00.000+00:00","trace_id":"7f3c9a1b2d4e","span_id":"a1b2c3d4","parent_id":null,"name":"tool.calculator","duration_ms":0.412,"status":"ok","error":null,"attrs":{"arguments":{"expression":"12*(3+4)"},"ok":true,"attempts":1,"output_preview":"84"}}
```

## 定义工具

```python
from miniagent import ToolRegistry, tool

@tool("查询订单状态；order_id 形如 ORD-2026-001。")
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped"}

@tool("给用户发送邮件。写操作默认不重试。", retries=0, timeout_s=5)
def send_email(to: str, subject: str, body: str) -> str:
    ...
    return "sent"

tools = ToolRegistry([lookup_order, send_email])
```

类型注解会变成模型看到的 JSON Schema：

```json
{
  "type": "object",
  "properties": {
    "order_id": {"type": "string", "description": "Parameter order_id"}
  },
  "required": ["order_id"],
  "additionalProperties": false
}
```

## 运行 Agent

```python
from miniagent import Agent, Budget, OpenAICompatibleLLM, Tracer

agent = Agent(
    OpenAICompatibleLLM(model="gpt-4o-mini"),
    tools,
    budget=Budget(
        max_steps=6,
        max_total_tokens=20_000,
        max_cost_usd=0.05,
        max_wall_s=90,
        max_tool_calls=10,
    ),
    tracer=Tracer("runs/order-agent.jsonl"),
)

result = agent.run("帮我查一下 ORD-2026-001 的状态，如果已发货就发邮件通知用户。")

print(result.answer)
print(result.stop_reason)   # final / max_steps / max_total_tokens / repeated_tool_call / ...
print(result.tool_calls)    # ['lookup_order', 'send_email']
print(result.cost_usd)
```

接真实模型：

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1   # 任意兼容端点
export OPENAI_MODEL=gpt-4o-mini
python examples/openai_demo.py
```

## 停止条件

`AgentResult.stop_reason` 是排障时最重要的字段：

| stop_reason | 含义 |
| --- | --- |
| `final` | 模型给出了最终回答 |
| `max_steps` | 达到最大推理步数 |
| `max_total_tokens` | token 预算耗尽 |
| `max_cost_usd` | 金额预算耗尽 |
| `max_wall_time` | 墙钟超时 |
| `max_tool_calls` | 工具调用次数上限 |
| `repeated_tool_call` | 相同工具 + 参数重复调用超过阈值 |
| `tool_error_budget` | 连续工具失败达到熔断阈值 |
| `llm_error` | 模型调用失败（错误已记录，不会让进程崩溃） |

## 评测与回归门禁

用例是 JSONL，一行一个：

```json
{"id": "calc", "task": "请用计算器计算 12*(3+4)，只给出最终数字。", "expect_contains": ["84"], "expect_tools": ["calculator"], "max_steps": 4}
```

```bash
python examples/eval_demo.py   # 离线演示：好 Agent 100%，坏 Agent 触发回归
python examples/run_evals_openai.py  # 真模型：首次生成 baseline，之后对比

# 对比两份报告，回归时进程退出码为 1（可直接放进 CI）
python -m miniagent compare runs/eval-baseline.json runs/eval-current.json
```

`compare_reports` 有两条规则：

1. 总通过率下降超过 `max_drop` → 失败；
2. **任意一个之前通过的用例现在失败** → 失败，即使总通过率仍在容差内。

第二条比“整体分数”更敏感，也更接近线上事故的真实形态。

## 目录结构

```text
src/miniagent/
  agent.py     # 主循环、停止条件、循环/错误熔断
  tools.py     # schema 生成、参数校验、超时、重试、错误信封
  budget.py    # 步数/token/金额/时间预算
  memory.py    # 整轮压缩，保持 tool_call 配对
  trace.py     # JSONL span（模型调用、工具调用、停止事件）
  evals.py     # 用例加载、pass@k、报告对比、CLI
  llm.py       # OpenAI-compatible 客户端 + FakeLLM
  types.py     # Message / ToolCall / Usage / 协议
examples/
  demo.py            # 离线可跑
  openai_demo.py     # 真模型
  eval_demo.py       # 评测与回归演示
  run_evals_openai.py
tests/               # 36 个离线测试
datasets/smoke.jsonl
```

## 已知限制

- **超时不能杀死 Python 线程**：`timeout_s` 到点后主流程会立刻得到错误并继续，但后台线程可能仍在运行。
  有副作用的工具必须自己做幂等，或用子进程/沙箱实现硬超时。
- **摘要使用额外 system 消息**：OpenAI-compatible 接口没问题；如果使用只允许单条 system 消息的厂商，
  需要把摘要合并进原始 system prompt。
- **不是分布式运行时**：没有队列、重试编排和持久化。多实例部署时请把 trace 与幂等键放到外部存储。

## 这不是什么

- 不是 LangChain / LlamaIndex 的替代品，不提供几百个集成。
- 不包含沙箱。执行模型生成的代码必须放到隔离环境（容器 / 微虚拟机）里。
- 不包含鉴权、多租户、持久化。它只负责“一次 agent run”的可靠性边界。
- 不声称这套实现适合所有场景。工具少、流程清晰时，直接调函数往往比 Agent 更可靠。

## 上生产前还应该补什么

1. **写操作幂等**：`send_email` / `create_order` 这类工具用业务幂等键，且默认不重试。
2. **人工审批**：高风险工具在执行前挂起，等待人工确认。
3. **权限最小化**：按用户/租户注入工具，而不是把全部工具交给模型。
4. **沙箱**：代码执行、浏览器、文件系统工具必须隔离。
5. **Trace 落地**：JSONL 只是最小形态；生产环境应接入 OpenTelemetry / 日志平台并做采样。
6. **数据脱敏**：工具参数和输出都可能含 PII，落盘前过滤。

## 开发

```bash
make test   # PYTHONPATH=src pytest
make demo
make eval
```

CI 在 Python 3.10 / 3.11 / 3.12 上跑测试，并在 3.11 上跑两个离线 demo。

## License

MIT
