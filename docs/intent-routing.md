
# Intent Routing

本项目将每轮用户输入分类到三种策略之一，由 `IntentClassifier` 完成决策后交给 `OrchestratorAgent` 分发。

## 路由策略

| 路由 | 含义 | 分发目标 |
|------|------|----------|
| `simple` | 直接回答、闲聊、普通对话 | `MySimpleAgent` |
| `react` | 需要工具调用：搜索、检索、计算、执行动作 | `ReActAgent` |
| `plan` | 需要规划：分解任务、制定路线图、多步执行 | `PlanAndSolveAgent` |

## 决策流程

分类器按以下优先级依次判断，命中即返回：

1. **Follow-up 检测** — 输入包含 follow-up 关键词 且 无专用路由关键词命中 且 历史中存在有效路由 → 复用上一轮路由（confidence 0.98）
2. **单一关键词命中** — 恰好一个专用路由（react 或 plan）的关键词被匹配 → 直接使用该路由（confidence 0.92）
3. **多路由冲突** — 多个专用路由同时命中 → 调用 LLM 消歧；LLM 不可用时按关键词数量启发式选择（confidence 0.65）
4. **无关键词但输入较长**（≥12 字符）→ 调用 LLM 分类
5. **兜底** — 以上均未命中 → 默认 `simple`（confidence 0.55）

## 关键词匹配

### react 关键词

```
search, look up, find, calculate, compute, retrieve, use tool, web, rag
搜索, 查找, 计算, 检索, 工具
```

### plan 关键词

```
plan, steps, roadmap, learning path, study plan, strategy, break down,
implementation plan, todo
计划, 步骤, 方案, 拆解, 学习路径, 路线图
```

### 匹配规则

- ASCII 关键词：使用 `\b` word-boundary 正则匹配（大小写不敏感）
- CJK 关键词：使用子串包含匹配（casefold 后直接 `in`）

## Follow-up 检测

当输入包含以下关键词时，视为对上一轮的延续请求：

```
continue, go on, next step, keep going, continue this, follow up
继续, 接着, 下一步, 然后呢
```

触发条件：存在 follow-up 关键词 **且** 无专用路由关键词命中 **且** 历史中有有效的 `recent_route`。

## LLM 分类器

### 触发条件

- 多路由关键词冲突时
- 无关键词命中但输入长度 ≥ `LLM_CLASSIFY_MIN_LENGTH`（默认 12）

### 调用参数

- `temperature=0`
- `max_tokens=64`

### Prompt 结构

```
Choose the best route for the user's latest request.
Available routes:
- simple: direct answer or ordinary conversation
- react: tool use, search, retrieval, calculation, or action-oriented tasks
- plan: explicit planning, decomposition, roadmap, or multi-step execution

Candidate routes: {candidates}
Most recent route: {recent_route}
Recent conversation:
{last 6 messages}

Latest user request:
{input_text}

Return the route name only on the first line whenever possible.
Return exactly one of: simple, react, plan.
```

### 响应解析（优先级从高到低）

| 模式 | 条件 | confidence |
|------|------|-----------|
| `token` | 清理后为单个有效路由名 | 0.72 |
| `json` | 包含 `{"route": "...", "reason": "...", "confidence": N}` | 使用返回值（0.0–1.0） |
| `text_fallback` | 文本中通过正则/别名提取到路由名 | 0.60 |

解析失败时进入语义回退。

## 语义回退

当 LLM 返回空响应或解析失败时，使用 phrase-scoring 机制：

- 对输入文本匹配 `react_phrases`（如 latest, news, 最新, 查一下 等）和 `plan_phrases`（如 outline, milestones, 规划, 路线 等）
- 哪组得分高就选哪个路由（confidence 0.42）
- 两组得分相同且都 > 0 → 偏向 `plan`（confidence 0.38）
- 两组都为 0 且存在 recent_route → 复用 recent_route（confidence 0.40）
- 全部失败 → `simple`（confidence 0.25）

## 置信度等级

| 决策路径 | confidence |
|----------|-----------|
| follow-up 复用 | 0.98 |
| 单一关键词命中 | 0.92 |
| LLM token 模式 | 0.72 |
| LLM json 模式 | LLM 返回值 |
| 启发式（多路由冲突，LLM 不可用） | 0.65 |
| LLM text_fallback 模式 | 0.60 |
| 语义回退默认 | 0.55 |
| 语义回退 phrase-scoring | 0.38–0.42 |
| 全部失败兜底 | 0.25 |

## 自定义扩展

`IntentClassifier` 构造函数接受 `route_keywords` 参数，可覆盖或扩展默认关键词：

```python
classifier = IntentClassifier(
    llm=my_llm,
    route_keywords={
        "react": ["fetch", "query", "api call", "调用接口"],
        "plan": ["design", "architecture", "设计方案"],
    },
)
```

传入的关键词会**替换**对应路由的默认列表。未传入的路由保留默认关键词。

其他可配置项：
- `enable_llm_fallback`：是否启用 LLM 分类（默认 `True`）
- `llm_classify_min_length`：触发 LLM 分类的最小输入长度（默认 12）

## Trace 字段

API 响应和浏览器 trace 面板暴露以下路由决策信息：

| 字段 | 含义 |
|------|------|
| `route` | 最终生效的路由 |
| `requested_route` | 分类器建议的路由（通常与 route 相同） |
| `route_source` | 决策来源：`history` / `rule` / `llm_classify` / `llm_fallback` / `heuristic` / `default` |
| `matched_routes` | 关键词命中的专用路由列表 |
| `recent_route` | 历史中最近一次 assistant 消息的路由 |
| `follow_up` | 是否为 follow-up 请求 |
| `reason` | 决策原因的自然语言描述 |
| `confidence` | 决策置信度（0.0–1.0） |
| `signals` | 详细信号：input_length、matched_keywords、follow_up_keywords、used_llm 等 |
| `llm_route` | LLM 返回的路由（仅 LLM 参与时存在） |
| `fallback_route` | 回退路由（仅发生回退时存在） |
