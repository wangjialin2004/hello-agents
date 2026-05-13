# 记忆系统改进策略

## 概述

基于对现有记忆框架的代码审查，本文档提出分阶段改进方案。按优先级分为三个阶段：P0（影响可用性）、P1（影响质量）、P2（架构优化）。

---

## P0：可用性修复（建议1-2周内完成）

### 1. 修复中文召回失效

**问题**：WorkingMemory.recall 用空格 split 做分词，中文句子无法拆分。

**方案**：
- 引入轻量分词：使用 jieba 或基于正则的 CJK 字符拆分
- 复用已有的 `TOKEN_PATTERN`（已支持 `一-鿿`），将 working memory 的 recall 改为与 manager 一致的 tokenize 逻辑

```python
# working.py recall 改造
def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
    self._purge_expired()
    query_tokens = self._tokenize(query)
    scored: list[MemoryItem] = []
    for item in self._items.values():
        item_tokens = self._tokenize(f"{item.summary} {item.content}")
        overlap = len(query_tokens & item_tokens)
        if overlap == 0 and query_tokens:
            continue
        item.score = float(overlap) / max(len(query_tokens), 1)
        scored.append(item)
    scored.sort(key=lambda i: (i.score or 0.0, i.updated_at), reverse=True)
    return scored[:top_k or self.config.top_k]
```

**工作量**：0.5天

---

### 2. 修复 top_k 被忽略的问题

**问题**：`_resolve_query_budgets` 丢弃 top_k，硬编码预算值。

**方案**：按比例缩放预算值，使总预算接近用户请求的 top_k。

```python
def _resolve_query_budgets(self, query_intent: str, top_k: int) -> dict[str, int]:
    base = self.QUERY_INTENT_BUDGETS.get(query_intent, self.QUERY_INTENT_BUDGETS["general"])
    base_total = sum(base.values()) or 1
    scale = max(top_k, 1) / base_total
    return {k: max(1, round(v * scale)) if v > 0 else 0 for k, v in base.items()}
```

**工作量**：0.5天

---

### 3. 外部服务降级机制

**问题**：Milvus/Neo4j 不可用时整个系统崩溃。

**方案**：引入 `GracefulStore` 包装层，连接失败时自动降级。

```
正常模式：Embedding → Milvus 向量搜索 → 精确召回
降级模式：DocumentStore 全文扫描 + 关键词匹配 → 模糊召回
```

具体改动：
- MilvusStore/Neo4jStore 构造函数不再抛异常，改为设置 `self.available = False`
- 各 Memory 类的 recall/save 检查 store.available，不可用时 fallback
- 添加健康检查定时任务，服务恢复后自动切回正常模式

```python
class MilvusStore:
    def __init__(self, config: MemoryConfig) -> None:
        self.available = False
        # ... 初始化代码 ...
        try:
            self.verify_connectivity()
            self.available = True
        except (ConfigurationError, ToolExecutionError):
            logger.warning("Milvus unavailable, memory will use fallback mode")

    def search(self, memory_type, vector, limit) -> list[dict]:
        if not self.available:
            return []  # 调用方 fallback 到 DocumentStore
        # ... 正常搜索逻辑 ...
```

**工作量**：2天

---

## P1：质量提升（建议2-4周内完成）

### 4. 语义去重改用向量相似度

**问题**：`_find_merge_candidate` 全表扫描 + 精确匹配，漏掉语义重复。

**方案**：
- 新记忆存入前，先用 embedding 在向量库中搜索 top-3
- 相似度超过阈值（如 0.92）的视为候选合并项
- 保留现有的精确匹配作为快速路径

```python
def _find_merge_candidate(self, item: MemoryItem) -> Optional[MemoryItem]:
    # 快速路径：精确匹配
    exact = self._exact_match(item)
    if exact:
        return exact
    # 语义路径：向量近似
    vector = self.embedder.embed_query(item.summary or item.content)
    results = self.milvus_store.search(self.memory_type, vector, limit=3)
    for result in results:
        if result.get("score", 0) >= 0.92:
            candidate = self.document_store.get_item(result["id"])
            if candidate and self._is_same_subject(candidate, item):
                return candidate
    return None
```

**工作量**：1天

---

### 5. 意图分类增强

**问题**：纯关键词匹配，覆盖率低且无法处理模糊表达。

**方案**：两级分类架构
- 第一级：保留关键词快速匹配（零延迟）
- 第二级：关键词未命中时，用 embedding 与预定义意图描述做余弦相似度

```python
INTENT_DESCRIPTIONS = {
    "profile_lookup": "查询用户个人信息、偏好、身份、约束条件",
    "task_continuation": "继续当前任务、下一步操作、恢复工作",
    "history_lookup": "回顾过去发生的事、历史记录、之前的对话",
    "perceptual_lookup": "查找图片、截图、视觉内容",
}

def _classify_query_intent(self, query: str) -> str:
    # 第一级：关键词快速路径
    fast_result = self._keyword_intent(query)
    if fast_result != "general":
        return fast_result
    # 第二级：语义匹配
    query_vec = self.embedder.embed_query(query)
    best_intent, best_score = "general", 0.0
    for intent, desc in self.INTENT_DESCRIPTIONS.items():
        desc_vec = self._get_cached_intent_vector(intent, desc)
        score = cosine_similarity(query_vec, desc_vec)
        if score > best_score:
            best_intent, best_score = intent, score
    return best_intent if best_score > 0.65 else "general"
```

**工作量**：1.5天

---

### 6. 记忆冲突检测与解决

**问题**：矛盾记忆直接覆盖，无感知。

**方案**：
- 合并前检测语义冲突（同一 subject + 同一 kind 但 content 语义相反）
- 冲突时标记旧记忆为 `status: superseded`，保留审计轨迹
- 可选：通知 agent 存在冲突，让 agent 决定如何处理

```python
def _merge_item(self, existing: MemoryItem, incoming: MemoryItem) -> MemoryItem:
    if self._is_contradictory(existing, incoming):
        existing.metadata["status"] = "superseded"
        existing.metadata["superseded_by"] = incoming.id
        self.document_store.save_item(existing)
        # 作为新记忆存入而非合并
        incoming.metadata["supersedes"] = existing.id
        return incoming
    # 正常合并逻辑...
```

**工作量**：2天

---

### 7. Episodic 衰减曲线对齐

**问题**：episodic 用 24h 线性衰减，scorer 用 72h 半衰期，不一致。

**方案**：统一使用指数衰减，半衰期可配置。

```python
def _recency_bonus(self, updated_at: datetime, now: datetime) -> float:
    age_hours = max((now - updated_at).total_seconds(), 0) / 3600.0
    half_life = self.config.episodic_recency_half_life_hours  # 默认 72
    return max(0.1, 0.5 ** (age_hours / half_life))
```

**工作量**：0.5天

---

## P2：架构优化（建议1-2月内完成）

### 8. Budget 裁剪性能优化

**问题**：逐行删除 + 每次重新渲染，O(n²) 复杂度。

**方案**：预计算每行字符贡献量，按分数排序后批量删除，只渲染一次。

```python
def apply(self, result: ContextResult) -> ContextResult:
    result.rendered = render_sections(result.sections)
    if len(result.rendered) <= self.max_chars:
        return result
    candidates = []
    for section_name in ("Trace", "Evidence", "Tools", "State"):
        section = result.get_section(section_name)
        if not section:
            continue
        for i, line in enumerate(section.lines):
            score = section.artifacts[i].total_score if i < len(section.artifacts) else 0
            candidates.append((score, len(line), section, i))
    candidates.sort(key=lambda x: x[0])
    overflow = len(result.rendered) - self.max_chars
    removed, to_remove = 0, []
    for score, char_count, section, idx in candidates:
        if removed >= overflow:
            break
        to_remove.append((section, idx))
        removed += char_count
    for section, idx in sorted(to_remove, key=lambda x: x[1], reverse=True):
        section.lines.pop(idx)
        if idx < len(section.artifacts):
            section.artifacts.pop(idx)
    result.rendered = render_sections(result.sections)
    return result
```

**工作量**：1天

---

### 9. 并发安全

**问题**：WorkingMemory 的 `_items` dict 无并发保护。

**方案**：引入 `threading.Lock` 保护写操作。

```python
import threading

class WorkingMemory(BaseMemory):
    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config=config, memory_type="working")
        self._items: dict[str, MemoryItem] = {}
        self._lock = threading.Lock()

    def save(self, item: MemoryItem) -> MemoryItem:
        with self._lock:
            if item.expires_at is None:
                item.expires_at = utcnow() + timedelta(seconds=self.config.working_ttl_seconds)
            item.touch()
            self._items[item.id] = item
            self._purge_expired()
            return item
```

**工作量**：0.5天

---

### 10. 基于遗忘曲线的动态重要性

**问题**：importance 是静态值，不随访问模式变化。

**方案**：引入 effective_importance，综合原始重要性 + 访问频率 + 时间衰减。

```python
def effective_importance(self, item: MemoryItem) -> float:
    base = item.importance
    metadata = item.metadata or {}
    access_count = int(metadata.get("access_count", 0))
    access_boost = min(access_count * 0.05, 0.3)

    last_accessed = metadata.get("last_accessed_at")
    if last_accessed:
        idle_hours = (utcnow() - parse_iso(last_accessed)).total_seconds() / 3600
    else:
        idle_hours = (utcnow() - item.created_at).total_seconds() / 3600
    decay = 0.5 ** (idle_hours / 168)  # 一周半衰期

    return min(1.0, (base + access_boost) * decay)
```

在 prune 和 recall 排序中使用 `effective_importance` 替代静态字段。

**工作量**：1.5天

---

### 11. 图记忆深度利用

**问题**：只查第一个 entity 的直接关系，浪费了图结构。

**方案**：支持 2-hop 关系查询，基于图路径做关联记忆召回。

```python
def recall_with_graph(self, query: str, top_k: int) -> list[MemoryItem]:
    direct_results = self._vector_recall(query, top_k)
    entities = set()
    for item in direct_results:
        for e in item.metadata.get("entities", []):
            entities.add(e.get("name", ""))
    related_ids = set()
    for entity in entities:
        neighbors = self.graph_store.get_2hop_memories(entity, limit=3)
        related_ids.update(neighbors)
    existing_ids = {item.id for item in direct_results}
    extra_ids = related_ids - existing_ids
    if extra_ids:
        direct_results.extend(self.document_store.get_items(extra_ids))
    return direct_results[:top_k]
```

Neo4j 端新增 2-hop 查询：
```cypher
MATCH (e:Entity {name: $name})-[*1..2]-(other:Entity)<-[:HAS_ENTITY]-(m:Memory)
RETURN DISTINCT m.id AS memory_id LIMIT $limit
```

**工作量**：3天

---

### 12. 记忆提取容错增强

**问题**：LLM 返回格式异常时整批丢弃。

**方案**：逐条解析 + regex fallback 保底提取。

```python
def _fallback_extract(self, user_text: str, assistant_text: str) -> dict:
    facts = []
    patterns = [
        r"我(?:是|叫|在|做|喜欢|偏好|不喜欢)(.+)",
        r"(?:my name is|i am|i prefer|i like)\s+(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_text, re.IGNORECASE)
        if match:
            facts.append({
                "content": user_text,
                "summary": match.group(0)[:100],
                "metadata": {"kind": "user_profile", "subject": "user"},
                "importance": 0.7,
                "tags": ["user_memory"],
                "source": "fallback_extract",
            })
    return {"semantic_facts": facts, "episodic_events": [], "perceptual_references": []}
```

**工作量**：1.5天

---

## 实施路线图

| 阶段 | 改进项 | 预估工作量 | 优先级 |
|------|--------|-----------|--------|
| Week 1 | #1 中文召回 + #2 top_k 修复 + #7 衰减对齐 | 1.5天 | P0/P1 |
| Week 2 | #3 降级机制 | 2天 | P0 |
| Week 3 | #4 语义去重 + #5 意图分类 | 2.5天 | P1 |
| Week 4 | #6 冲突检测 + #12 提取容错 | 3.5天 | P1 |
| Week 5-6 | #8 Budget优化 + #9 并发 + #10 遗忘曲线 | 3天 | P2 |
| Week 7-8 | #11 图深度利用 | 3天 | P2 |

**总计**：约 15.5 人天

---

## 验证标准

每项改进需满足：
1. 单元测试覆盖核心逻辑
2. 集成测试验证端到端行为（含中文场景）
3. 性能基准：1000条记忆下 recall < 200ms（降级模式 < 500ms）
4. 降级测试：手动断开外部服务后系统仍可正常运行