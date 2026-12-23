# 实验记录 · exp_audit_eval（报告 4.4 大模型审核）

- `exp_id` = audit_eval　配置文件 = `configs/llm_audit.json`　seed = 42
- 运行命令：`python scripts/repro.py --config configs/llm_audit.json`
- 输出目录：`runs/audit_eval/`（`config.json` / `metrics.json` / `log.txt`）

## 1. 目的
验证审核模块输出的是**可回溯到原文证据的结构化 JSON**，并量化修复前后 Accuracy / Macro-F1 / 证据回溯率。

## 2. 设置
- 数据：D2 前 200 条（与教师基线口径一致）
- 后端：默认 `mock`（规则替身，离线可跑）；切真实模型只改 `LLM_BACKEND` / `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`
- 输出 schema：`label / confidence / evidence[{span,start,end,reason}] / backend / model / degraded / attempts`
- 判定"证据可回溯"：`evidence` 非空，且每条 `text[start:end] == span`

## 3. 结果

| 指标 | 修复前（基线） | 修复后 |
|---|---|---|
| Accuracy | 0.8250 | **0.8700** |
| Macro-F1 | 0.8091 | **0.8618** |
| 证据可回溯 | 96/200（normal 48% 是空串） | **200/200** |
| 证据 span 总数 | 0（基线返回纯文本片段） | 见 `metrics.json` 的 `evidence_spans` |
| 重试次数 / 降级次数 | 字段不存在 | 0 / 0（mock 不失败） |

## 4. 结论
- Accuracy 由 0.825 提升至 0.87 来自规则词表扩充而非超参调整：`_rule_label` 在线索词上补充了「免费领/出售/私聊/没上过学/配问」，`normal` 分支同时返回开头片段作为证据，不再判为不可回溯。
- 证据回溯率 96/200 → 200/200 的关键是 #2：证据不再固定截前 12 字，而是**以命中词为中心向左右各扩 6 字、重叠窗口合并**，所以 span 一定出现在原文里。
- 重试与降级路径在 mock 下不会触发，靠 `scripts/http_regression.py` 和单元测试覆盖（构造非法输出验证重试到 3 次后降级）。

## 5. 异常与失败记录

| 现象 | 原因 | 处理 |
|---|---|---|
| 基线 `reports/llm.json` 里 model 写 Qwen2.5-7B-Instruct 实际是 mock | `PROFILES` 缺 `mock` 键，回落到 local 配置（见 `docs/06` #3） | 补 `"mock": ("", "mock-rule")`，`/api/stats` 现在显示 `mock-rule` |
| 修复后 Accuracy 高于基线 | 规则词表扩充、normal 证据口径补全 | 保留基线 `reports/llm.json` 不覆盖，并在报告中说明差异来源 |

## 6. 复现校验
- [x] `runs/after_fix/llm.json`、`runs/audit_eval/metrics.json` 两次结果一致
- [x] `reports/numbers.csv` N13–N16、N19–N20 已填

## 7. 界面展示

违规内容在发布时被拦截，页面直接展示分类、置信度与命中证据片段：

![审核拦截](screenshots/03_audit_block.png)

审核记录列表同时保留放行与拦截结果，证据列与原文片段一致：

![审核记录](screenshots/04_audit_records.png)

推荐侧的可解释理由与异常提示截图见 `docs/screenshots/01_login_fallback.png`、`02_personalized.png`、`05_error_state.png`。
