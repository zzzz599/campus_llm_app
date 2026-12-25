# 实验记录 · exp_audit_eval（报告 4.4 大模型审核）

- `exp_id` = audit_eval　配置文件 = `configs/llm_audit.json`　seed = 42
- 运行命令：`python scripts/repro.py --config configs/llm_audit.json`
- 输出目录：`runs/audit_eval/`（`config.json` / `metrics.json` / `log.txt`）

## 1. 目的
验证审核模块输出的是**可回溯到原文证据的结构化 JSON**，并量化规则后端在 D2 固定样本上的
Accuracy / Macro-F1 / 证据回溯情况。

> 范围声明：本实验默认后端为 `mock`（`ml/llm_client.py` 中的离线关键词规则器），
> **不调用真实大模型，因此 0.87/0.8618 不是在线大模型审核准确率**。
> 切换 `LLM_BACKEND / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY` 后可接 OpenAI 兼容服务，
> 但真实模型效果需要另行采样评测，本文不代为声称。

## 2. 设置
- 数据：D2 前 200 条（与教师基线 `reports/llm.json` 的样本口径一致）。
- 输出 schema：`label / confidence / evidence[{span,start,end,reason}] / backend / model /
  degraded / attempts`。
- “证据可回溯”判定：`evidence` 非空，且每条证据满足
  `text[start:end] == span`。
- 重试与降级：解析失败按 `0.2*attempt` 秒线性退避（0.2/0.4/0.6s），最多 3 次；
  全部失败后降级到规则判定并标记 `degraded=true`。mock 正常返回时重试与降级均为 0。

## 3. 结果

| 指标 | 修复前（教师基线产物） | 本次离线复跑 |
|---|---|---|
| Accuracy | 0.8250 | **0.8700** |
| Macro-F1 | 0.8091 | **0.8618** |
| 证据可回溯 | 96/200（normal 样本证据为空串） | **200/200** |
| 证据 span 总数 | 0（基线为纯文本片段） | 200 |
| 重试 / 降级次数 | 字段不存在 | 0 / 0 |

### 3.1 证据按生成原因分类（本次新增）

200 条预测共产生 200 条证据片段，按 `reason` 前缀区分：

| 证据类型 | 数量 | 含义 |
|---|---|---|
| `命中线索：…`（违规命中片段） | 124 | 预测为非 normal 且在原文定位到线索词，是真正的违规证据 |
| `未命中广告/辱骂/隐私线索`（normal 表态片段） | 76 | 预测为 normal 时给出的“未命中”说明性片段，不是违规证据 |
| `词表未命中，回退首段`（首段兜底） | 0 | 标签非 normal 但找不到线索词时的兜底片段；本样本集为 0 |

对应预测分布：非 normal 124 条、normal 76 条。三类片段都满足字符串可回溯，
但报告与界面应区分“违规命中”和“判为正常的说明”，不能把 200 条都表述成违规证据。

## 4. 结论
- Accuracy 0.8250→0.8700 的差异来自规则词表与 normal 证据口径的补全，而非模型训练或超参搜索：
  规则器在线索词上补充了“免费领/出售/私聊/没上过学/配问”等表达，normal 分支返回开头片段作为可回溯说明。
- 证据回溯率提升到 200/200 的关键是证据抽取改为**以命中词为中心向左右各扩 6 字、重叠窗口合并**，
  且 `span` 直接由原文切片得到，因此必然满足 `text[start:end]==span`。
- 重试与降级路径在 mock 正常返回时不会触发，由单元测试与 `scripts/http_regression.py`
  构造非法模型输出来覆盖（验证重试到上限后降级）。
- 规则器对字符级对抗扰动较脆弱，相关压力测试见选做实验
  [exp_adversarial_audit.md](exp_adversarial_audit.md)：在冻结词表、不针对测试集扩词的前提下，
  插符号/语气字/谐音会造成明显逃逸，简单归一化只能恢复其中一部分。

## 5. 异常与失败记录

| 现象 | 原因 | 处理 |
|---|---|---|
| 基线 `reports/llm.json` 的 model 写 Qwen2.5-7B-Instruct，实际为 mock | `PROFILES` 曾缺少 `mock` 键，错误回落到 local 配置（见 `docs/06`） | 补 `"mock": ("", "mock-rule")`，`/api/stats` 显示 `mock-rule` |
| 修复后指标高于教师基线 | 规则词表扩充、normal 证据口径补全 | 保留 `reports/llm.json` 不覆盖，并说明差异来源 |
| 把 normal 表态片段误当成违规证据 | 只统计了证据总数，未区分 `reason` | `metrics.json` 新增 `evidence_by_reason` 三分类计数 |

## 6. 复现校验
- [x] `runs/after_fix/llm.json` 与 `runs/audit_eval/metrics.json` 指标一致（0.8700 / 0.8618）
- [x] 证据三分类：违规命中 124、normal 表态 76、首段回退 0
- [x] `reports/numbers.csv` N13–N16、N19–N20 已填

## 7. 界面展示

违规内容在发布时被拦截，页面展示分类、置信度与命中证据片段：

![审核拦截](screenshots/03_audit_block.png)

审核记录列表同时保留放行与拦截结果，证据列与原文片段一致：

![审核记录](screenshots/04_audit_records.png)

推荐侧的可解释理由与异常提示见 `docs/screenshots/01_login_fallback.png`、
`02_personalized.png`、`05_error_state.png`。
