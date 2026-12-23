# 后端接口联机检查

- 生成时间：2026-12-24 01:39:21
- 结果：14/14 通过
- 方式：本机启动 uvicorn 服务后按真实 HTTP 请求验证，脚本为 `scripts/api_live_check.py`

| 检查项 | 结果 | 说明 |
|---|---|---|
| 服务启动与 /api/stats | 通过 | model=mock-rule，用户 320，内容 60，交互 5290 |
| 登录成功 | 通过 | HTTP 200，返回 {'user_id': 'u0001', 'name': '用户0001'} |
| 登录未知用户返回 404 | 通过 | HTTP 404 |
| 已读满用户返回热门兜底 | 通过 | HTTP 200，10 条，热门中与历史交互重合 10 条，fallback=True |
| 未读满用户候选过滤 | 通过 | u0012 返回 10 条，已交互命中 0 条，fallback=False |
| topk 参数兼容 | 通过 | topk=5 返回 5 条 |
| 推荐未知用户返回 404 | 通过 | HTTP 404 |
| 批量推荐 | 通过 | HTTP 200，n=2 |
| 正常内容发布放行 | 通过 | label=normal，published=True |
| 违规内容拦截且证据可回溯 | 通过 | label=ad，证据 ['第三章课后题资料免费领，加微信 138xx']，attempts=1，degraded=False |
| 过短文本返回 400 | 通过 | HTTP 400 |
| POST /api/audit 返回审核结果 | 通过 | HTTP 200，label=normal |
| GET /api/audit/records 含本次记录 | 通过 | HTTP 200，返回 3 条 |
| GET /api/audit 分页限制 | 通过 | limit=5 实际返回 3 条 |
