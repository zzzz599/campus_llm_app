# 界面截图

本目录保存系统关键状态的界面截图，用于课程报告与汇报材料。

| 文件 | 对应场景 |
| --- | --- |
| `01_login_fallback.png` | 已读完全部内容的用户登录后，返回全站热门兜底推荐及理由 |
| `02_personalized.png` | 未读满用户的个性化推荐结果及推荐理由 |
| `03_audit_block.png` | 违规内容被拦截，展示分类、置信度与命中证据 |
| `04_audit_records.png` | 审核记录列表，同时包含放行与拦截结果 |
| `05_error_state.png` | 不存在的用户请求推荐时，推荐区内显示错误提示 |

## 复现方式

1. 启动后端：`python app/main.py`，服务监听 `http://127.0.0.1:8000`。
2. 安装截图依赖：`pip install playwright`。脚本使用本机 Microsoft Edge，无需额外下载浏览器内核。
3. 在仓库根目录运行：`python scripts/ui_screenshots.py`。

脚本使用固定测试账号与示例文本执行操作；审核记录保存在服务进程内存中，服务重启后清空，不写入 `data/` 数据文件。
