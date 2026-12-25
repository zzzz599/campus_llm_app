# 校园社群大模型推荐与审核平台

[![tests](https://github.com/zzzz599/campus_llm_app/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zzzz599/campus_llm_app/actions/workflows/ci.yml)

本仓库为人工智能课程综合项目成果，主题为面向校园社群的大模型推荐与内容审核平台。`ml/`、`app/`、`data/`、`scripts/gen_data.py` 来源于教师给定基线，目录结构与文件名称保持不变；其中按任务书要求修正的“注释与实现不一致”问题逐条记录在 `docs/06_注释不一致记录表.md`，其余功能、实验与测试改动均可在 Git 提交历史中追溯。`configs/`、`runs/`、`reports/`、`docs/`、`tools/` 为本组新增内容。

---

## 一、快速验证

```powershell
python scripts/verify_issues.py                       # 逐条核验 8 处注释与实现不一致
python scripts/smoke_test.py                          # 数据规模、模块导入与接口连通性检查
python ml/train.py --all --out runs/baseline_repro    # 复现基线，结果写入 runs/
```

`verify_issues.py` 按「文件位置、注释描述、实际实现」三项输出核验结果，同时写入 `runs/issue_check/report.json`。8 条问题的完整记录与修正依据见 `docs/06_注释不一致记录表.md`。

`reports/` 内教师给定的基线报告（`*.json`、`*.md`）保持原样，本组未覆盖；新增的 `reports/numbers.csv` 是报告数字追溯表。所有重跑结果通过 `--out` 参数写入 `runs/`。

---

## 二、运行环境

运行只依赖 CPU，默认使用离线 `mock` 规则后端，不需要 GPU、网络或模型权重。

> **大模型口径：** 验收中的 Accuracy 0.87、Macro-F1 0.8618、证据回溯 200/200 等均为 `mock`
> 离线规则后端在固定样本上的结果，**不是 Qwen 等在线大模型的成绩**；仓库未使用真实 API Key
> 完成联网实测，不能表述为“已接入并验证真实大模型”。代码保留 OpenAI 兼容切换入口
> （`LLM_BACKEND/LLM_BASE_URL/LLM_MODEL/LLM_API_KEY`），接入真实服务后需另行采样评测。
> 重试与降级在正常 mock 路径下触发次数为 0，相关行为由构造非法输出的异常单元测试覆盖。

仓库不提交虚拟环境；建议使用独立 conda 环境安装依赖，不要改动系统解释器：

```powershell
conda create -n campus_rec python=3.11 -y
conda activate campus_rec
python -m pip install -r requirements-dev.txt
```

每次运行前先执行 `conda activate campus_rec`。`requirements.txt` 是服务与训练所需的最小运行依赖；`requirements-dev.txt` 额外包含测试与曲线绘制依赖。界面自动化测试优先调用系统已安装的 Edge，其次使用 Playwright 自带 Chromium，两者都不可用时浏览器用例自动跳过；需要使用自带 Chromium 时，再安装 `playwright` 并执行 `python -m playwright install chromium`。

上述依赖版本以各文件中的下限为准。本次仓库验收使用 Python 3.14.6 + NumPy 2.4.6 的已有 Anaconda 环境完成，`pytest` 的 36 项测试全部通过；CI 在 Python 3.11 与 3.12 两个版本上执行同一套测试。

---

## 三、目录约定

| 目录 | 内容 | 是否提交 |
|---|---|---|
| `configs/` | 每个实验一份配置，随机种子与超参写入配置文件 | 是 |
| `scripts/` | 数据生成、实验入口、性能压测、冒烟测试脚本 | 是 |
| `runs/<exp_id>/` | `config.json`、`metrics.json`、`log.txt` 与曲线图 | 是 |
| `reports/numbers.csv` | 报告数字与对应实验、脚本、种子、产物的对照表 | 是 |
| `docs/` | 接口约定、模块图、数据说明书、注释不一致记录表 | 是 |

`runs/` 内的产物随代码提交。报告中引用的每个数字均须在仓库中找到对应输出文件。

---

## 四、数据生成与基线运行

```powershell
python scripts/gen_data.py                 # 生成 D1 至 D4 数据
python ml/train.py --all --out runs/baseline_repro
python app/main.py                         # 访问 http://127.0.0.1:8000
```

四个页面验证通过后运行冒烟测试，结果保存为 `runs/smoke_<日期>/report.json`，作为接口冻结阶段的验证记录：

```powershell
python scripts/smoke_test.py
```

### 运行时数据限制与演示闭环

服务是**单机内存原型**：运行时新发布的物品、审核记录、推荐缓存与计时样本只保存在进程内存
（`app/main.py` 的 `ENGINE`），重启即清空，不回写 `data/*.csv`，也没有数据库，不能称为
带持久化存储的生产系统。字段与 `selection_count` 口径见 [docs/02_模块图.md](docs/02_模块图.md)。

课堂演示建议按下面的真实链路操作（推荐接口使用默认 `k=10`，含 2 个新鲜探索位）：

1. **登录**：输入 `u0001` 进入；输入不存在的用户时显示错误态。
2. **发布被拦截**：粘贴违规广告文本，页面展示“已拦截”、分类、置信度与命中证据，该内容不进入推荐池。
3. **发布放行并进入推荐**：发布一条正常内容，审核通过后物品即时扩列、推荐缓存失效；重新请求推荐时，新内容以“新鲜”理由出现，证据中带 `basis=fresh`、`item_id` 与发布时间。
4. **审核记录**：审核列表同时保留放行与拦截记录，证据片段可在原文回溯。

界面截图可在启动服务后用 `python scripts/ui_screenshots.py` 在干净进程中重新生成到 `docs/screenshots/`。

---

## 五、运行单个实验

```powershell
# 1. 复制配置模板，修改超参与 exp_id
copy configs\_template.json configs\lr_grid.json

# 2. 执行实验
python scripts/repro.py --config configs\lr_grid.json

# 3. 产物写入 runs\<exp_id>\，并将结果数字登记到 reports\numbers.csv
```

`repro.py` 依次完成固定随机种子、保存本次配置、执行实验、写入 `metrics.json` 与 `log.txt` 四项工作。实验函数在该文件顶部的 `EXPERIMENTS` 中注册，新增实验按相同结构接入。已有配置文件可直接运行，例如 `python scripts/repro.py --config configs/lr_grid.json`；只有新增实验时才需要复制模板。

### 选做拓展实验（与必做指标分开）

以下两项为选做内容，独立脚本、独立产物与独立文档，**不计入四项必做实验成绩**，引用时不要与必做指标混写：

- 推荐多样性：`python scripts/exp_diversity.py`，说明见 [docs/exp_diversity.md](docs/exp_diversity.md)，产物在 `runs/diversity/`。
- 审核对抗鲁棒性：`python scripts/exp_adversarial_audit.py`，说明见 [docs/exp_adversarial_audit.md](docs/exp_adversarial_audit.md)，产物在 `runs/adversarial_audit/`。

---

## 六、提交规范

```powershell
powershell -File tools\commit.ps1 -Type exp -Scope lr -Msg "L2 网格搜索 7 组" -Seed 42 -Out "runs/lr_grid_20261223"
```

提交脚本先检查 `out=` 指向的目录是否存在，再按统一格式拼接提交信息。格式为：

```
<type>(<scope>): <改动内容> | seed=<种子> | out=<产物目录>
例：exp(lr): L2 网格搜索 7 组 | seed=42 | out=runs/lr_grid_20261223
```

`type` 限定为 `feat / fix / exp / perf / docs / test / chore` 七类。

仓库初始结构由 `tools/init_repo.ps1` 创建，该脚本建立 6 条工作分支、完成首次基线提交并将 `main` 设为主分支。

---

## 七、提交前核对

1. 本次改动对应的产物是否位于 `runs/` 目录。
2. 报告引用的数字是否已在 `reports/numbers.csv` 登记。
3. 提交信息中 `out=` 路径是否真实存在。
4. 提交信息是否能独立说明改动内容与原因，使组内成员与教师据此判断改动范围。
