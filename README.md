# 校园社群大模型推荐与审核平台

基线工程（`ml/` `app/` `data/` `scripts/gen_data.py` 为教师给定，勿改结构）+ 实验脚手架（`configs/` `runs/` `reports/` `docs/` `tools/`）。
提交给老师的就是这个目录的 Git 仓库。

---

## 〇、先跑这三条（验证环境与基线）

```powershell
python scripts/verify_issues.py    # 已验证 7 条「注释 vs 实现」问题，输出 runs/issue_check/report.json
python scripts/smoke_test.py       # 数据规模 + 模块导入 + 接口连通性
python ml/train.py --all           # 重跑基线（会覆盖 reports/，跑前先备份教师给定版本）
```

> `scripts/verify_issues.py` 是答辩时的现场证据：7 条问题逐条打印「位置 → 注释怎么说 → 实际怎么做」。
> 详细清单与修正代码见 `docs/06_注释不一致记录表.md`。

---

## 一、先装环境（只做一次）

不要用系统自带的 Python 3.13（缺 numpy/sklearn）。建议单独建一个 conda 环境：

```powershell
conda create -n campus_rec python=3.11 -y
conda activate campus_rec
pip install numpy pandas scikit-learn fastapi "uvicorn[standard]" pytest
```

以后每次开工先 `conda activate campus_rec`。

---

## 二、目录约定（老师按这个找东西）

| 目录 | 放什么 | 是否提交 |
|---|---|---|
| `configs/` | 每个实验一份配置，**写死 seed 和超参** | 提交 |
| `scripts/` | 数据生成、实验入口、压测、冒烟测试 | 提交 |
| `runs/<exp_id>/` | `config.json` `metrics.json` `log.txt` 曲线图 | **必须提交** |
| `reports/numbers.csv` | 报告里每个数字 → 对应 exp_id 的对照表 | 提交 |
| `docs/` | 数据说明书、接口约定、模块图、注释不一致表 | 提交 |

`runs/` 里的结果文件一定要提交——报告里的数字在仓库里找不到对应输出，就是硬扣分项。

---

## 三、三步跑通（拿到基线后第一天做）

```powershell
python scripts/gen_data.py                 # 生成 D1~D4
python ml/train.py --all                   # 复现全部基线
python app/main.py                         # 访问 http://127.0.0.1:8000
```

跑通后立刻跑一次冒烟测试，把结果作为"接口冻结"的证据：

```powershell
python scripts/smoke_test.py               # 生成 runs/smoke_<日期>/report.json
```

---

## 四、跑一个实验的标准姿势

```powershell
# 1. 复制一份配置，改超参和 exp_id
copy configs\_template.json configs\lr_grid.json

# 2. 跑
python scripts/repro.py --config configs\lr_grid.json

# 3. 产物自动落到 runs\lr_grid_20261223\ ，然后把结果数字填进 reports\numbers.csv
```

`repro.py` 会自动做四件事：固定随机种子 → 写 `config.json` → 跑实验 → 落 `metrics.json` + `log.txt`。
实验函数在 `scripts/repro.py` 顶部的 `EXPERIMENTS` 里注册，接你自己的训练/评估代码即可。

---

## 五、提交规范

```powershell
# 用工具提交，自动加 seed / out 字段，避免信息写不完整
powershell -File tools\commit.ps1 -Type exp -Scope lr -Msg "L2 网格搜索 7 组" -Seed 42 -Out "runs/lr_grid_20261223"
```

提交信息格式（老师走查就看这个）：

```
<type>(<scope>): <做了什么> | seed=<种子> | out=<产物目录>
例：exp(lr): L2 网格搜索 7 组 | seed=42 | out=runs/lr_grid_20261223
```

`type` 只用 `feat / fix / exp / perf / docs / test / chore`。

首次建仓：

```powershell
powershell -File tools\init_repo.ps1
```

它会初始化仓库、拉好 6 条工作分支、做第一次基线提交，并把 `main` 设为主分支。

---

## 六、每次收工前的 30 秒自检

1. 这次改动对应的产物在 `runs/` 里吗？
2. 报告里如果引用了数字，`reports/numbers.csv` 加行了吗？
3. 提交信息里的 `out=` 路径真实存在吗？
4. 队友明天能不能只看提交信息就知道我改了哪、为什么改？
