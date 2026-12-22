# 校园社群大模型推荐与审核平台

这个仓库就是我们组交的东西。`ml/` `app/` `data/` `scripts/gen_data.py` 是老师给的基线，目录结构和名字都没动；
`configs/` `runs/` `reports/` `docs/` `tools/` 是我们自己加的。

---

## 拿到仓库先跑这三条

```powershell
python scripts/verify_issues.py                       # 8 条「注释和实现对不上」的地方，逐条打印
python scripts/smoke_test.py                          # 数据条数、模块能不能导入、接口通不通
python ml/train.py --all --out runs/baseline_repro    # 复现基线，结果落在 runs/ 里
```

第一条是答辩时最省事的证据：它会把每处问题按「在哪一行、注释怎么说、实际怎么做」打出来，
输出同时在 `runs/issue_check/report.json`。8 条的完整记录和改法在 `docs/06_注释不一致记录表.md`。

`reports/` 里是老师给的基线数字，我们没覆盖。自己重跑一律用 `--out` 指到 `runs/` 下面。

---

## 环境

系统自带的 python 3.13 里没有 numpy 和 sklearn，我是单独建了个 conda 环境，没动系统那个：

```powershell
conda create -n campus_rec python=3.11 -y
conda activate campus_rec
pip install numpy pandas scikit-learn fastapi "uvicorn[standard]" pytest
```

每次开工先 `conda activate campus_rec`。任务书要求能离线跑，所以默认走 mock 后端，不联网也能出结果。

---

## 目录约定

| 目录 | 放什么 | 提交 |
|---|---|---|
| `configs/` | 一个实验一份配置，seed 和超参直接写在里面 | 是 |
| `scripts/` | 数据生成、实验入口、压测、冒烟 | 是 |
| `runs/<exp_id>/` | `config.json` `metrics.json` `log.txt` 和曲线 | 是 |
| `reports/numbers.csv` | 报告里的数字 → 对应哪次实验 | 是 |
| `docs/` | 接口约定、模块图、数据说明书、注释不一致表 | 是 |

`runs/` 里的产物必须提交。报告里写了个数字，仓库里却找不到对应输出，这项就没分。

---

## 从零跑通

```powershell
python scripts/gen_data.py                 # 生成 D1~D4
python ml/train.py --all --out runs/baseline_repro
python app/main.py                         # 浏览器开 http://127.0.0.1:8000
```

四条页面能点通之后跑一次冒烟，把 `runs/smoke_<日期>/report.json` 留下，当作接口定下来的证据：

```powershell
python scripts/smoke_test.py
```

---

## 跑一个实验

```powershell
# 1. 复制一份配置改超参和 exp_id
copy configs\_template.json configs\lr_grid.json

# 2. 跑
python scripts/repro.py --config configs\lr_grid.json

# 3. 产物自动落到 runs\lr_grid_20261223\，跑完把数字补进 reports\numbers.csv
```

`repro.py` 干四件事：固定种子、把这次用的配置抄进 `runs/`、跑实验、写 `metrics.json` 和 `log.txt`。
实验函数在它顶上的 `EXPERIMENTS` 里注册，加自己的就行。

---

## 提交怎么写

```powershell
powershell -File tools\commit.ps1 -Type exp -Scope lr -Msg "L2 网格搜索 7 组" -Seed 42 -Out "runs/lr_grid_20261223"
```

这个脚本会先看 `out=` 指的目录在不在，再把信息拼好，省得写漏字段。格式是：

```
<type>(<scope>): <做了什么> | seed=<种子> | out=<产物目录>
例：exp(lr): L2 网格搜索 7 组 | seed=42 | out=runs/lr_grid_20261223
```

`type` 只用 `feat / fix / exp / perf / docs / test / chore` 七个。

仓库一开始是靠 `tools\init_repo.ps1` 建的，它顺手拉了 6 条工作分支、做了基线那次提交、把 `main` 设成主分支。

---

## 收工前看一眼

1. 这次改动对应的产物在 `runs/` 里吗。
2. 报告要是引用了数字，`reports/numbers.csv` 加行了吗。
3. 提交信息里 `out=` 那个路径真的存在吗。
4. 队友光看提交信息，能不能知道改了什么、为什么改。
