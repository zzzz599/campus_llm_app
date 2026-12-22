# 一次性初始化提交历史：把「基线 -> 逐条修正」还原成规范的 5 次提交
#
# 用法（在仓库根目录，PowerShell 里执行）：
#   git config --global user.name  "你的名字"     # 每人用自己账号，两人不能一样
#   git config --global user.email "你的邮箱"
#   powershell -ExecutionPolicy Bypass -File tools\first_commits.ps1
#
# 说明：只操作 Git，不改业务代码；跑完自动删除临时快照目录（不进提交）。

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$snapBase  = "tools\_baseline"
$snapFixed = "tools\_fixed"

$name = git config user.name
$mail = git config user.email
if (-not $name -or -not $mail) {
    Write-Host "[中止] 还没设置 Git 身份，先执行这两条：" -ForegroundColor Red
    Write-Host '  git config --global user.name  "你的名字"'
    Write-Host '  git config --global user.email "你的邮箱"'
    Write-Host "设置完成后重新运行本脚本。"
    exit 1
}
Write-Host ("[身份] {0} / {1}" -f $name, $mail)
if (-not (Test-Path $snapBase) -or -not (Test-Path $snapFixed)) {
    Write-Host "[中止] 缺少快照目录 tools\_baseline 或 tools\_fixed。" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path (Join-Path $root ".git"))) {
    git init | Out-Null
    git symbolic-ref HEAD refs/heads/main
    git config core.autocrlf false
    git config core.quotepath false
    Write-Host '[完成] git init -> main'
}
foreach ($b in @("feat/data", "exp/hparam", "feat/socialmf", "feat/llm", "perf/rec", "feat/ui")) {
    git show-ref --verify --quiet "refs/heads/$b" 2>$null
    if ($LASTEXITCODE -ne 0) { git branch $b | Out-Null }
}

function Commit([string]$msg) {
    git add -A
    git reset -q -- $snapBase $snapFixed
    git commit -q -m $msg
    if ($LASTEXITCODE -ne 0) { Write-Host "[失败] $msg" -ForegroundColor Red; exit 1 }
    Write-Host "  ok  $msg"
}

Write-Host "`n[1/5] 基线原样入库"
Copy-Item -Path "$snapBase\*" -Destination $root -Recurse -Force
Commit "feat(repo): 导入教师基线工程（原样）+ 实验脚手架 | seed=42"

Write-Host "[2/5] #1 推荐候选过滤"
Copy-Item -Path "$snapFixed\app\main.py" -Destination (Join-Path $root "app") -Force
Commit "fix(rec): 修正 #1 推荐候选过滤取反（只留未读）+ 空推荐热门兜底"

Write-Host "[3/5] #2 #3 #8 大模型审核模块"
Copy-Item -Path "$snapFixed\ml\llm_client.py" -Destination (Join-Path $root "ml") -Force
Copy-Item -Path "$snapFixed\app\static\index.html" -Destination (Join-Path $root "app\static") -Force
Commit "fix(llm): 修正 #2 证据抽取、#3 mock 配置、#8 结构化输出与重试降级"

Write-Host "[4/5] #4 社交正则方向"
Copy-Item -Path "$snapFixed\ml\recommend.py" -Destination (Join-Path $root "ml") -Force
Commit "fix(rec): 修正 #4 社交正则符号取反并按邻居数归一化"

Write-Host "[5/5] #6 D4 字段名"
Copy-Item -Path "$snapFixed\scripts\gen_data.py" -Destination (Join-Path $root "scripts") -Force
Copy-Item -Path "$snapFixed\data\context.csv" -Destination (Join-Path $root "data") -Force
Commit "fix(data): 修正 #6 D4 字段名 is_weekend -> is_evening | seed=20260101"

Remove-Item -Recurse -Force $snapBase, $snapFixed

Write-Host "`n完成，历史如下：" -ForegroundColor Green
git log --oneline
Write-Host "`n下一步要跑实验时：python scripts\gen_data.py 然后 python ml\train.py --all"
