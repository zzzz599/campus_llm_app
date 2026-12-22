# 初始化仓库：一次跑完，别手敲
# 用法（在本目录下）：powershell -ExecutionPolicy Bypass -File tools\init_repo.ps1
# 说明：本脚本只做 git 初始化、建分支、设提交规范，不会动你的代码。

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

if (Test-Path (Join-Path $root ".git")) {
    Write-Host "[跳过] 已经是 git 仓库：$root" -ForegroundColor Yellow
} else {
    git init | Out-Null
    git symbolic-ref HEAD refs/heads/main
    Write-Host "[完成] git init，主分支 main" -ForegroundColor Green
}

# 分支（对应 14 天计划）
$branches = @(
    "feat/data",
    "exp/hparam",
    "feat/socialmf",
    "feat/llm",
    "perf/rec",
    "feat/ui"
)
foreach ($b in $branches) {
    git show-ref --verify --quiet "refs/heads/$b"
    if ($LASTEXITCODE -ne 0) {
        git branch $b
        Write-Host "[分支] 已创建 $b"
    }
}

# 本地提交规范模板（可选，git 2.9+）
$msgFile = Join-Path $root ".gitmessage"
@"
<type>(<scope>): <做了什么> | seed=<种子> | out=<产物目录>

# type: feat / fix / exp / perf / docs / test / chore
# 例：exp(lr): L2 网格搜索 7 组 | seed=42 | out=runs/lr_grid_20261223
# 要求：信息与本次 diff 对得上；out= 路径必须真实存在
"@ | Set-Content -LiteralPath $msgFile -Encoding UTF8
git config commit.template $msgFile

# 用户名/邮箱自查（两人账号要分别设置，别用同一个）
$name = git config user.name
$mail = git config user.email
if (-not $name) {
    Write-Host "[待设置] 本机还没配置 git 身份，请执行：" -ForegroundColor Red
    Write-Host "  git config --global user.name  `"你的名字`""
    Write-Host "  git config --global user.email `"你的邮箱`""
} else {
    Write-Host "[身份] $name <$mail> —— 队友那台机器必须换成他自己的，否则提交历史看起来是一个人" -ForegroundColor Cyan
}

# 首次提交（基线 + 脚手架）
git add -A
git status --short | Select-Object -First 20
Write-Host ""
Write-Host "确认无误后执行第一次提交：" -ForegroundColor Cyan
Write-Host '  git commit -m "feat(repo): 导入教师基线工程 + 实验脚手架 | seed=42"'
Write-Host '然后关联远端：git remote add origin <仓库地址>; git push -u origin main'
