# 初始化仓库：依次完成 git 初始化、分支创建与提交模板配置
# 用法（在本目录下）：powershell -ExecutionPolicy Bypass -File tools\init_repo.ps1
# 说明：本脚本仅执行 git 初始化、分支创建与提交模板设置，不修改已有源码。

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

# 用户名与邮箱检查：两名成员须分别配置本人身份，不得共用
$name = git config user.name
$mail = git config user.email
if (-not $name) {
    Write-Host "[待设置] 本机尚未配置 git 身份，请执行：" -ForegroundColor Red
    Write-Host "  git config --global user.name  `"<姓名>`""
    Write-Host "  git config --global user.email `"<邮箱>`""
} else {
    Write-Host "[身份] $name <$mail>；另一台机器须配置另一名成员的身份。" -ForegroundColor Cyan
}

# 首次提交（基线 + 脚手架）
git add -A
git status --short | Select-Object -First 20
Write-Host ""
Write-Host "确认无误后执行第一次提交：" -ForegroundColor Cyan
Write-Host '  git commit -m "feat(repo): 导入教师基线工程 + 实验脚手架 | seed=42"'
Write-Host '然后关联远端：git remote add origin <仓库地址>; git push -u origin main'
