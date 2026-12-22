# 规范提交助手：自动拼出「类型 + 做了什么 + seed + 产物目录」，并检查产物是否真实存在
# 用法：
#   powershell -File tools\commit.ps1 -Type exp -Scope lr -Msg "L2 网格搜索 7 组" -Seed 42 -Out runs/lr_grid_20261223
#   powershell -File tools\commit.ps1 -Type fix -Scope llm -Msg "修正 #3 证据抽取 end 少 1" -Files app/audit/evidence.py
param(
    [Parameter(Mandatory = $true)][ValidateSet("feat", "fix", "exp", "perf", "docs", "test", "chore")][string]$Type,
    [Parameter(Mandatory = $true)][string]$Scope,
    [Parameter(Mandatory = $true)][string]$Msg,
    [int]$Seed = 42,
    [string]$Out = "",
    [string[]]$Files = @()
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

# 1. 产物目录必须真实存在（否则报告里的数字就找不到出处）
if ($Out -and -not (Test-Path -LiteralPath (Join-Path $root $Out))) {
    Write-Host "[中止] 产物目录不存在：$Out" -ForegroundColor Red
    Write-Host "       先把实验结果落到 runs/ 下，再提交" -ForegroundColor Red
    exit 1
}

# 2. 拼提交信息
$message = "$Type($Scope): $Msg"
if ($Seed) { $message += " | seed=$Seed" }
if ($Out) { $message += " | out=$Out" }

# 3. 暂存
if ($Files.Count -gt 0) {
    foreach ($f in $Files) { git add -- $f }
} else {
    git add -A
}
if ($Out) { git add -- $Out }

Write-Host "--- 本次将提交 ---" -ForegroundColor Cyan
git status --short
Write-Host "--- 提交信息 ---" -ForegroundColor Cyan
Write-Host $message
Write-Host ""

git commit -m $message
if ($LASTEXITCODE -ne 0) {
    Write-Host "[失败] 提交未成功（可能是没有暂存内容）" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[成功] 已提交。提醒：" -ForegroundColor Green
Write-Host "  1) 报告里若引用了本次数字，去 reports/numbers.csv 补一行（脚本/seed/输出/commit）"
Write-Host "  2) git log --oneline -5 自查信息与 diff 是否对得上"
