# docmind 回滚脚本（批次二十一，卡4）：把 api 切回某个已构建版本——镜像已在盘上，
# 秒级完成，不重新构建。
# 用法：
#   回上一版 = powershell -NoProfile -ExecutionPolicy Bypass -File D:\docmind\scripts\rollback.ps1
#   指定版本 = powershell -NoProfile -ExecutionPolicy Bypass -File D:\docmind\scripts\rollback.ps1 -Target <git短哈希>
# "上一版"取自部署历史 logs\deploy_history.txt 的倒数第二行（每行 = 时间 + 短哈希）。
param([string]$Target = "")
$ErrorActionPreference = "Continue"
$repo = "D:\docmind"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $repo
$histFile = Join-Path $repo "logs\deploy_history.txt"

if (-not $Target) {
    if (-not (Test-Path $histFile)) {
        Write-Output "没有部署历史。请用 -Target <git短哈希> 指定要回滚到的版本"; exit 1
    }
    $lines = @(Get-Content $histFile | Where-Object { $_.Trim() })
    if ($lines.Count -lt 2) {
        Write-Output "部署历史不足两版，无从回退。请用 -Target <git短哈希> 指定"; exit 1
    }
    $Target = ($lines[$lines.Count - 2] -split '\s+')[-1]
    Write-Output "回滚目标（历史上一版）: $Target"
}

# 回滚的前提是本地已有这个版本的镜像（快就快在这里）——没有就明说，不悄悄重建
docker image inspect ("docmind-api:{0}" -f $Target) *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Output ("本地没有镜像 docmind-api:{0}——回滚不重新构建；如需重建：checkout 该提交后跑 deploy.ps1" -f $Target)
    exit 1
}

$envPath = Join-Path $repo ".env"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$lines = [System.IO.File]::ReadAllLines($envPath)
$kept = @($lines | Where-Object { $_ -notmatch '^API_IMAGE_TAG=' })
[System.IO.File]::WriteAllLines($envPath, ($kept + ("API_IMAGE_TAG={0}" -f $Target)), $utf8NoBom)

Write-Output ("切回 docmind-api:{0} 并重启 ..." -f $Target)
docker compose up -d api
if ($LASTEXITCODE -ne 0) { Write-Output "compose up 失败"; exit 1 }
Add-Content -Path $histFile -Value ("{0} {1} (rollback)" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Target) -Encoding UTF8
Write-Output ("已回滚: 当前运行版本 = " + $Target)
