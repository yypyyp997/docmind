# docmind 部署脚本（批次二十一，卡4）：把当前提交构建成带 git 短哈希 tag 的镜像并切换运行。
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File D:\docmind\scripts\deploy.ps1
# 流程：git 短哈希 -> docker build -> .env 写 API_IMAGE_TAG -> compose up -d api ->
#       部署历史落 logs\deploy_history.txt（rollback.ps1 的"回上一版"靠它）。
# 测试门禁在 CI：push 后 Actions 的 test+image 两个 job 全绿再部署最稳；
# 本地领先远端时脚本会提示。手动构建开发版（不经此脚本）：docker compose up -d --build api
$ErrorActionPreference = "Continue"
$repo = "D:\docmind"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $repo

$sha = (git rev-parse --short HEAD).Trim()
Write-Output "===== 部署 docmind-api:$sha ====="

$unpushed = @(git log --branches --not --remotes --oneline 2>$null)
if ($unpushed.Count -gt 0) {
    Write-Output ("注意: 本地有 {0} 个未推送提交——CI 尚未验证这些代码，建议先 push 看 Actions 全绿再部署" -f $unpushed.Count)
}

Write-Output "[1/4] 构建镜像 docmind-api:$sha ..."
docker build -t ("docmind-api:{0}" -f $sha) $repo
if ($LASTEXITCODE -ne 0) { Write-Output "构建失败，部署中止"; exit 1 }

Write-Output ("[2/4] .env 写入 API_IMAGE_TAG={0} ..." -f $sha)
$envPath = Join-Path $repo ".env"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$lines = [System.IO.File]::ReadAllLines($envPath)
$kept = @($lines | Where-Object { $_ -notmatch '^API_IMAGE_TAG=' })
[System.IO.File]::WriteAllLines($envPath, ($kept + ("API_IMAGE_TAG={0}" -f $sha)), $utf8NoBom)

Write-Output "[3/4] 重启 api 容器到新版本 ..."
docker compose up -d api
if ($LASTEXITCODE -ne 0) { Write-Output "compose up 失败"; exit 1 }

Write-Output "[4/4] 记录部署历史 + 清理悬空镜像 ..."
Add-Content -Path (Join-Path $repo "logs\deploy_history.txt") -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $sha) -Encoding UTF8
docker image prune -f | Out-Null

Write-Output ("部署完成，当前运行版本: " + $sha)
Write-Output "可用版本（rollback.ps1 可切回）:"
docker images docmind-api --format "  {{.Tag}}  {{.CreatedSince}}"
