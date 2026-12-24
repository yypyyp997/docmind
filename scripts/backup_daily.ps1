# docmind 备份自动化包装（批次二十一，卡3）：由 Windows 任务计划每日调用。
# 职责链：调用 backup_db.py（内置"落盘即恢复"逐表对账，ADR-011 体系）→
# 结果写日志与状态标记 → 失败时弹 Windows 系统原生通知（零外部依赖）。
# 状态标记 logs\backup_last_status.txt 供人工/巡检一眼判断最近一次结果；
# 详细输出全部落在 logs\backup_daily.log。
# 手动立即备份也走它：powershell -NoProfile -ExecutionPolicy Bypass -File D:\docmind\scripts\backup_daily.ps1

$ErrorActionPreference = "Continue"
$repo       = "D:\docmind"
$py         = Join-Path $repo ".venv\Scripts\python.exe"
$logDir     = Join-Path $repo "logs"
$logFile    = Join-Path $logDir "backup_daily.log"
$statusFile = Join-Path $logDir "backup_last_status.txt"
$stamp      = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$stampShort = Get-Date -Format "yyyyMMdd_HHmmss"

# 输出编码统一 UTF-8：python 子进程按 UTF-8 输出、PowerShell 按 UTF-8 解码——
# 否则 backup_db.py 的中文输出进日志会是乱码（实测教训）
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

function Write-Log([string]$msg) {
    ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) |
        Add-Content -Path $logFile -Encoding UTF8
}

function Show-Toast([string]$title, [string]$body) {
    # Windows 原生系统通知（Win10/11 自带，无需任何模块）；失败不影响备份主流程
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        $xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
            [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
        $texts = $xml.GetElementsByTagName("text")
        $texts.Item(0).AppendChild($xml.CreateTextNode($title)) | Out-Null
        $texts.Item(1).AppendChild($xml.CreateTextNode($body)) | Out-Null
        $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
        $appId = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
    } catch {
        Write-Log ("系统通知弹窗失败（不影响备份结果）: " + $_.Exception.Message)
    }
}

Write-Log "===== 每日备份开始 ====="
Write-Log "调用 backup_db.py（pg_dump 容器内执行 + manifest 清单 + 自动恢复对账）..."
# 逐行管道 + Add-Content 统一 UTF-8 写日志：PS5.1 的 *>> 重定向默认写 UTF-16LE，
# 会与 Write-Log 的 UTF-8 行混成双编码文件（实测教训）
& $py (Join-Path $repo "scripts\backup_db.py") 2>&1 | ForEach-Object { "$_" } |
    Add-Content -Path $logFile -Encoding UTF8
$code = $LASTEXITCODE

if ($code -eq 0) {
    Write-Log "备份成功（含自动恢复对账）"
    Set-Content -Path $statusFile -Value ("ok {0}" -f $stamp) -Encoding UTF8
} else {
    Write-Log ("备份失败 exit={0}" -f $code)
    Set-Content -Path $statusFile -Value ("fail {0} exit={1}" -f $stamp, $code) -Encoding UTF8
    Show-Toast "docmind 备份失败" ("退出码 $code，详情见 logs\backup_daily.log（$stampShort）")
    exit $code
}
