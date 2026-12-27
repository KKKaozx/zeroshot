# MiniVLA 在六个 LIBERO-90 场景上的测试（本机，一个程序，一个环境）
# 用法：run_local.ps1 E N A B    停止：按 Ctrl+C。继续：重新运行同一条命令，已完成的回合自动跳过。
$parts = $args; if (-not $parts) { Write-Host '请写上要跑的部分，例如 E'; exit 1 }
$root = Split-Path (Split-Path $PSScriptRoot)
$out = Join-Path $root 'reports\formal_minivla_20261227'
$mutex = New-Object System.Threading.Mutex($false, 'minivla_test_20261227')
if (-not $mutex.WaitOne(0)) { Write-Host '已经有一个窗口在跑了，不要重复打开。'; exit 1 }
New-Item -ItemType Directory -Force $out | Out-Null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try {
    & "$root\training_cache\vla_adapter_env\python.exe" -X utf8 "$PSScriptRoot\run_test.py" --parts $parts --output $out 2> (Join-Path $out 'stderr.log') | Where-Object { $_ -match '回合|部分|DONE|已停止' }
    if ($LASTEXITCODE -notin 0, 130) { Write-Host "程序停下了（代码 $LASTEXITCODE）。进度已保存。最后的错误信息：" -ForegroundColor Yellow; Get-Content (Join-Path $out 'stderr.log') -Tail 5 }
} finally { $mutex.ReleaseMutex() }
