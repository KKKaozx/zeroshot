# 名词检验：VLA-Adapter × 165 句 × 10 个场景，共 1,650 个回合（本机，一个程序，一个环境）
# 停止：按 Ctrl+C。继续：重新运行同一条命令，已完成的回合自动跳过。
$root = Split-Path (Split-Path $PSScriptRoot)
$out = Join-Path $root 'reports\formal_vla_noun_20261226'
$mutex = New-Object System.Threading.Mutex($false, 'vla_noun_formal_20261226')
if (-not $mutex.WaitOne(0)) { Write-Host '已经有一个窗口在跑了，不要重复打开。'; exit 1 }
New-Item -ItemType Directory -Force $out | Out-Null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try {
    & "$root\training_cache\vla_adapter_env\python.exe" -X utf8 "$PSScriptRoot\run_noun.py" 2> (Join-Path $out 'stderr.log')
    if ($LASTEXITCODE -notin 0, 130) { Write-Host "程序停下了（代码 $LASTEXITCODE）。进度已保存。最后的错误信息：" -ForegroundColor Yellow; Get-Content (Join-Path $out 'stderr.log') -Tail 5 }
} finally { $mutex.ReleaseMutex() }
