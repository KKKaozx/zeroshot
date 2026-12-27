# 动手前检查：准备工作（本机，一个程序接一个）。停止：按 Ctrl+C。重新运行同一条命令就接着跑，做完的不会重做。
$root = Split-Path (Split-Path $PSScriptRoot); $vla = "$root\training_cache\vla_adapter_env\python.exe"; $lib = "$root\training_cache\libero_native_env_v1\Scripts\python.exe"; $out = "$root\reports\check_before_acting_20261227"
$mutex = New-Object System.Threading.Mutex($false, 'minivla_test_20261227')   # 和 MiniVLA 的窗口用同一把锁，两个不会同时跑
if (-not $mutex.WaitOne(0)) { Write-Host 'MiniVLA 还在跑，或者已经有一个窗口在跑了。等它结束再运行。'; exit 1 }
New-Item -ItemType Directory -Force "$out\done" | Out-Null; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$steps = @(
  @('01', '试跑 Qwen，只看格式', $lib, 'qwen.py check'), @('02', '核对 VLA-Adapter 的动作和以前存的一样', $vla, 'chunks_vla.py sentences --check --limit 200'),
  @('03', '改写 VLA-Adapter 的句子', $lib, 'qwen.py rewrite vla'), @('04', '改写 MiniVLA 的句子', $lib, 'qwen.py rewrite mini'),
  @('05', '翻译 1/4', $lib, 'qwen.py choose mini'), @('06', '翻译 2/4', $lib, 'qwen.py none mini'), @('07', '翻译 3/4', $lib, 'qwen.py choose vla'), @('08', '翻译 4/4', $lib, 'qwen.py none vla'),
  @('09', 'MiniVLA 测试的第一帧', $vla, 'frames.py test'), @('10', 'LIBERO-Goal 示范的第一帧', $vla, 'frames.py goal'), @('11', '六个场景示范的第一帧', $vla, 'frames.py mini'),
  @('12', 'VLA-Adapter 示范的特征', $vla, 'chunks_vla.py demos'), @('13', 'VLA-Adapter 改写后的动作（最久）', $vla, 'chunks_vla.py sentences'), @('14', 'MiniVLA 示范的特征', $vla, 'chunks_mini.py demos'), @('15', 'MiniVLA 改写后的动作', $vla, 'chunks_mini.py sentences'))
Push-Location $PSScriptRoot
try {
  foreach ($s in $steps) {
    $flag = "$out\done\$($s[0]).txt"; if (Test-Path $flag) { continue }
    Write-Host ("{0}  第 {1} 步，共 {2} 步：{3}" -f (Get-Date -Format 'MM-dd HH:mm'), $s[0], $steps.Count, $s[1])
    & $s[2] -X utf8 -B ($s[3] -split ' ') 2> "$out\$($s[0]).err" | Tee-Object -FilePath "$out\$($s[0]).log"
    if ($LASTEXITCODE -ne 0) { Write-Host "第 $($s[0]) 步停下了（代码 $LASTEXITCODE）。前面的进度都已保存。最后的错误信息：" -ForegroundColor Yellow; Get-Content "$out\$($s[0]).err" -Tail 5; exit 1 }
    Get-Date -Format 's' | Out-File $flag -Encoding utf8
  }
  Write-Host 'PREPARE_ALL_DONE'
} finally { Pop-Location; $mutex.ReleaseMutex() }
