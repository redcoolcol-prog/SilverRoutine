# SilverRoutine v1.0.0 独立 EXE 一键构建脚本（目录模式：dist\SilverRoutine\SilverRoutine.exe）
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $PyInstaller = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"

    if (-not (Test-Path $Py)) {
        throw "未找到虚拟环境 Python：$Py"
    }
    if (-not (Test-Path $PyInstaller)) {
        Write-Host "[SilverRoutine] 正在安装 PyInstaller 到 .venv ..." -ForegroundColor Yellow
        uv pip install --python $Py "pyinstaller>=6.10,<7"
    }

    if ($Clean) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue build, dist
    }

    Write-Host "[SilverRoutine] 开始构建独立目录包（dist\SilverRoutine\SilverRoutine.exe）..." -ForegroundColor Cyan
    & $PyInstaller --clean --noconfirm svhp.spec

    $OutDir = Join-Path $RepoRoot "dist\SilverRoutine"
    $ExePath = Join-Path $OutDir "SilverRoutine.exe"
    if (-not (Test-Path $ExePath)) {
        throw "构建结束但未找到输出文件：$ExePath"
    }

    $SizeMB = [math]::Round(((Get-ChildItem -Recurse -File $OutDir | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
    Write-Host "[SilverRoutine] 构建完成：$ExePath（目录总大小约 ${SizeMB} MB）" -ForegroundColor Green

    # 内置合规与隐私净度自检
    Write-Host "[SilverRoutine] 正在执行产物合规与净度自检..." -ForegroundColor Cyan
    $AllItems = Get-ChildItem -Recurse -Force $OutDir
    $Violations = [System.Collections.Generic.List[string]]::new()
    $ForbiddenTopOrInternal = @("data", "tests", "site")

    foreach ($item in $AllItems) {
        $rel = $item.FullName.Substring($OutDir.Length).TrimStart('\')
        $relLower = $rel.ToLowerInvariant()
        $nameLower = $item.Name.ToLowerInvariant()

        if ($nameLower -eq ".tmp" -or $nameLower -like "*gucia-library*" -or $nameLower -like "*qtwebengine*") {
            $Violations.Add("禁止条目/组件：$rel")
        }
        foreach ($bad in $ForbiddenTopOrInternal) {
            if ($relLower -eq $bad -or $relLower -eq "_internal\$bad" -or $relLower -like "*\svhp\$bad") {
                $Violations.Add("禁止目录泄露 [$bad]：$rel")
            }
        }
        if (-not $item.PSIsContainer -and ($item.Extension -ieq ".png" -or $item.Extension -ieq ".jpg" -or $item.Extension -ieq ".jpeg")) {
            $Violations.Add("禁止截图/位图残留：$rel")
        }
    }

    if ($Violations.Count -gt 0) {
        $detail = ($Violations | Select-Object -First 20) -join "`n  - "
        throw "产物合规与净度自检未通过（共 $($Violations.Count) 项）：`n  - $detail"
    }

    Write-Host "[SilverRoutine] 合规与净度自检通过：无 .tmp / data / Gucia-Library / tests / site / QtWebEngine / .png / .jpg 残留。" -ForegroundColor Green
    Write-Host "[SilverRoutine] 提示：已启用 UAC 自动提权（uac_admin=True），双击即可运行；配置保存于同级 data\launcher_prefs.json。" -ForegroundColor Gray
}
finally {
    Pop-Location
}
