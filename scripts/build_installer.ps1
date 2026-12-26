# SilverRoutine Windows 发行三件套一键构建脚本：
#   1. dist\SilverRoutine-Setup-<version>.exe（Inno Setup 安装向导，外层 UAC 提权）
#   2. dist\SilverRoutine-Portable-<version>.zip（绿色免安装便携压缩包）
#   3. dist\SHA256SUMS.txt（官方校验文件）
param(
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if ($Rebuild) {
        Write-Host "[SilverRoutine] 正在先执行 PyInstaller 干净构建..." -ForegroundColor Cyan
        & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_exe.ps1") -Clean
        if ($LASTEXITCODE -ne 0) {
            throw "build_exe.ps1 构建失败（退出码 $LASTEXITCODE）"
        }
    }

    $DistDir = Join-Path $RepoRoot "dist\SilverRoutine"
    $ExePath = Join-Path $DistDir "SilverRoutine.exe"
    $InternalDir = Join-Path $DistDir "_internal"
    if (-not (Test-Path $ExePath) -or -not (Test-Path $InternalDir)) {
        throw "未找到 PyInstaller 产物（$ExePath 或 $InternalDir），请先运行 scripts\build_exe.ps1 -Clean 或附加 -Rebuild。"
    }

    # 读取统一版本号（src/svhp/__init__.py）
    $InitFile = Join-Path $RepoRoot "src\svhp\__init__.py"
    $VersionMatch = Select-String -Path $InitFile -Pattern '__version__\s*=\s*"([^"]+)"' | Select-Object -First 1
    if (-not $VersionMatch) {
        throw "未能从 $InitFile 解析 __version__"
    }
    $Version = $VersionMatch.Matches[0].Groups[1].Value

    # 定位 Inno Setup 6 编译器 ISCC.exe
    $IsccCandidates = @(
        (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    $Iscc = $IsccCandidates | Select-Object -First 1
    if (-not $Iscc) {
        throw "未找到 Inno Setup 6 编译器 ISCC.exe。可通过 winget install --id JRSoftware.InnoSetup 安装后重试。"
    }

    # 编译前核验 _internal 净度（installer.iss 显式仅打包 SilverRoutine.exe 与 _internal，绝不含同级 data/）
    Write-Host "[SilverRoutine] 正在核验 _internal 待打包目录净度..." -ForegroundColor Cyan
    $BadItems = Get-ChildItem -Recurse -Force $InternalDir | Where-Object {
        $n = $_.Name.ToLowerInvariant()
        ($n -eq ".tmp") -or
        ($n -like "*gucia-library*") -or
        ($n -like "*qtwebengine*") -or
        (-not $_.PSIsContainer -and ($_.Extension -ieq ".png" -or $_.Extension -ieq ".jpg" -or $_.Extension -ieq ".jpeg"))
    }
    if ($BadItems) {
        $sample = ($BadItems | Select-Object -First 10 | ForEach-Object { $_.FullName }) -join "`n  - "
        throw "_internal 净度核验未通过：`n  - $sample"
    }

    # 确保 installer.iss 为 UTF-8 with BOM，防止中文向导在 GBK 环境下乱码
    $IssPath = Join-Path $PSScriptRoot "installer.iss"
    $IssText = [System.IO.File]::ReadAllText($IssPath, [System.Text.Encoding]::UTF8)
    [System.IO.File]::WriteAllText($IssPath, $IssText, (New-Object System.Text.UTF8Encoding($true)))

    Write-Host "[SilverRoutine] 正在使用 Inno Setup 编译安装程序（版本 v$Version）..." -ForegroundColor Cyan
    & $Iscc "/DAppVersion=$Version" $IssPath
    if ($LASTEXITCODE -ne 0) {
        throw "ISCC 编译失败（退出码 $LASTEXITCODE）"
    }

    $SetupExe = Join-Path $RepoRoot "dist\SilverRoutine-Setup-$Version.exe"
    if (-not (Test-Path $SetupExe)) {
        throw "编译结束但未找到安装包：$SetupExe"
    }

    # 将外层引导器 manifest 从 asInvoker 等长升级为 requireAdministrator（双击直接弹 UAC，避免自定义 %TEMP% 权限拒绝 Error 5）
    $Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $Py)) {
        throw "未找到虚拟环境 Python：$Py"
    }
    Write-Host "[SilverRoutine] 正在将安装引导器 manifest 升级为 requireAdministrator（等长原位更新）..." -ForegroundColor Cyan
    $PatchScript = @'
import sys
from pathlib import Path

p = Path(sys.argv[1])
data = bytearray(p.read_bytes())
old = b'level="asInvoker"            uiAccess="false"'
new = b'level="requireAdministrator" uiAccess="false"'
assert len(old) == len(new), (len(old), len(new))
idx = data.find(old)
if idx == -1:
    if new in data:
        print("Manifest 已为 requireAdministrator，跳过替换")
    else:
        raise RuntimeError("未找到可替换的 Inno Setup 引导器 manifest 占位槽")
else:
    assert data.count(old) == 1, f"预期唯一匹配，实际匹配 {data.count(old)} 处"
    data[idx : idx + len(old)] = new
    p.write_bytes(data)
    verify = p.read_bytes()
    assert new in verify and old not in verify
    print(f"已原位更新外层引导器 manifest 为 requireAdministrator（offset={idx}, 文件总长不变）")
'@
    $PatchScript | & $Py -X utf8 - $SetupExe
    if ($LASTEXITCODE -ne 0) {
        throw "外层引导器 manifest 升级失败（退出码 $LASTEXITCODE）"
    }

    $SetupSizeMB = [math]::Round(((Get-Item $SetupExe).Length / 1MB), 2)
    $SetupHash = (Get-FileHash -Algorithm SHA256 $SetupExe).Hash.ToLowerInvariant()
    Write-Host "[SilverRoutine] 安装包构建完成：$SetupExe（约 ${SetupSizeMB} MB，双击默认 UAC 管理员提权）" -ForegroundColor Green

    # 顺手构建纯净绿色便携包 dist\SilverRoutine-Portable-<version>.zip（仅收录 SilverRoutine.exe 与 _internal）
    $PortableZip = Join-Path $RepoRoot "dist\SilverRoutine-Portable-$Version.zip"
    if (Test-Path $PortableZip) {
        Remove-Item -Force $PortableZip
    }
    Write-Host "[SilverRoutine] 正在生成纯净绿色便携包：$PortableZip ..." -ForegroundColor Cyan
    $ZipScript = @'
import sys
import zipfile
from pathlib import Path

dist_dir = Path(sys.argv[1]).resolve()
out_zip = Path(sys.argv[2]).resolve()
exe_file = dist_dir / "SilverRoutine.exe"
internal_dir = dist_dir / "_internal"

files: list[tuple[Path, str]] = [(exe_file, "SilverRoutine/SilverRoutine.exe")]
for p in sorted(internal_dir.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(dist_dir).as_posix()
    low = rel.lower()
    if (
        "/.tmp/" in f"/{low}/"
        or "gucia-library" in low
        or "qtwebengine" in low
        or p.suffix.lower() in (".png", ".jpg", ".jpeg")
    ):
        raise RuntimeError(f"便携包净度检查未通过：{rel}")
    files.append((p, f"SilverRoutine/{rel}"))

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for src, arcname in files:
        zf.write(src, arcname)

print(f"便携包已写入 {len(files)} 个文件：{out_zip.name}")
'@
    $ZipScript | & $Py -X utf8 - $DistDir $PortableZip
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PortableZip)) {
        throw "绿色便携包生成失败（退出码 $LASTEXITCODE）"
    }

    $ZipSizeMB = [math]::Round(((Get-Item $PortableZip).Length / 1MB), 2)
    $ZipHash = (Get-FileHash -Algorithm SHA256 $PortableZip).Hash.ToLowerInvariant()
    Write-Host "[SilverRoutine] 便携包构建完成：$PortableZip（约 ${ZipSizeMB} MB）" -ForegroundColor Green

    # 生成标准 SHA256SUMS.txt（UTF-8 无 BOM，两空格分隔兼容 sha256sum -c）
    $SumsPath = Join-Path $RepoRoot "dist\SHA256SUMS.txt"
    $SumsLines = @(
        "$SetupHash  $(Split-Path -Leaf $SetupExe)",
        "$ZipHash  $(Split-Path -Leaf $PortableZip)"
    ) -join "`n"
    [System.IO.File]::WriteAllText($SumsPath, "$SumsLines`n", (New-Object System.Text.UTF8Encoding($false)))

    Write-Host "[SilverRoutine] 发行三件套全部就绪：" -ForegroundColor Green
    Write-Host "  1. $(Split-Path -Leaf $SetupExe)  (${SetupSizeMB} MB)  SHA256=$SetupHash" -ForegroundColor Gray
    Write-Host "  2. $(Split-Path -Leaf $PortableZip)  (${ZipSizeMB} MB)  SHA256=$ZipHash" -ForegroundColor Gray
    Write-Host "  3. $(Split-Path -Leaf $SumsPath)" -ForegroundColor Gray
}
finally {
    Pop-Location
}
