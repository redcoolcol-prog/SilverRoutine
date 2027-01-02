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
    $CoreVerMatch = [regex]::Match($Version, '^\s*[vV]?(\d+\.\d+\.\d+)')
    $FileVersion = if ($CoreVerMatch.Success) { "$($CoreVerMatch.Groups[1].Value).0" } else { "$Version.0" }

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
    & $Iscc "/DAppVersion=$Version" "/DAppFileVersion=$FileVersion" $IssPath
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

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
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

    # 额外构建 <1MB 纯代码轻量补丁包 dist\SilverRoutine-Patch-<version>.zip（仅含 svhp/**/*.py 与 patch_meta.json）
    $PatchZip = Join-Path $RepoRoot "dist\SilverRoutine-Patch-$Version.zip"
    if (Test-Path $PatchZip) {
        Remove-Item -Force $PatchZip
    }
    Write-Host "[SilverRoutine] 正在生成轻量纯代码补丁包：$PatchZip ..." -ForegroundColor Cyan
    $PatchZipScript = @'
import json
import sys
import zipfile
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
internal_dir = Path(sys.argv[2]).resolve()
out_zip = Path(sys.argv[3]).resolve()
version = sys.argv[4]
sys.path.insert(0, str(repo_root / "src"))

from svhp.updater import compute_runtime_hash

meta_file = internal_dir / "runtime_meta.json"
if meta_file.is_file():
    rh = str(json.loads(meta_file.read_text(encoding="utf-8")).get("runtime_hash") or "").strip().lower()
else:
    rh = compute_runtime_hash(repo_root / "uv.lock", repo_root / "svhp.spec")
    meta_file.write_text(
        json.dumps({"runtime_hash": rh, "base_version": version}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

src_svhp = repo_root / "src" / "svhp"
py_files = sorted(p for p in src_svhp.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
if not py_files:
    raise RuntimeError("未找到可打包的 src/svhp Python 源码")

patch_meta = {
    "schema_version": 1,
    "version": version,
    "runtime_hash": rh,
}

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    zf.writestr("patch_meta.json", json.dumps(patch_meta, ensure_ascii=False, indent=2) + "\n")
    for p in py_files:
        arc = f"svhp/{p.relative_to(src_svhp).as_posix()}"
        zf.write(p, arc)

print(rh)
'@
    $RuntimeHash = ($PatchZipScript | & $Py -X utf8 - $RepoRoot $InternalDir $PatchZip $Version | Select-Object -Last 1).Trim()
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PatchZip) -or -not $RuntimeHash) {
        throw "轻量纯代码补丁包生成失败（退出码 $LASTEXITCODE）"
    }
    $PatchSizeKB = [math]::Round(((Get-Item $PatchZip).Length / 1KB), 1)
    $PatchHash = (Get-FileHash -Algorithm SHA256 $PatchZip).Hash.ToLowerInvariant()
    Write-Host "[SilverRoutine] 轻量补丁包构建完成：$PatchZip（约 ${PatchSizeKB} KB，runtime_hash=$RuntimeHash）" -ForegroundColor Green

    # 生成标准 SHA256SUMS.txt（UTF-8 无 BOM，两空格分隔兼容 sha256sum -c）
    $SumsPath = Join-Path $RepoRoot "dist\SHA256SUMS.txt"
    $SetupLeaf = Split-Path -Leaf $SetupExe
    $ZipLeaf = Split-Path -Leaf $PortableZip
    $PatchLeaf = Split-Path -Leaf $PatchZip
    $SumsLines = @(
        "$SetupHash  $SetupLeaf",
        "$ZipHash  $ZipLeaf",
        "$PatchHash  $PatchLeaf"
    ) -join "`n"
    [System.IO.File]::WriteAllText($SumsPath, "$SumsLines`n", (New-Object System.Text.UTF8Encoding($false)))

    # 同步生成机器可读的 update-manifest.json（含真实文件大小、SHA-256 与 runtime_hash）
    $ManifestPath = Join-Path $RepoRoot "dist\update-manifest.json"
    $SetupBytes = (Get-Item $SetupExe).Length
    $ZipBytes = (Get-Item $PortableZip).Length
    $PatchBytes = (Get-Item $PatchZip).Length
    $RepoSlug = "redcoolcol-prog/SilverRoutine"
    $TagName = "v$Version"
    $DlBase = "https://github.com/$RepoSlug/releases/download/$TagName"
    $MinRecVer = ""
    $SiteVerPath = Join-Path $RepoRoot "site\version.json"
    if (Test-Path $SiteVerPath) {
        try {
            $SiteJson = Get-Content -Raw -Encoding UTF8 $SiteVerPath | ConvertFrom-Json
            if ($SiteJson.min_recommended_version) {
                $MinRecVer = [string]$SiteJson.min_recommended_version
            }
        } catch {}
    }
    $ManifestObj = [ordered]@{
        schema_version          = 1
        name                    = "SilverRoutine"
        version                 = $Version
        tag                     = $TagName
        runtime_hash            = $RuntimeHash
        min_recommended_version = $MinRecVer
        repository              = "https://github.com/$RepoSlug"
        release_url    = "https://github.com/$RepoSlug/releases/tag/$TagName"
        sha256sums_url = "$DlBase/SHA256SUMS.txt"
        mirrors        = @()
        assets         = @(
            [ordered]@{
                kind        = "setup"
                name        = $SetupLeaf
                url         = "$DlBase/$SetupLeaf"
                size        = $SetupBytes
                sha256      = $SetupHash
                recommended = $true
            },
            [ordered]@{
                kind        = "portable"
                name        = $ZipLeaf
                url         = "$DlBase/$ZipLeaf"
                size        = $ZipBytes
                sha256      = $ZipHash
                recommended = $false
            },
            [ordered]@{
                kind        = "patch"
                name        = $PatchLeaf
                url         = "$DlBase/$PatchLeaf"
                size        = $PatchBytes
                sha256      = $PatchHash
                recommended = $false
            }
        )
    }
    $ManifestJson = (($ManifestObj | ConvertTo-Json -Depth 6) -replace "`r`n", "`n") + "`n"
    [System.IO.File]::WriteAllText($ManifestPath, $ManifestJson, (New-Object System.Text.UTF8Encoding($false)))

    Write-Host "[SilverRoutine] 发行产物全部就绪：" -ForegroundColor Green
    Write-Host "  1. $SetupLeaf  (${SetupSizeMB} MB)  SHA256=$SetupHash" -ForegroundColor Gray
    Write-Host "  2. $ZipLeaf  (${ZipSizeMB} MB)  SHA256=$ZipHash" -ForegroundColor Gray
    Write-Host "  3. $PatchLeaf  (${PatchSizeKB} KB)  SHA256=$PatchHash" -ForegroundColor Gray
    Write-Host "  4. $(Split-Path -Leaf $SumsPath)" -ForegroundColor Gray
    Write-Host "  5. $(Split-Path -Leaf $ManifestPath)  (runtime_hash=$RuntimeHash)" -ForegroundColor Gray
}
finally {
    Pop-Location
}
