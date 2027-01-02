from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from svhp.config import GITHUB_RELEASES_URL, GITHUB_REPO, GITHUB_REPO_URL
from svhp.updater import (
    DEFAULT_TIMEOUT_S,
    check_for_updates,
    format_version_tag,
    is_newer_version,
    normalize_version_tag,
)


class _FakeResponse:
    def __init__(self, body: bytes = b"", *, url: str = "", status: int = 200) -> None:
        self._body = body
        self._url = url
        self.status = status

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_github_repo_constants():
    assert GITHUB_REPO == "redcoolcol-prog/SilverRoutine"
    assert GITHUB_REPO_URL == "https://github.com/redcoolcol-prog/SilverRoutine"
    assert GITHUB_RELEASES_URL == "https://github.com/redcoolcol-prog/SilverRoutine/releases"


@pytest.mark.parametrize(
    ("latest", "current", "expected"),
    [
        ("1.0.1", "1.0.0", True),
        ("v1.0.1", "1.0.0", True),
        ("V1.2.0", "v1.1.9", True),
        ("1.0.0", "1.0.0", False),
        ("v1.0.0", "1.0.0", False),
        ("1.0", "1.0.0", False),
        ("0.9.9", "1.0.0", False),
        # 预发布后缀比较：1.0.0a1 < 1.0.0 < 1.0.1
        ("1.0.0", "1.0.0a1", True),
        ("1.0.0a1", "1.0.0", False),
        ("1.0.0b1", "1.0.0a2", True),
        ("1.0.0a10", "1.0.0a2", True),
        ("1.0.0-rc.1", "1.0.0-beta.2", True),
        ("1.0.0", "1.0.0-rc.1", True),
        ("1.0.1-alpha.1", "1.0.0", True),
        # 忽略构建元数据
        ("1.0.0+build.2", "1.0.0+build.1", False),
        # 非法字符串安全返回 False
        ("", "1.0.0", False),
        ("not-a-version", "1.0.0", False),
        ("1.0.1", "bad", False),
    ],
)
def test_is_newer_version_semver(latest: str, current: str, expected: bool):
    assert is_newer_version(latest, current) is expected


def test_version_tag_helpers():
    assert normalize_version_tag("v1.0.2") == "1.0.2"
    assert normalize_version_tag(" 1.0.2 ") == "1.0.2"
    assert format_version_tag("1.0.2") == "v1.0.2"
    assert format_version_tag("v1.0.2") == "v1.0.2"
    assert format_version_tag("") == ""


def test_check_for_updates_api_success_and_headers():
    seen: list[tuple[str, dict[str, str], float]] = []

    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        seen.append((req.full_url, dict(req.header_items()), timeout))
        payload = {
            "tag_name": "v1.1.0",
            "html_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.1.0",
            "body": "## 更新亮点\n- 新增自动更新提示\n- 优化日常稳定性\n" + ("细节" * 120),
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"), url=req.full_url)

    res = check_for_updates("1.0.0", opener=fake_opener)
    assert res.ok is True
    assert res.has_update is True
    assert res.latest_version == "v1.1.0"
    assert res.source == "api"
    assert res.release_url == "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.1.0"
    assert res.summary.endswith("…")
    assert len(res.summary) <= 180

    assert len(seen) == 1
    url, headers, timeout = seen[0]
    assert url == "https://api.github.com/repos/redcoolcol-prog/SilverRoutine/releases/latest"
    assert timeout == DEFAULT_TIMEOUT_S
    # 严格仅带 User-Agent，不上传设备/用户信息
    assert {k.lower(): v for k, v in headers.items()} == {"user-agent": "SilverRoutine/1.0.0"}


def test_check_for_updates_api_403_falls_back_to_web_redirect():
    calls: list[str] = []

    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        calls.append(req.full_url)
        if "api.github.com" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url, 403, "rate limit exceeded", hdrs=None, fp=io.BytesIO(b"rate limit")
            )
        return _FakeResponse(
            b"<html>ok</html>",
            url="https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.2",
        )

    res = check_for_updates("1.0.0", opener=fake_opener)
    assert res.ok is True
    assert res.source == "web"
    assert res.has_update is True
    assert res.latest_version == "v1.0.2"
    assert res.release_url == "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.2"
    assert calls == [
        "https://api.github.com/repos/redcoolcol-prog/SilverRoutine/releases/latest",
        "https://github.com/redcoolcol-prog/SilverRoutine/releases/latest",
    ]


def test_check_for_updates_already_latest_via_web_fallback():
    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        if "api.github.com" in req.full_url:
            raise urllib.error.URLError("api unreachable")
        return _FakeResponse(
            b"",
            url="https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.0",
        )

    res = check_for_updates("1.0.0", opener=fake_opener)
    assert res.ok is True
    assert res.source == "web"
    assert res.has_update is False
    assert res.latest_version == "v1.0.0"


def test_check_for_updates_no_release_yet():
    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        if "api.github.com" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"{}"))
        return _FakeResponse(
            b"",
            url="https://github.com/redcoolcol-prog/SilverRoutine/releases",
        )

    res = check_for_updates("1.0.0", opener=fake_opener)
    assert res.ok is True
    assert res.has_update is False
    assert res.latest_version == ""
    assert res.release_url == GITHUB_RELEASES_URL


def test_check_for_updates_offline_or_timeout_is_silent_failure():
    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        raise TimeoutError("timed out")

    res = check_for_updates("1.0.0", opener=fake_opener)
    assert res.ok is False
    assert res.has_update is False
    assert res.error
    assert res.release_url == GITHUB_RELEASES_URL


def test_check_for_updates_mirror_json_fallback_and_url_guard():
    calls: list[str] = []

    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        calls.append(req.full_url)
        if "github.com" in req.full_url:
            raise urllib.error.URLError("github unreachable in mainland")
        payload = {
            "version": "1.0.3",
            "tag": "v1.0.3",
            # 故意放入非法域名，验证强制回退官方 GitHub Releases 链接
            "release_url": "https://evil.example.com/fake.exe",
            "summary": "稳定版热修复",
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"), url=req.full_url)

    res = check_for_updates(
        "1.0.2",
        opener=fake_opener,
        mirror_urls=("https://cdn.jsdelivr.net/gh/redcoolcol-prog/SilverRoutine@main/site/version.json",),
    )
    assert res.ok is True
    assert res.source == "mirror"
    assert res.has_update is True
    assert res.latest_version == "v1.0.3"
    assert res.release_url == "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.3"
    assert res.summary == "稳定版热修复"
    assert len(calls) == 3 and calls[-1].endswith("/site/version.json")


def test_detect_install_mode_and_select_asset(tmp_path):
    from svhp.updater import (
        ReleaseAsset,
        UpdateCheckResult,
        detect_install_mode,
        select_update_asset,
    )

    assert detect_install_mode(tmp_path, frozen=False) == "source"
    assert detect_install_mode(tmp_path, frozen=True) == "portable"
    (tmp_path / "unins000.exe").write_bytes(b"unins")
    assert detect_install_mode(tmp_path, frozen=True) == "installer"

    setup_url = "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/SilverRoutine-Setup-1.1.0.exe"
    portable_url = "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/SilverRoutine-Portable-1.1.0.zip"
    res = UpdateCheckResult(
        ok=True,
        current_version="1.0.2",
        latest_version="v1.1.0",
        has_update=True,
        assets=(
            ReleaseAsset("SilverRoutine-Setup-1.1.0.exe", setup_url, "setup", size=1024),
            ReleaseAsset("SilverRoutine-Portable-1.1.0.zip", portable_url, "portable", size=2048),
        ),
    )
    assert select_update_asset(res, "source") is None
    assert select_update_asset(res, "installer").url == setup_url
    assert select_update_asset(res, "portable").url == portable_url


def test_parse_and_fetch_expected_sha256():
    import hashlib
    from svhp.updater import (
        ReleaseAsset,
        UpdateCheckResult,
        UpdateError,
        fetch_expected_sha256,
        parse_sha256sums,
    )

    digest_a = hashlib.sha256(b"setup-payload").hexdigest()
    digest_b = hashlib.sha256(b"zip-payload").hexdigest()
    raw = f"# comment\n{digest_a.upper()}  SilverRoutine-Setup-1.1.0.exe\n{digest_b} *SilverRoutine-Portable-1.1.0.zip\ninvalid line\n"
    parsed = parse_sha256sums(raw)
    assert parsed["silverroutine-setup-1.1.0.exe"] == digest_a
    assert parsed["silverroutine-portable-1.1.0.zip"] == digest_b

    setup_asset = ReleaseAsset(
        "SilverRoutine-Setup-1.1.0.exe",
        "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/SilverRoutine-Setup-1.1.0.exe",
        "setup",
    )
    res = UpdateCheckResult(
        ok=True,
        current_version="1.0.2",
        latest_version="v1.1.0",
        has_update=True,
        checksums_url="https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/SHA256SUMS.txt",
    )

    def fake_opener(req, timeout=0.0):
        return _FakeResponse(raw.encode("utf-8"), url=req.full_url)

    assert fetch_expected_sha256(res, setup_asset, public_key_hex="", opener=fake_opener) == digest_a

    # 当 SHA256SUMS.txt 失败但 update-manifest.json 有效时回退成功
    def manifest_opener(req, timeout=0.0):
        if req.full_url.endswith("SHA256SUMS.txt"):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))
        payload = {"assets": [{"name": "SilverRoutine-Setup-1.1.0.exe", "sha256": digest_a}]}
        return _FakeResponse(json.dumps(payload).encode("utf-8"), url=req.full_url)

    assert fetch_expected_sha256(res, setup_asset, public_key_hex="", opener=manifest_opener) == digest_a

    # 拿不到合法 SHA-256 时必须明确拒装
    with pytest.raises(UpdateError, match="SHA-256"):
        fetch_expected_sha256(
            res,
            setup_asset,
            public_key_hex="",
            opener=lambda req, timeout=0.0: _FakeResponse(b"empty", url=req.full_url),
        )


def test_download_update_package_progress_cache_verify_and_cancel(tmp_path):
    import hashlib
    import threading
    from svhp.updater import (
        ReleaseAsset,
        UpdateCancelledError,
        UpdateError,
        download_update_package,
    )

    payload = b"silver-routine-binary-" * 5000
    good_sha = hashlib.sha256(payload).hexdigest()
    asset = ReleaseAsset(
        "SilverRoutine-Setup-1.1.0.exe",
        "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/SilverRoutine-Setup-1.1.0.exe",
        "setup",
        size=len(payload),
    )

    class _ChunkedResponse:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)
            self.status = 200
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    progress_events: list[tuple[int, int]] = []
    calls = 0

    def fake_opener(req, timeout=0.0):
        nonlocal calls
        calls += 1
        return _ChunkedResponse(payload)

    dl = download_update_package(
        asset,
        tmp_path / "dl",
        expected_sha256=good_sha,
        opener=fake_opener,
        on_progress=lambda cur, tot, _spd: progress_events.append((cur, tot)),
    )
    assert dl.file_path.is_file()
    assert dl.sha256 == good_sha
    assert dl.total_bytes == len(payload)
    assert dl.reused_cache is False
    assert progress_events and progress_events[-1] == (len(payload), len(payload))
    assert calls == 1

    # 二次调用复用已校验本地缓存，不再访问网络
    dl2 = download_update_package(asset, tmp_path / "dl", expected_sha256=good_sha, opener=fake_opener)
    assert dl2.reused_cache is True
    assert calls == 1

    # 哈希不匹配必须报错并清除 .part
    bad_dir = tmp_path / "bad"
    with pytest.raises(UpdateError, match="SHA-256 校验未通过"):
        download_update_package(asset, bad_dir, expected_sha256="0" * 64, opener=fake_opener)
    assert not list(bad_dir.glob("*.part"))
    assert not (bad_dir / asset.name).exists()

    # 取消下载立即中止并清理 .part
    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_dir = tmp_path / "cancel"
    with pytest.raises(UpdateCancelledError):
        download_update_package(asset, cancel_dir, expected_sha256=good_sha, opener=fake_opener, cancel_event=cancel_ev)
    assert not list(cancel_dir.glob("*.part"))

    # 拒绝非官方下载源
    evil_asset = ReleaseAsset("fake.exe", "https://evil.example.com/fake.exe", "setup")
    with pytest.raises(UpdateError, match="拒绝下载非官方仓库来源"):
        download_update_package(evil_asset, tmp_path / "evil", expected_sha256=good_sha, opener=fake_opener)


def test_portable_staging_zip_slip_guard_and_handover_mock(tmp_path):
    import hashlib
    import zipfile
    from svhp.updater import (
        AUTO_UPDATE_INSTALLER_FLAG,
        DownloadedUpdate,
        ReleaseAsset,
        UpdateError,
        cleanup_old_update_artifacts,
        launch_update_handover,
        prepare_portable_staging,
    )

    # 1) 拦截 Zip Slip 路径穿越
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(UpdateError, match="非法路径"):
        prepare_portable_staging(evil_zip, tmp_path / "stage_evil")

    # 2) 合法便携包（顶层带 SilverRoutine/ 目录）+ 覆盖前自动备份 data/ + mock 外部启动
    app_root = tmp_path / "app"
    data_dir = app_root / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "launcher_prefs.json").write_text('{"selected_steps":["stamina"]}', encoding="utf-8")

    good_zip = tmp_path / "SilverRoutine-Portable-1.1.0.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("SilverRoutine/SilverRoutine.exe", b"new-exe")
        zf.writestr("SilverRoutine/_internal/core.dll", b"new-dll")

    spawned: list[list[str]] = []
    portable_dl = DownloadedUpdate(
        asset=ReleaseAsset(good_zip.name, "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/" + good_zip.name, "portable"),
        file_path=good_zip,
        sha256=hashlib.sha256(good_zip.read_bytes()).hexdigest(),
        total_bytes=good_zip.stat().st_size,
    )
    launch_res = launch_update_handover(
        portable_dl,
        mode="portable",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.2",
        pid=99999,
        spawn_process=lambda cmd, **kw: spawned.append(list(cmd)),
    )
    assert launch_res.mode == "portable"
    assert launch_res.backup_path is not None and launch_res.backup_path.is_file()
    assert launch_res.staging_dir is not None and (launch_res.staging_dir / "SilverRoutine.exe").is_file()
    assert launch_res.script_path is not None and launch_res.script_path.is_file()
    script_bytes = launch_res.script_path.read_bytes()
    assert script_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 with BOM 兼容中文路径
    script_text = script_bytes.decode("utf-8-sig")
    assert "$TargetPid = 99999" in script_text
    assert "_internal.old" in script_text
    assert "Move-WithRetry" in script_text
    assert len(spawned) == 1 and "-File" in spawned[0]

    # 3) 安装版命令行参数验证
    setup_exe = tmp_path / "SilverRoutine-Setup-1.1.0.exe"
    setup_exe.write_bytes(b"setup")
    setup_dl = DownloadedUpdate(
        asset=ReleaseAsset(setup_exe.name, "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.1.0/" + setup_exe.name, "setup"),
        file_path=setup_exe,
        sha256=hashlib.sha256(b"setup").hexdigest(),
        total_bytes=5,
    )
    inst_res = launch_update_handover(
        setup_dl,
        mode="installer",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.2",
        spawn_process=lambda cmd, **kw: spawned.append(list(cmd)),
    )
    assert inst_res.mode == "installer"
    assert "/SILENT" in inst_res.command
    assert AUTO_UPDATE_INSTALLER_FLAG in inst_res.command
    assert f"/DIR={app_root.resolve()}" in inst_res.command

    # 4) 启动后自动清理 .old 与 staging 残留，但保留 backups/
    (app_root / "SilverRoutine.exe.old").write_bytes(b"old")
    (app_root / "_internal.old").mkdir()
    removed = cleanup_old_update_artifacts(app_root)
    assert "SilverRoutine.exe.old" in removed
    assert "_internal.old" in removed
    assert "staging" in removed
    assert launch_res.backup_path.is_file()


def test_ed25519_rfc8032_vector_and_tamper_rejection():
    from svhp.ed25519_verify import (
        generate_keypair,
        public_key_from_seed,
        sign_bytes,
        verify_bytes,
        verify_hex_signature,
    )

    # RFC 8032 Section 7.1 TEST 1（空消息官方标准向量）
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    expected_pub = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    expected_sig = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert public_key_from_seed(seed) == expected_pub
    assert sign_bytes(seed, b"") == expected_sig
    assert verify_bytes(expected_pub, b"", expected_sig) is True
    assert verify_bytes(expected_pub, b"tampered", expected_sig) is False

    # 随机密钥对签发与篡改拦截
    seed2, pub2 = generate_keypair()
    msg = b'{"version":"1.0.3","runtime_hash":"abcd1234"}'
    sig_hex = sign_bytes(seed2, msg).hex()
    assert verify_hex_signature(pub2.hex(), msg, sig_hex) is True
    assert verify_hex_signature(pub2.hex(), msg + b" ", sig_hex) is False
    assert verify_hex_signature("bad-hex", msg, sig_hex) is False


def test_multi_source_download_with_http_range_resume(tmp_path):
    import hashlib
    from svhp.updater import (
        ReleaseAsset,
        build_download_candidates,
        download_update_package,
    )

    payload = b"0123456789ABCDEF" * 4096  # 64 KB
    split_at = 24000
    good_sha = hashlib.sha256(payload).hexdigest()
    official_url = "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.3/SilverRoutine-Patch-1.0.3.zip"
    asset = ReleaseAsset("SilverRoutine-Patch-1.0.3.zip", official_url, "patch", size=len(payload))

    cands = build_download_candidates(
        official_url,
        tag="v1.0.3",
        filename=asset.name,
        mirrors=("https://mirror1.example.com/", "https://cdn.example.com/{tag}/{filename}", "http://insecure.example.com/"),
        custom_mirror="https://my-proxy.example.com/",
    )
    # 拒绝 http:// 非加密镜像，按 自定义 -> 动态镜像 -> 官方直连 排序
    assert [u for _, u in cands] == [
        f"https://my-proxy.example.com/{official_url}",
        f"https://mirror1.example.com/{official_url}",
        "https://cdn.example.com/v1.0.3/SilverRoutine-Patch-1.0.3.zip",
        official_url,
    ]

    seen_ranges: list[tuple[str, str]] = []
    seen_sources: list[str] = []

    class _PartialResponse:
        def __init__(self, data: bytes, *, status: int, headers: dict[str, str]) -> None:
            self._buf = io.BytesIO(data)
            self.status = status
            self.headers = headers

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_opener(req: urllib.request.Request, timeout: float = 0.0):
        rng = req.get_header("Range") or ""
        seen_ranges.append((req.full_url, rng))
        if "cdn.jsdelivr.net" in req.full_url:
            raise urllib.error.URLError("simulate cdn skip to test mirror1 -> mirror2 range resume")
        if "mirror1.example.com" in req.full_url:
            # 节点 1 只发前 split_at 字节后提前断流（模拟国内网络抖动）
            return _PartialResponse(
                payload[:split_at],
                status=200,
                headers={"Content-Length": str(len(payload))},
            )
        # 节点 2 支持 HTTP Range 206 断点续传，只补发剩余字节
        assert rng == f"bytes={split_at}-"
        rest = payload[split_at:]
        return _PartialResponse(
            rest,
            status=206,
            headers={
                "Content-Length": str(len(rest)),
                "Content-Range": f"bytes {split_at}-{len(payload) - 1}/{len(payload)}",
            },
        )

    dl = download_update_package(
        asset,
        tmp_path / "dl",
        expected_sha256=good_sha,
        tag="v1.0.3",
        mirrors=("https://mirror1.example.com/", "https://mirror2.example.com/"),
        opener=fake_opener,
        on_source=seen_sources.append,
    )
    assert dl.file_path.read_bytes() == payload
    assert dl.sha256 == good_sha
    assert seen_ranges[-1][1] == f"bytes={split_at}-"
    assert len(seen_sources) == 3


def test_signed_manifest_verification_and_patch_handover(tmp_path):
    import hashlib
    import importlib.util
    import zipfile
    from svhp.ed25519_verify import generate_keypair, sign_bytes
    from svhp.updater import (
        DownloadedUpdate,
        ReleaseAsset,
        UpdateCheckResult,
        UpdateError,
        cleanup_old_update_artifacts,
        fetch_expected_sha256,
        fetch_update_manifest,
        launch_update_handover,
        prepare_patch_staging,
        select_update_asset,
    )

    seed, pub = generate_keypair()
    pub_hex = pub.hex()
    rh = "1234567890abcdef"
    patch_zip = tmp_path / "SilverRoutine-Patch-1.0.3.zip"
    with zipfile.ZipFile(patch_zip, "w") as zf:
        zf.writestr("patch_meta.json", json.dumps({"version": "1.0.3", "runtime_hash": rh}))
        zf.writestr("svhp/__init__.py", '__version__ = "1.0.3"\n')
    patch_sha = hashlib.sha256(patch_zip.read_bytes()).hexdigest()

    manifest_bytes = json.dumps(
        {
            "version": "1.0.3",
            "tag": "v1.0.3",
            "runtime_hash": rh,
            "mirrors": ["https://mirror.example.com/"],
            "assets": [
                {
                    "kind": "patch",
                    "name": patch_zip.name,
                    "url": f"https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.3/{patch_zip.name}",
                    "size": patch_zip.stat().st_size,
                    "sha256": patch_sha,
                },
                {
                    "kind": "setup",
                    "name": "SilverRoutine-Setup-1.0.3.exe",
                    "url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.3/SilverRoutine-Setup-1.0.3.exe",
                    "size": 100_000_000,
                    "sha256": "b" * 64,
                },
            ],
        }
    ).encode("utf-8")
    sig_bytes = (sign_bytes(seed, manifest_bytes).hex() + "\n").encode("utf-8")

    base_res = UpdateCheckResult(
        ok=True,
        current_version="1.0.2",
        latest_version="v1.0.3",
        has_update=True,
        manifest_url="https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.3/update-manifest.json",
    )

    def signed_opener(req, timeout=0.0):
        if req.full_url.endswith(".sig"):
            return _FakeResponse(sig_bytes, url=req.full_url)
        return _FakeResponse(manifest_bytes, url=req.full_url)

    manifest = fetch_update_manifest(base_res, public_key_hex=pub_hex, opener=signed_opener)
    assert manifest is not None
    assert manifest.verified_signature is True
    assert manifest.runtime_hash == rh

    # 篡改签名必须立刻拒装
    with pytest.raises(UpdateError, match="数字签名校验失败"):
        fetch_update_manifest(
            base_res,
            public_key_hex=pub_hex,
            opener=lambda req, timeout=0.0: _FakeResponse(
                (b"0" * 128) if req.full_url.endswith(".sig") else manifest_bytes,
                url=req.full_url,
            ),
        )

    # 运行时指纹匹配优先选 patch，不匹配自动回退 setup
    merged = UpdateCheckResult(
        ok=True,
        current_version="1.0.2",
        latest_version="v1.0.3",
        has_update=True,
        assets=manifest.assets,
        runtime_hash=manifest.runtime_hash,
    )
    picked_patch = select_update_asset(merged, "installer", local_runtime_hash=rh)
    assert picked_patch is not None and picked_patch.kind == "patch"
    picked_full = select_update_asset(merged, "installer", local_runtime_hash="ffffffffffffffff")
    assert picked_full is not None and picked_full.kind == "setup"

    assert fetch_expected_sha256(merged, picked_patch, public_key_hex=pub_hex, manifest=manifest) == patch_sha

    # 补丁白名单：严禁夹带 .exe / .dll
    bad_patch = tmp_path / "bad_patch.zip"
    with zipfile.ZipFile(bad_patch, "w") as zf:
        zf.writestr("patch_meta.json", json.dumps({"version": "1.0.3", "runtime_hash": rh}))
        zf.writestr("svhp/__init__.py", '__version__ = "1.0.3"\n')
        zf.writestr("svhp/evil.dll", b"MZ")
    with pytest.raises(UpdateError, match="非白名单文件"):
        prepare_patch_staging(bad_patch, tmp_path / "bad_stage", expected_runtime_hash=rh)

    # 应用轻量补丁：原子切换到 patches/current + 极简重启脚本
    app_root = tmp_path / "installed"
    (app_root / "_internal").mkdir(parents=True)
    (app_root / "_internal" / "runtime_meta.json").write_text(
        json.dumps({"runtime_hash": rh, "base_version": "1.0.2"}),
        encoding="utf-8",
    )
    data_dir = app_root / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "launcher_prefs.json").write_text("{}", encoding="utf-8")

    spawned: list[list[str]] = []
    launch_res = launch_update_handover(
        DownloadedUpdate(asset=picked_patch, file_path=patch_zip, sha256=patch_sha, total_bytes=patch_zip.stat().st_size),
        mode="installer",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.2",
        pid=54321,
        spawn_process=lambda cmd, **kw: spawned.append(list(cmd)),
    )
    assert launch_res.applied_patch is True
    assert (app_root / "patches" / "current" / "svhp" / "__init__.py").is_file()
    assert launch_res.backup_path is not None and launch_res.backup_path.is_file()
    assert len(spawned) == 1

    # 验证 scripts/gui_entry.py 补丁挂载器：版本高于 base_version 时激活，卸载后清理
    entry_spec = importlib.util.spec_from_file_location("svhp_gui_entry_test", "scripts/gui_entry.py")
    assert entry_spec and entry_spec.loader
    entry_mod = importlib.util.module_from_spec(entry_spec)
    entry_spec.loader.exec_module(entry_mod)
    finder = entry_mod.activate_patch_overlay(app_root)
    assert finder is not None
    try:
        spec = finder.find_spec("svhp")
        assert spec is not None and spec.origin is not None
        assert "patches" in spec.origin
        assert finder.find_spec("json") is None  # 绝不拦截非 svhp 模块
    finally:
        entry_mod.deactivate_patch_overlay(finder)

    # 主程序通过完整安装升到 1.0.3 后，自动清理过期的 patches/current
    (app_root / "_internal" / "runtime_meta.json").write_text(
        json.dumps({"runtime_hash": rh, "base_version": "1.0.3"}),
        encoding="utf-8",
    )
    removed = cleanup_old_update_artifacts(app_root)
    assert any("patches/current" in x for x in removed)
    assert not (app_root / "patches" / "current").exists()


def test_configured_pubkey_and_github_blocked_jsdelivr_full_patch_flow(tmp_path):
    """验证内置 Ed25519 公钥已就绪，且完全无法直连 github.com 时可通过 jsDelivr release-channel 完成验签与补丁下载。"""
    import hashlib
    import zipfile
    from svhp.config import UPDATE_MANIFEST_PUBLIC_KEY_HEX
    from svhp.ed25519_verify import generate_keypair, sign_bytes
    from svhp.updater import (
        UpdateCheckResult,
        download_update_package,
        fetch_expected_sha256,
        fetch_update_manifest,
        select_update_asset,
    )

    # 1) 断言客户端已内置合法 64 位 Ed25519 公钥
    assert len(UPDATE_MANIFEST_PUBLIC_KEY_HEX) == 64
    bytes.fromhex(UPDATE_MANIFEST_PUBLIC_KEY_HEX)

    # 2) 模拟国内完全阻断 github.com，仅 jsDelivr release-channel 可达
    seed, pub = generate_keypair()
    pub_hex = pub.hex()
    rh = "fedcba0987654321"
    patch_zip = tmp_path / "SilverRoutine-Patch-1.0.4.zip"
    with zipfile.ZipFile(patch_zip, "w") as zf:
        zf.writestr("patch_meta.json", json.dumps({"version": "1.0.4", "runtime_hash": rh}))
        zf.writestr("svhp/__init__.py", '__version__ = "1.0.4"\n')
    patch_bytes = patch_zip.read_bytes()
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    manifest_bytes = json.dumps(
        {
            "version": "1.0.4",
            "tag": "v1.0.4",
            "runtime_hash": rh,
            "assets": [
                {
                    "kind": "patch",
                    "name": patch_zip.name,
                    "url": f"https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.4/{patch_zip.name}",
                    "size": len(patch_bytes),
                    "sha256": patch_sha,
                }
            ],
        }
    ).encode("utf-8")
    sig_bytes = (sign_bytes(seed, manifest_bytes).hex() + "\n").encode("utf-8")

    visited_urls: list[str] = []

    def github_blocked_opener(req: urllib.request.Request, timeout: float = 0.0):
        visited_urls.append(req.full_url)
        if "github.com" in req.full_url:
            raise urllib.error.URLError("github blocked")
        if req.full_url.endswith("update-manifest-1.0.4.json"):
            return _FakeResponse(manifest_bytes, url=req.full_url)
        if req.full_url.endswith("update-manifest-1.0.4.json.sig"):
            return _FakeResponse(sig_bytes, url=req.full_url)
        if req.full_url.endswith(patch_zip.name):
            return _FakeResponse(patch_bytes, url=req.full_url)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))

    res = UpdateCheckResult(
        ok=True,
        current_version="1.0.3",
        latest_version="v1.0.4",
        has_update=True,
        manifest_url="https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.4/update-manifest.json",
    )
    manifest = fetch_update_manifest(res, public_key_hex=pub_hex, opener=github_blocked_opener)
    assert manifest is not None and manifest.verified_signature is True

    merged = UpdateCheckResult(
        ok=True,
        current_version="1.0.3",
        latest_version="v1.0.4",
        has_update=True,
        assets=manifest.assets,
        runtime_hash=manifest.runtime_hash,
    )
    asset = select_update_asset(merged, "installer", local_runtime_hash=rh)
    assert asset is not None and asset.kind == "patch"

    expected_sha = fetch_expected_sha256(merged, asset, public_key_hex=pub_hex, manifest=manifest)
    assert expected_sha == patch_sha

    dl = download_update_package(
        asset,
        tmp_path / "dl",
        expected_sha256=expected_sha,
        tag="v1.0.4",
        opener=github_blocked_opener,
    )
    assert dl.sha256 == patch_sha
    assert dl.file_path.read_bytes() == patch_bytes
    assert all("cdn.jsdelivr.net" in u and "@release-channel/" in u for u in visited_urls)


def test_runtime_hash_ignores_self_version_and_consume_last_update_error(tmp_path):
    from svhp.updater import (
        LAST_UPDATE_ERROR_LOG_REL,
        compute_runtime_hash,
        consume_last_update_error,
    )

    spec_p = tmp_path / "svhp.spec"
    spec_p.write_text("# spec v1\n", encoding="utf-8")
    lock_v32 = tmp_path / "uv32.lock"
    lock_v33 = tmp_path / "uv33.lock"
    lock_dep = tmp_path / "uv_dep.lock"

    base_tpl = (
        'version = 1\n\n'
        '[[package]]\nname = "numpy"\nversion = "{np_ver}"\n\n'
        '[[package]]\nname = "svhp"\nversion = "{self_ver}"\n'
        'source = {{ editable = "." }}\n'
    )
    lock_v32.write_text(base_tpl.format(np_ver="2.1.0", self_ver="1.0.32"), encoding="utf-8")
    lock_v33.write_text(base_tpl.format(np_ver="2.1.0", self_ver="1.0.33"), encoding="utf-8")
    lock_dep.write_text(base_tpl.format(np_ver="2.2.0", self_ver="1.0.33"), encoding="utf-8")

    h32 = compute_runtime_hash(lock_v32, spec_p, py_minor="3.12")
    h33 = compute_runtime_hash(lock_v33, spec_p, py_minor="3.12")
    h_dep = compute_runtime_hash(lock_dep, spec_p, py_minor="3.12")
    assert h32 == h33  # 仅升 svhp 自身版本号时指纹保持稳定，命中 <1MB 轻量补丁
    assert h_dep != h33  # 第三方依赖变化时指纹必变，强制走完整包

    # 消费上次便携版更新失败回滚日志（读一次即清除）
    assert consume_last_update_error(tmp_path) is None
    err_file = tmp_path / LAST_UPDATE_ERROR_LOG_REL
    err_file.parent.mkdir(parents=True, exist_ok=True)
    err_file.write_text("便携版覆盖更新失败：文件被占用\n", encoding="utf-8")
    assert "文件被占用" in (consume_last_update_error(tmp_path) or "")
    assert not err_file.exists()
    assert consume_last_update_error(tmp_path) is None


def test_launch_update_handover_uses_create_no_window_for_powershell(tmp_path):
    """回归：PowerShell 5.1 使用 DETACHED_PROCESS 会以退出码 0 静默跳过脚本，必须改用 CREATE_NO_WINDOW。"""
    import hashlib
    import subprocess
    import sys
    import zipfile
    from svhp.updater import DownloadedUpdate, ReleaseAsset, launch_update_handover

    app_root = tmp_path / "桌面" / "SilverRoutine"
    (app_root / "_internal").mkdir(parents=True)
    (app_root / "_internal" / "runtime_meta.json").write_text(
        json.dumps({"runtime_hash": "abcdef0123456789", "base_version": "1.0.32"}),
        encoding="utf-8",
    )
    data_dir = app_root / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "launcher_prefs.json").write_text("{}", encoding="utf-8")

    portable_zip = tmp_path / "SilverRoutine-Portable-1.0.33.zip"
    with zipfile.ZipFile(portable_zip, "w") as zf:
        zf.writestr("SilverRoutine/SilverRoutine.exe", b"new-exe")
        zf.writestr("SilverRoutine/_internal/ver.txt", b"1.0.33")

    patch_zip = tmp_path / "SilverRoutine-Patch-1.0.33.zip"
    with zipfile.ZipFile(patch_zip, "w") as zf:
        zf.writestr("patch_meta.json", json.dumps({"version": "1.0.33", "runtime_hash": "abcdef0123456789"}))
        zf.writestr("svhp/__init__.py", '__version__ = "1.0.33"\n')

    setup_exe = tmp_path / "SilverRoutine-Setup-1.0.33.exe"
    setup_exe.write_bytes(b"MZ-setup")

    calls: list[tuple[list[str], dict]] = []

    def fake_spawn(cmd, **kw):
        calls.append((list(cmd), dict(kw)))

    portable_res = launch_update_handover(
        DownloadedUpdate(
            asset=ReleaseAsset(
                portable_zip.name,
                f"https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.33/{portable_zip.name}",
                "portable",
            ),
            file_path=portable_zip,
            sha256=hashlib.sha256(portable_zip.read_bytes()).hexdigest(),
            total_bytes=portable_zip.stat().st_size,
        ),
        mode="portable",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.32",
        pid=12345,
        spawn_process=fake_spawn,
    )
    launch_update_handover(
        DownloadedUpdate(
            asset=ReleaseAsset(
                patch_zip.name,
                f"https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.33/{patch_zip.name}",
                "patch",
            ),
            file_path=patch_zip,
            sha256=hashlib.sha256(patch_zip.read_bytes()).hexdigest(),
            total_bytes=patch_zip.stat().st_size,
        ),
        mode="portable",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.32",
        pid=12345,
        spawn_process=fake_spawn,
    )
    launch_update_handover(
        DownloadedUpdate(
            asset=ReleaseAsset(
                setup_exe.name,
                f"https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.33/{setup_exe.name}",
                "setup",
            ),
            file_path=setup_exe,
            sha256=hashlib.sha256(setup_exe.read_bytes()).hexdigest(),
            total_bytes=setup_exe.stat().st_size,
        ),
        mode="installer",
        app_root=app_root,
        data_dir=data_dir,
        current_version="1.0.32",
        pid=12345,
        spawn_process=fake_spawn,
    )

    assert len(calls) == 3
    portable_kw, patch_kw, installer_kw = calls[0][1], calls[1][1], calls[2][1]
    for ps_kw in (portable_kw, patch_kw):
        assert ps_kw["stdin"] == subprocess.DEVNULL
        assert ps_kw["stdout"] == subprocess.DEVNULL
        assert ps_kw["stderr"] == subprocess.DEVNULL
        assert ps_kw["cwd"] == str((app_root / ".tmp" / "update").resolve())
        if sys.platform == "win32":
            flags = int(ps_kw["creationflags"])
            assert flags & subprocess.CREATE_NO_WINDOW
            assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
            assert not (flags & subprocess.DETACHED_PROCESS)
    if sys.platform == "win32":
        inst_flags = int(installer_kw["creationflags"])
        assert inst_flags & subprocess.DETACHED_PROCESS
        assert inst_flags & subprocess.CREATE_NEW_PROCESS_GROUP

    # 校验便携替换脚本将 Start-Process 与文件替换回滚分离，且防止新旧 EXE/_internal 混搭
    script_text = portable_res.script_path.read_text(encoding="utf-8-sig")
    assert "$MovedNewExe = $true" in script_text
    assert "便携版文件已完成替换，但自动重启失败" in script_text


@pytest.mark.parametrize("pre_ver", ["1.0.34-beta.1", "1.0.34a1", "1.0.34rc1", "v1.0.34-beta.2"])
def test_prerelease_to_stable_upgrade_flow(tmp_path, pre_ver: str):
    """回归：QQ 群抢先测试版（beta/alpha/rc）在 1.0.34 正式版发布后能准确检出新版并平滑原地升级。"""
    import importlib.util
    import zipfile
    from svhp.updater import (
        ReleaseAsset,
        UpdateCheckResult,
        cleanup_old_update_artifacts,
        select_update_asset,
    )

    # 1) 版本号比较：所有 1.0.34 预发布版均严格小于 1.0.34 正式版
    assert is_newer_version("1.0.34", pre_ver) is True
    assert is_newer_version("v1.0.34", pre_ver) is True
    assert is_newer_version(pre_ver, "1.0.34") is False

    # 2) 只读检查更新接口：抢先测试版检查正式版 Release 能准确检出 has_update=True
    def stable_release_opener(req: urllib.request.Request, timeout: float = 0.0):
        payload = {
            "tag_name": "v1.0.34",
            "html_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.34",
            "body": "## SilverRoutine v1.0.34 正式版\n- 多主题、强动效与低配无损优化",
            "assets": [
                {
                    "name": "SilverRoutine-Patch-1.0.34.zip",
                    "browser_download_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Patch-1.0.34.zip",
                    "size": 524288,
                },
                {
                    "name": "SilverRoutine-Setup-1.0.34.exe",
                    "browser_download_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Setup-1.0.34.exe",
                    "size": 120_000_000,
                },
                {
                    "name": "SilverRoutine-Portable-1.0.34.zip",
                    "browser_download_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Portable-1.0.34.zip",
                    "size": 130_000_000,
                },
            ],
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"), url=req.full_url)

    checked = check_for_updates(pre_ver, opener=stable_release_opener)
    assert checked.ok is True
    assert checked.has_update is True
    assert checked.latest_version == "v1.0.34"

    # 3) 热更补丁与安装包选择策略：runtime_hash 一致优先 patch，不一致按安装形态选 setup / portable
    rh = "a1b2c3d4e5f60708"
    res = UpdateCheckResult(
        ok=True,
        current_version=pre_ver,
        latest_version="v1.0.34",
        has_update=True,
        runtime_hash=rh,
        assets=(
            ReleaseAsset(
                "SilverRoutine-Patch-1.0.34.zip",
                "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Patch-1.0.34.zip",
                "patch",
                size=524288,
            ),
            ReleaseAsset(
                "SilverRoutine-Setup-1.0.34.exe",
                "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Setup-1.0.34.exe",
                "setup",
                size=120_000_000,
            ),
            ReleaseAsset(
                "SilverRoutine-Portable-1.0.34.zip",
                "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.34/SilverRoutine-Portable-1.0.34.zip",
                "portable",
                size=130_000_000,
            ),
        ),
    )
    assert select_update_asset(res, "installer", local_runtime_hash=rh).kind == "patch"
    assert select_update_asset(res, "portable", local_runtime_hash=rh).kind == "patch"
    assert select_update_asset(res, "installer", local_runtime_hash="deadbeef00000000").kind == "setup"
    assert select_update_asset(res, "portable", local_runtime_hash="deadbeef00000000").kind == "portable"

    # 4) 补丁挂载器：base_version 为预发布版本时应激活 1.0.34 正式版补丁；完整升到 1.0.34 后自动清理旧补丁
    app_root = tmp_path / f"app_{pre_ver}"
    (app_root / "_internal").mkdir(parents=True)
    (app_root / "_internal" / "runtime_meta.json").write_text(
        json.dumps({"runtime_hash": rh, "base_version": normalize_version_tag(pre_ver)}),
        encoding="utf-8",
    )
    patch_cur = app_root / "patches" / "current"
    (patch_cur / "svhp").mkdir(parents=True)
    (patch_cur / "patch_meta.json").write_text(
        json.dumps({"version": "1.0.34", "runtime_hash": rh}),
        encoding="utf-8",
    )
    (patch_cur / "svhp" / "__init__.py").write_text('__version__ = "1.0.34"\n', encoding="utf-8")

    entry_spec = importlib.util.spec_from_file_location("svhp_gui_entry_pre_test", "scripts/gui_entry.py")
    assert entry_spec and entry_spec.loader
    entry_mod = importlib.util.module_from_spec(entry_spec)
    entry_spec.loader.exec_module(entry_mod)
    finder = entry_mod.activate_patch_overlay(app_root)
    assert finder is not None
    entry_mod.deactivate_patch_overlay(finder)

    (app_root / "_internal" / "runtime_meta.json").write_text(
        json.dumps({"runtime_hash": rh, "base_version": "1.0.34"}),
        encoding="utf-8",
    )
    removed = cleanup_old_update_artifacts(app_root)
    assert any("patches/current" in x for x in removed)
    assert not patch_cur.exists()


def test_min_recommended_version_parsing_and_strong_update_detection():
    """验证 min_recommended_version 从 API 正文注释 / 静态镜像 / 清单解析及强提醒判定。"""
    from svhp.updater import (
        UpdateCheckResult,
        check_for_updates,
        fetch_update_manifest,
        is_strongly_recommended_update,
    )

    # 1) API 通道从 Release body 隐藏注释解析 min_recommended_version
    api_payload = {
        "tag_name": "v1.0.35",
        "html_url": "https://github.com/redcoolcol-prog/SilverRoutine/releases/tag/v1.0.35",
        "body": "<!-- svhp:min_recommended_version=1.0.34 -->\n重要更新说明",
        "assets": [],
    }
    res_old = check_for_updates(
        "1.0.33",
        opener=lambda req, timeout=3.5: _FakeResponse(json.dumps(api_payload).encode("utf-8"), url=req.full_url),
    )
    assert res_old.ok and res_old.has_update
    assert res_old.min_recommended_version == "1.0.34"
    assert is_strongly_recommended_update(res_old) is True

    # 当前已满足建议最低版本（1.0.34 >= 1.0.34），仍提示普通更新但不强制提醒
    res_ok_base = check_for_updates(
        "1.0.34",
        opener=lambda req, timeout=3.5: _FakeResponse(json.dumps(api_payload).encode("utf-8"), url=req.full_url),
    )
    assert res_ok_base.has_update is True
    assert is_strongly_recommended_update(res_ok_base) is False

    # 2) 静态镜像 JSON 与 update-manifest.json 均兼容该字段（旧清单缺失时安全返回空）
    manifest_bytes = json.dumps(
        {
            "version": "1.0.35",
            "tag": "v1.0.35",
            "min_recommended_version": "1.0.35",
            "assets": [],
        }
    ).encode("utf-8")
    m = fetch_update_manifest(
        UpdateCheckResult(
            ok=True,
            current_version="1.0.34",
            latest_version="v1.0.35",
            has_update=True,
            manifest_url="https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v1.0.35/update-manifest.json",
        ),
        public_key_hex="",
        opener=lambda req, timeout=20.0: _FakeResponse(manifest_bytes, url=req.full_url),
    )
    assert m is not None and m.min_recommended_version == "1.0.35"

    # 无效或空字段安全返回 False
    assert is_strongly_recommended_update(
        UpdateCheckResult(ok=True, current_version="1.0.33", latest_version="v1.0.35", has_update=True, min_recommended_version="bad")
    ) is False
