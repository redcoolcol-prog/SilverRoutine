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
