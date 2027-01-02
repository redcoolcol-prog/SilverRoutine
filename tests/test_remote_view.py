"""轻量只读手机远程查看服务（remote_view.py / remote_view_dialog.py）离线单元测试。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from svhp.remote_view import (
    COOKIE_NAME,
    RemoteViewServer,
    RemoteViewSnapshot,
    encode_qr_matrix,
    is_allowed_client_ip,
    prepare_remote_jpeg,
    render_qr_image,
)


def test_allowed_client_ip_blocks_public_and_allows_lan_and_tailscale():
    # 本机与私有局域网 + Tailscale CGNAT 允许
    assert is_allowed_client_ip("127.0.0.1") is True
    assert is_allowed_client_ip("::1") is True
    assert is_allowed_client_ip("192.168.1.25") is True
    assert is_allowed_client_ip("10.0.0.8") is True
    assert is_allowed_client_ip("172.16.5.2") is True
    assert is_allowed_client_ip("100.64.12.34") is True
    assert is_allowed_client_ip("::ffff:192.168.31.10") is True

    # 公网 IP 与非法串一律拒绝
    assert is_allowed_client_ip("8.8.8.8") is False
    assert is_allowed_client_ip("1.1.1.1") is False
    assert is_allowed_client_ip("203.0.113.5") is False
    assert is_allowed_client_ip("") is False
    assert is_allowed_client_ip("not-an-ip") is False


def test_prepare_remote_jpeg_masks_bottom_left_uid_and_resizes():
    # 构造全白 1920x1080 假图，验证左下角 UID 与左上角 OSD 被强制涂暗遮盖
    img = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    jpeg = prepare_remote_jpeg(img, max_width=960, quality=75)
    assert jpeg is not None and len(jpeg) > 100

    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    h, w = decoded.shape[:2]
    assert w == 960 and h == 540

    # 左下角 UID 区域像素必须暗于 60（已被实心遮罩）
    uid_patch = decoded[int(h * 0.94) :, : int(w * 0.25)]
    assert float(np.mean(uid_patch)) < 60.0
    # 画面中心正常亮区域保持高亮
    center_patch = decoded[int(h * 0.4) : int(h * 0.6), int(w * 0.4) : int(w * 0.6)]
    assert float(np.mean(center_patch)) > 200.0


def test_remote_view_server_pair_auth_status_frame_cache_and_revoke():
    frame_calls = [0]
    frame_enabled = [True]

    def snap_fn() -> RemoteViewSnapshot:
        return RemoteViewSnapshot(
            running=True,
            status_text="运行中",
            task_label="今日行程",
            elapsed_s=75.0,
            steps=({"name": "历练清体力", "state": "running", "detail": "进行中"},),
            stamina_now="约 180 / 240",
            stamina_full="6 小时",
            logs=("12:00:00 开始日常",),
        )

    def frame_fn():
        frame_calls[0] += 1
        if not frame_enabled[0]:
            return None, "游戏尚未启动"
        return np.full((1080, 1920, 3), 200, dtype=np.uint8), ""

    srv = RemoteViewServer(
        snapshot_provider=snap_fn,
        frame_provider=frame_fn,
        port=18900,
        local_only=True,
        frame_cache_ttl_s=5.0,
    )
    # 绑定可用高位端口（传入 0 也可由系统分配，此处直接测 start）
    srv._requested_port = 0
    ok, _msg = srv.start(local_only=True)
    assert ok is True
    base = f"http://127.0.0.1:{srv.port}"

    def _req(path: str, *, method: str = "GET", data: dict | None = None, cookie: str = ""):
        headers = {}
        body = None
        if cookie:
            headers["Cookie"] = cookie
        if data is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(f"{base}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()

    try:
        # 1. 未配对访问状态和画面返回 401
        st, _h, _b = _req("/api/status")
        assert st == 401
        st_f, _h, _b = _req("/api/frame")
        assert st_f == 401

        # 2. 首页返回 HTML 配对页
        st_home, _h, body_home = _req("/")
        assert st_home == 200 and "6 位配对码" in body_home.decode("utf-8")

        # 3. 错配对码返回 401
        st_bad, _h, _b = _req("/api/pair", method="POST", data={"code": "000000" if srv.pair_code != "000000" else "111111"})
        assert st_bad == 401

        # 4. 正确配对码签发 HttpOnly Cookie
        st_ok, hdr_ok, _b = _req("/api/pair", method="POST", data={"code": srv.pair_code})
        assert st_ok == 200
        set_cookie = hdr_ok.get("Set-Cookie") or hdr_ok.get("set-cookie") or ""
        assert COOKIE_NAME in set_cookie and "HttpOnly" in set_cookie
        cookie_pair = set_cookie.split(";", 1)[0]
        assert srv.connected_device_count() == 1

        # 5. 已配对拉取状态与帧（且第 2 次命中缓存不重复抓帧）
        st_s, _h, body_s = _req("/api/status", cookie=cookie_pair)
        assert st_s == 200
        j = json.loads(body_s.decode("utf-8"))
        assert j["running"] is True and j["task_label"] == "今日行程"
        assert j["steps"][0]["name"] == "历练清体力"

        st_f1, _h1, b_f1 = _req("/api/frame", cookie=cookie_pair)
        st_f2, _h2, b_f2 = _req("/api/frame", cookie=cookie_pair)
        assert st_f1 == 200 and st_f2 == 200
        assert b_f1 == b_f2 and frame_calls[0] == 1

        # 6. 并发多端同时拉取过期帧时，单飞锁确保只抓帧编码 1 次
        import concurrent.futures
        import time

        srv._frame_cache_ts = 0.0
        before_calls = frame_calls[0]

        def slow_frame_fn():
            frame_calls[0] += 1
            time.sleep(0.06)
            if not frame_enabled[0]:
                return None, "游戏尚未启动"
            return np.full((1080, 1920, 3), 200, dtype=np.uint8), ""

        srv._frame_provider = slow_frame_fn
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_req, "/api/frame", cookie=cookie_pair) for _ in range(4)]
            res_list = [f.result() for f in futs]
        assert all(st == 200 for st, _h, _b in res_list)
        assert frame_calls[0] == before_calls + 1

        # 7. 游戏未运行时 force 刷新返回 204
        frame_enabled[0] = False
        st_empty, h_empty, _b = _req("/api/frame?force=1", cookie=cookie_pair)
        assert st_empty == 204
        assert "X-Frame-Reason" in h_empty or "x-frame-reason" in h_empty

        # 8. 纯只读拒绝未知 POST
        st_ro, _h, _b = _req("/api/start", method="POST", data={}, cookie=cookie_pair)
        assert st_ro == 405

        # 9. 一键断开所有设备后，旧 Cookie 立刻失效
        assert srv.revoke_all_sessions() == 1
        assert srv.connected_device_count() == 0
        st_after, _h, _b = _req("/api/status", cookie=cookie_pair)
        assert st_after == 401
    finally:
        srv.stop()
        assert srv.is_running is False


def test_offline_qr_encoder_decodes_with_opencv():
    """用 OpenCV 标准解码器校验纯 Python 离线 QR 编码器（覆盖 Version 1~6）。"""
    detector = cv2.QRCodeDetector()
    samples = [
        "http://1.2.3.4",  # V1 (14 bytes)
        "http://10.0.0.5:17890",  # V2
        "http://192.168.1.66:17890",  # V2
        "http://100.64.12.34:17890/",  # V2/V3
        "http://192.168.123.234:17890/?note=silverroutine-v3",  # V4
        "http://192.168.123.234:17890/remote/view/silverroutine/long-path-check-0123456789",  # V5/V6
    ]
    for url in samples:
        mat = encode_qr_matrix(url)
        assert len(mat) == len(mat[0]) and len(mat) >= 21
        img = render_qr_image(url, module_px=8, border=4)
        assert img.ndim == 3 and img.shape[2] == 3
        decoded, points, _ = detector.detectAndDecode(img)
        assert points is not None, f"未能定位二维码: {url}"
        assert decoded == url, f"解码不一致: expected={url!r}, got={decoded!r}"

    # 超出 V6 容量时应给出清晰异常
    with pytest.raises(ValueError):
        encode_qr_matrix("http://example.com/" + "a" * 120)


def test_remote_view_dialog_offline_toggle_and_regen(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui.remote_view_dialog import RemoteViewDialog

    _app = QApplication.instance() or QApplication([])
    srv = RemoteViewServer(
        snapshot_provider=lambda: RemoteViewSnapshot(),
        frame_provider=None,
        port=18955,
        local_only=True,
    )
    dlg = RemoteViewDialog(srv)
    try:
        assert dlg.cb_enable.isChecked() is False
        assert dlg._active_qr_url == ""
        dlg.combo_scope.setCurrentIndex(1)  # 仅本机预览
        dlg.spin_port.setValue(18955)
        dlg.cb_enable.setChecked(True)
        assert srv.is_running is True
        old_code = srv.pair_code
        assert dlg.lbl_pair_code.text() == old_code
        # 开启后自动生成离线二维码并渲染到 QLabel
        assert dlg._active_qr_url == "http://127.0.0.1:18955"
        assert dlg.lbl_qr_image.pixmap() is not None and not dlg.lbl_qr_image.pixmap().isNull()

        # 手动切换二维码目标 URL
        dlg._set_qr_for_url("http://192.168.1.66:18955", "同 Wi-Fi 局域网地址")
        assert dlg._active_qr_url == "http://192.168.1.66:18955"
        assert "192.168.1.66:18955" in dlg.lbl_qr_target.text()

        dlg._regen_pair_code()
        assert dlg.lbl_pair_code.text() == srv.pair_code

        dlg.cb_enable.setChecked(False)
        assert srv.is_running is False
        assert dlg._active_qr_url == ""
    finally:
        srv.stop()
        dlg.close()


def test_remote_view_low_bandwidth_mode():
    """验证手机远程看板省流档：5 秒帧刷新间隔、低质量紧凑 JPEG 编码及热切换。"""
    import numpy as np
    from svhp.remote_view import (
        LOW_BW_FRAME_CACHE_TTL_S,
        RemoteViewServer,
        RemoteViewSnapshot,
    )

    frame_img = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    frame_img[200:400, 300:900] = (40, 180, 220)
    srv = RemoteViewServer(
        snapshot_provider=lambda: RemoteViewSnapshot(running=True, status_text="运行中"),
        frame_provider=lambda: (frame_img, ""),
        low_bandwidth=False,
    )
    snap_normal = srv._get_snapshot_json()
    assert snap_normal["low_bandwidth"] is False
    assert snap_normal["frame_refresh_ms"] == 3200
    jpeg_normal, _, _ = srv._get_frame_jpeg(force=True)
    assert jpeg_normal is not None

    srv.set_low_bandwidth(True)
    assert srv.low_bandwidth is True
    assert srv._frame_cache_ttl_s >= LOW_BW_FRAME_CACHE_TTL_S
    snap_low = srv._get_snapshot_json()
    assert snap_low["low_bandwidth"] is True
    assert snap_low["frame_refresh_ms"] == 5000
    jpeg_low, _, _ = srv._get_frame_jpeg(force=True)
    assert jpeg_low is not None
    assert len(jpeg_low) < len(jpeg_normal)
