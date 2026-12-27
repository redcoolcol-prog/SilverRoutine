"""「红藤秘弈」半自动纯只读参谋浮窗 + 全自动纯视觉状态机。

安全红线：
- 半自动参谋模式 100% 纯只读零输入、不抢焦点（WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST）；
- 全自动模式接入 BotContext（离线回放与单测统一 DryRunInput），全程支持 F8 秒停；
- 严禁点击右上角 '+' 号买票或充值；票券不足时自动跳过领奖或安全停止。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from svhp.activities.redvine.rules import (
    SUIT_COLORS_HEX,
    SUIT_GLYPHS,
    SUITS,
    DeckTracker,
    HandCard,
    InformantEffect,
    ScoreCalibrator,
    TableState,
    WaxInstruction,
    informant_order_priority,
    next_round_target,
    parse_drink_upgrade,
    parse_informant_effect,
    parse_wax_instruction,
    plan_informant_reorder_moves,
    rank_label,
    round_profile,
    score_hand,
    score_owned_informant,
)
from svhp.activities.redvine.solver import (
    ADVISOR_DISPLAY_MODES,
    ActionRecommendation,
    ShopRecommendation,
    find_shop_swap_upgrade,
    held_multiplier,
    recommend_action,
    recommend_shop,
    should_sell_for_shop_upgrade,
)
from svhp.activities.redvine.vision import (
    CHARACTER_COUNT,
    DIFFICULTY_ROMAN,
    INFORMANT_SLOT_POINTS,
    REDVINE_ROIS,
    SAFE_BLANK_BANNER_POINT,
    SHOP_INFORMANT_SLOT_POINTS,
    STAGE_BACK_POINT,
    STAGE_DIFFICULTY_POINTS,
    WAX_SLOT_POINTS,
    RankMatcherFn,
    RedvinePageResult,
    compute_informant_slot_points,
    compute_wax_slot_points,
    detect_card_slots,
    detect_hand_cards,
    detect_redvine_page,
    read_result_outcome,
    max_difficulty_for_character,
    parse_char_index,
    parse_char_progress,
    parse_hand_count,
    parse_informant_popup,
    parse_result_tickets,
    parse_shop_offers,
    parse_shop_slots,
    parse_stage_char_index,
    parse_stage_selected_difficulty,
    parse_stage_tickets,
    parse_table_hud,
    parse_wax_popup,
)
from svhp.capture import BlackFrameError, open_window_source
from svhp.config import DATA_DIR
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.vision import MatchResult, OcrEngine, find_text
from svhp.window import find_game_windows, window_info

log = logging.getLogger("svhp")


@dataclass
class RedvineConfig:
    """红藤秘弈持久化用户配置。"""

    entry_mode: str = "world"  # "world"（大世界自动导航 + 局内直接接管）| "table"（仅牌桌/局内接管）
    character_index: int = 0   # 0（当前角色不切换）| 1..6（01 号 8 关，02~06 号各 3 关）
    difficulty: int = 1        # 1..8 -> I..VIII（按角色上限自动夹紧）
    claim_rewards: bool = True
    loops: int = 1
    auto_advance: bool = False  # 自动闯关：通关后自动打下一难度；当前角色全通后自动切下一已解锁角色
    retry_on_fail: bool = False  # 仅在开启 auto_advance 后生效：闯关失败时继续重试当前关卡
    keep_interest: bool = False  # 已从界面移除，默认关闭避免影响通关（保留字段兼容旧配置）
    auto_speed_up: bool = True
    ticket_cost_fallback: int = 5
    advisor_display: str = "both"  # "both"(牌序+牌名) | "card"(花色+点数) | "rank"(仅点数 Q A J) | "slot"(仅牌序)
    advisor_rel_pos: tuple[float, float] | None = None  # 用户拖动浮窗后的相对游戏客户区位置 (rx, ry)

    def normalized(self) -> RedvineConfig:
        mode = self.entry_mode if self.entry_mode in ("table", "world") else "world"
        char_idx = max(0, min(CHARACTER_COUNT, int(self.character_index)))
        max_diff = max_difficulty_for_character(char_idx)
        diff = max(1, min(max_diff, int(self.difficulty)))
        loops = max(1, min(999, int(self.loops)))
        cost = max(1, min(100, int(self.ticket_cost_fallback)))
        disp = self.advisor_display if self.advisor_display in ADVISOR_DISPLAY_MODES else "both"
        auto_adv = bool(self.auto_advance)
        # 失败重试严格依赖自动闯关前提，关闭自动闯关时强制关闭失败重试
        retry_fail = bool(self.retry_on_fail) and auto_adv
        rel_pos: tuple[float, float] | None = None
        if isinstance(self.advisor_rel_pos, (tuple, list)) and len(self.advisor_rel_pos) == 2:
            try:
                rx = max(0.0, min(1.0, float(self.advisor_rel_pos[0])))
                ry = max(0.0, min(1.0, float(self.advisor_rel_pos[1])))
                rel_pos = (round(rx, 4), round(ry, 4))
            except Exception:
                rel_pos = None
        return RedvineConfig(
            entry_mode=mode,
            character_index=char_idx,
            difficulty=diff,
            claim_rewards=bool(self.claim_rewards),
            loops=loops,
            auto_advance=auto_adv,
            retry_on_fail=retry_fail,
            keep_interest=bool(self.keep_interest),
            auto_speed_up=bool(self.auto_speed_up),
            ticket_cost_fallback=cost,
            advisor_display=disp,
            advisor_rel_pos=rel_pos,
        )


def load_redvine_config(path: Path) -> RedvineConfig:
    """从独立 JSON 配置读取偏好，缺失或损坏时安全回退默认值。"""
    try:
        if not path.is_file():
            return RedvineConfig()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return RedvineConfig()
        raw_pos = data.get("advisor_rel_pos")
        rel_pos = tuple(raw_pos) if isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 2 else None
        return RedvineConfig(
            entry_mode=str(data.get("entry_mode", "world")),
            character_index=int(data.get("character_index", 0)),
            difficulty=int(data.get("difficulty", 1)),
            claim_rewards=bool(data.get("claim_rewards", True)),
            loops=int(data.get("loops", 1)),
            auto_advance=bool(data.get("auto_advance", False)),
            retry_on_fail=bool(data.get("retry_on_fail", False)),
            keep_interest=bool(data.get("keep_interest", False)),
            auto_speed_up=bool(data.get("auto_speed_up", True)),
            ticket_cost_fallback=int(data.get("ticket_cost_fallback", 5)),
            advisor_display=str(data.get("advisor_display", "both")),
            advisor_rel_pos=rel_pos,  # type: ignore[arg-type]
        ).normalized()
    except Exception:
        return RedvineConfig()


def compute_advisor_geometry(
    client_origin: tuple[int, int],
    client_size: tuple[int, int],
    *,
    overlay_size: tuple[int, int] = (392, 244),
    dpr: float = 1.0,
    rel_pos: tuple[float, float] | None = None,
    screen_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """将游戏客户区物理坐标按 DPI 换算为浮窗 Qt 逻辑矩形，确保默认停靠在游戏窗口内部且绝不越界。"""
    scale = max(0.5, float(dpr))
    lx = client_origin[0] / scale
    ly = client_origin[1] / scale
    lw = max(240.0, client_size[0] / scale)
    lh = max(180.0, client_size[1] / scale)

    ow = min(int(overlay_size[0]), max(260, int(lw - 16)))
    oh = min(int(overlay_size[1]), max(180, int(lh - 16)))
    margin = 14.0

    min_x = lx + 6.0
    max_x = max(min_x, lx + lw - ow - 6.0)
    min_y = ly + 6.0
    max_y = max(min_y, ly + lh - oh - 6.0)

    if rel_pos is not None:
        rx = max(0.0, min(1.0, float(rel_pos[0])))
        ry = max(0.0, min(1.0, float(rel_pos[1])))
        x = min_x + rx * (max_x - min_x)
        y = min_y + ry * (max_y - min_y)
    else:
        # 默认停靠游戏客户区内部右侧中段低遮挡区（右上角头像栏与火漆印章下方、牌库上方）
        x = lx + lw - ow - margin
        y = ly + lh * 0.36

    x = max(min_x, min(max_x, x))
    y = max(min_y, min(max_y, y))

    if screen_rect is not None:
        sx, sy, sw, sh = screen_rect
        x = max(float(sx + 4), min(float(sx + sw - ow - 4), x))
        y = max(float(sy + 4), min(float(sy + sh - oh - 4), y))

    return int(round(x)), int(round(y)), int(ow), int(oh)


def save_redvine_config(path: Path, cfg: RedvineConfig) -> None:
    """保存红藤秘弈独立配置文件。"""
    norm = cfg.normalized()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(norm), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class AdvisorSnapshot:
    """纯只读算牌浮窗单帧展示数据。"""

    page: str = "unknown"
    visible: bool = False
    status_text: str = "等待进入红藤秘弈牌桌..."
    hand_cards: tuple[HandCard, ...] = ()
    action_rec: ActionRecommendation | None = None
    shop_rec: ShopRecommendation | None = None
    suit_counts: dict[str, int] | None = None
    deck_remaining: int = 52
    clues: int = 0
    round_text: str = ""
    score_text: str = ""


def _create_overlay_widget(
    *,
    display_mode: str = "both",
    rel_pos: tuple[float, float] | None = None,
    on_rel_pos_changed: Callable[[tuple[float, float]], None] | None = None,
):
    """懒加载创建暗金侦探风可拖动置顶只读小浮窗（PySide6-Essentials 原生绘制，绝不抢游戏焦点、绝不向游戏发输入）。"""
    from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
    from PySide6.QtGui import QGuiApplication, QPainter, QPen
    from PySide6.QtWidgets import QWidget

    from svhp.copilot.radar_overlay import apply_win32_clickthrough
    from svhp.gui import theme as T
    from svhp.gui.theme import font, qc
    from svhp.gui.widgets import A, flags, paint_ornate_frame

    class _RedvineOverlay(QWidget):
        def __init__(self) -> None:
            super().__init__(None)
            self._snap = AdvisorSnapshot()
            self._display_mode = display_mode if display_mode in ADVISOR_DISPLAY_MODES else "both"
            self._rel_pos: tuple[float, float] | None = rel_pos
            self._on_rel_pos_changed = on_rel_pos_changed
            self._style_applied = False
            self._dragging = False
            self._drag_offset = QPoint(0, 0)
            self._last_client_logical: tuple[float, float, float, float] | None = None
            self._last_client_phys: tuple[int, int, int, int] | None = None
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowDoesNotAcceptFocus
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.resize(392, 244)

        def set_display_mode(self, mode: str) -> None:
            if mode in ADVISOR_DISPLAY_MODES:
                self._display_mode = mode
                if self.isVisible():
                    self.update()

        def set_rel_pos(self, pos: tuple[float, float] | None) -> None:
            self._rel_pos = pos
            if self._last_client_phys is not None and self.isVisible():
                self._reposition(self._last_client_phys)

        def showEvent(self, event) -> None:  # noqa: N802
            super().showEvent(event)
            if not self._style_applied:
                try:
                    # 关闭鼠标穿透以允许用户左键自由拖动，同时保留 WS_EX_NOACTIVATE | WS_EX_TOPMOST 不抢游戏焦点
                    apply_win32_clickthrough(int(self.winId()), enabled=False)
                    self._style_applied = True
                except Exception:
                    pass

        def _resolve_screen_and_dpr(self, phys_rect: tuple[int, int, int, int]) -> tuple[float, tuple[int, int, int, int] | None]:
            ox, oy, cw, ch = phys_rect
            cx_phys, cy_phys = ox + cw / 2.0, oy + ch / 2.0
            best_screen = None
            for sc in QGuiApplication.screens():
                dpr = max(0.5, float(sc.devicePixelRatio()))
                sg = sc.geometry()
                if (
                    sg.x() * dpr <= cx_phys <= (sg.x() + sg.width()) * dpr
                    and sg.y() * dpr <= cy_phys <= (sg.y() + sg.height()) * dpr
                ):
                    best_screen = sc
                    break
            if best_screen is None:
                best_screen = self.screen() or QGuiApplication.primaryScreen()
            if best_screen is None:
                return 1.0, None
            dpr = max(0.5, float(best_screen.devicePixelRatio()))
            ag = best_screen.availableGeometry()
            return dpr, (ag.x(), ag.y(), ag.width(), ag.height())

        def _reposition(self, client_phys: tuple[int, int, int, int]) -> None:
            ox, oy, cw, ch = client_phys
            dpr, scr_rect = self._resolve_screen_and_dpr(client_phys)
            self._last_client_logical = (ox / dpr, oy / dpr, cw / dpr, ch / dpr)
            gx, gy, gw, gh = compute_advisor_geometry(
                (ox, oy),
                (cw, ch),
                overlay_size=(392, 244),
                dpr=dpr,
                rel_pos=self._rel_pos,
                screen_rect=scr_rect,
            )
            self.setGeometry(gx, gy, gw, gh)

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
                pos = event.globalPosition().toPoint() - self._drag_offset
                self.move(pos)
                event.accept()
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton and self._dragging:
                self._dragging = False
                self.setCursor(Qt.CursorShape.OpenHandCursor)
                if self._last_client_logical is not None:
                    lx, ly, lw, lh = self._last_client_logical
                    min_x, max_x = lx + 6.0, max(lx + 6.0, lx + lw - self.width() - 6.0)
                    min_y, max_y = ly + 6.0, max(ly + 6.0, ly + lh - self.height() - 6.0)
                    rx = (self.x() - min_x) / max(1.0, max_x - min_x)
                    ry = (self.y() - min_y) / max(1.0, max_y - min_y)
                    rx = round(max(0.0, min(1.0, rx)), 4)
                    ry = round(max(0.0, min(1.0, ry)), 4)
                    self._rel_pos = (rx, ry)
                    if self._on_rel_pos_changed is not None:
                        self._on_rel_pos_changed(self._rel_pos)
                event.accept()
                return
            super().mouseReleaseEvent(event)

        def apply_snapshot(self, snap: AdvisorSnapshot, client_phys: tuple[int, int, int, int] | None = None) -> None:
            self._snap = snap
            if client_phys is not None:
                self._last_client_phys = client_phys
                if not self._dragging:
                    self._reposition(client_phys)
            if snap.visible:
                if not self.isVisible():
                    self.show()
                self.update()
            else:
                if self.isVisible() and not self._dragging:
                    self.hide()

        def paintEvent(self, _event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
            p.fillRect(r, qc(T.INK, 224))
            paint_ornate_frame(p, r, qc(T.GOLD, 215), corner=10.0, notch=False)

            s = self._snap
            # 顶部标题与可拖动/只读徽标
            p.setFont(font("serif", 10.0, bold=True))
            p.setPen(qc(T.GOLD_HI))
            p.drawText(QRectF(r.left() + 12, r.top() + 8, 170, 20), flags(A.AlignLeft, A.AlignVCenter), "红藤秘弈 · 参谋")
            p.setFont(font("serif", 7.8, bold=True))
            p.setPen(qc(T.JADE))
            p.drawText(QRectF(r.right() - 154, r.top() + 8, 142, 20), flags(A.AlignRight, A.AlignVCenter), "可拖动 · 只读零输入")

            # 分隔线
            p.setPen(QPen(qc(T.GOLD_LO, 140), 1))
            p.drawLine(QPointF(r.left() + 10, r.top() + 31), QPointF(r.right() - 10, r.top() + 31))

            # 副信息（回合 / 比分 / 线索 / 手牌数）
            hand_meta = f"手牌:{len(s.hand_cards)}" if s.hand_cards else ""
            meta_parts = [part for part in (s.round_text, s.score_text, f"线索:{s.clues}", hand_meta) if part]
            p.setFont(font("mono", 8.2))
            p.setPen(qc(T.MIST))
            p.drawText(QRectF(r.left() + 12, r.top() + 35, r.width() - 24, 18), flags(A.AlignLeft, A.AlignVCenter), "  |  ".join(meta_parts))

            # 识别手牌区（支持 1~16+ 张，>8 张自动分两行紧凑排布绝不截断）
            y = r.top() + 57
            if s.hand_cards:
                cards_list = list(s.hand_cards)
                per_row = 8 if len(cards_list) <= 8 else min(8, (len(cards_list) + 1) // 2)
                rows = [cards_list[:per_row]]
                if len(cards_list) > per_row:
                    rows.append(cards_list[per_row : per_row * 2])
                row_h = 20 if len(rows) > 1 else 24
                p.setFont(font("mono", 8.3 if len(rows) > 1 else 8.8, bold=True))
                avail_w = r.width() - 24
                for row_cards in rows:
                    step_x = avail_w / max(1, len(row_cards))
                    x = r.left() + 12
                    for hc in row_cards:
                        col = SUIT_COLORS_HEX.get(hc.card.suit, T.IVORY)
                        glyph = SUIT_GLYPHS.get(hc.card.suit, "")
                        lbl = f"{hc.slot_index + 1}:{glyph}{rank_label(hc.card.rank)}"
                        p.setPen(qc(T.GOLD_HI if hc.selected else col))
                        p.drawText(QRectF(x, y, step_x + 4, row_h), flags(A.AlignLeft, A.AlignVCenter), lbl)
                        x += step_x
                    y += row_h
                y += 4
            else:
                p.setFont(font("serif", 8.6))
                p.setPen(qc(T.MIST))
                p.drawText(QRectF(r.left() + 12, y, r.width() - 24, 24), flags(A.AlignLeft, A.AlignVCenter), s.status_text)
                y += 28

            # 核心推荐卡片（自适应剩余高度，突出显示用户选定格式的牌序/牌名）
            y_bot = r.bottom() - 32
            rec_h = max(62.0, y_bot - y - 10.0)
            rec_rect = QRectF(r.left() + 10, y, r.width() - 20, rec_h)
            if s.action_rec is not None:
                rec = s.action_rec
                tone = T.JADE if rec.action == "play" else (T.GOLD if rec.action == "discard" else T.MIST)
                p.fillRect(rec_rect, qc(tone, 30))
                p.setPen(QPen(qc(tone, 185), 1))
                p.drawRect(rec_rect)

                if rec.action == "play":
                    head = f"{'斩杀出牌' if rec.win_now else '推荐出牌'} · {rec.hand_name} · 预计 {rec.estimated_score} 分"
                elif rec.action == "discard":
                    head = f"推荐弃牌 · {rec.discard_summary}"
                else:
                    head = rec.hand_name
                p.setFont(font("serif", 9.0, bold=True))
                p.setPen(qc(tone))
                p.drawText(QRectF(rec_rect.left() + 8, rec_rect.top() + 4, rec_rect.width() - 16, 19), flags(A.AlignLeft, A.AlignVCenter), head)

                target_line = rec.format_targets(self._display_mode)
                p.setFont(font("mono", 10.2, bold=True))
                p.setPen(qc(T.GOLD_HI if rec.action == "play" else T.IVORY))
                p.drawText(QRectF(rec_rect.left() + 8, rec_rect.top() + 24, rec_rect.width() - 16, 22), flags(A.AlignLeft, A.AlignVCenter), target_line or rec.reason)

                if rec_h >= 66.0:
                    p.setFont(font("serif", 7.9))
                    p.setPen(qc(T.MIST))
                    p.drawText(QRectF(rec_rect.left() + 8, rec_rect.bottom() - 20, rec_rect.width() - 16, 17), flags(A.AlignLeft, A.AlignVCenter), rec.reason)
            elif s.shop_rec is not None:
                p.fillRect(rec_rect, qc(T.GOLD, 28))
                p.setPen(QPen(qc(T.GOLD, 185), 1))
                p.drawRect(rec_rect)
                p.setFont(font("serif", 8.8, bold=True))
                p.setPen(qc(T.GOLD_HI))
                p.drawText(rec_rect.adjusted(8, 4, -8, -4), flags(A.AlignLeft, A.AlignVCenter) | Qt.TextFlag.TextWordWrap, s.shop_rec.reason)
            else:
                p.fillRect(rec_rect, qc(T.NAVY, 140))
                p.setPen(QPen(qc(T.GOLD_LO, 130), 1))
                p.drawRect(rec_rect)
                p.setFont(font("serif", 8.6))
                p.setPen(qc(T.MIST))
                p.drawText(rec_rect.adjusted(8, 4, -8, -4), flags(A.AlignCenter) | Qt.TextFlag.TextWordWrap, s.status_text)

            # 底部：52 张记牌器四花色剩余统计
            sc = s.suit_counts or {k: 13 for k in SUITS}
            p.setPen(QPen(qc(T.GOLD_LO, 110), 1))
            p.drawLine(QPointF(r.left() + 10, y_bot - 4), QPointF(r.right() - 10, y_bot - 4))
            p.setFont(font("mono", 8.6))
            p.setPen(qc(T.MIST))
            p.drawText(QRectF(r.left() + 12, y_bot, 92, 22), flags(A.AlignLeft, A.AlignVCenter), f"牌库:{s.deck_remaining:>2}/52")
            sx = r.left() + 108
            for suit in SUITS:
                p.setPen(qc(SUIT_COLORS_HEX[suit]))
                p.drawText(QRectF(sx, y_bot, 64, 22), flags(A.AlignLeft, A.AlignVCenter), f"{SUIT_GLYPHS[suit]}{sc.get(suit, 0):>2}")
                sx += 66

    return _RedvineOverlay()


def _restore_drinks(state: TableState, upgrades: dict[str, tuple[int, float, int]]) -> None:
    """为本帧新建的牌桌或商店状态恢复饮品。固定加成和按等级的加成可同时存在。"""
    for kind, (rumor, cred, levels) in upgrades.items():
        if levels > 0:
            state.apply_drink_upgrade(kind, levels=levels)
        if rumor or cred:
            state.apply_drink_upgrade(kind, add_rumor=rumor, add_cred=cred)


def _result_stats_text(outcomes: list[bool | None]) -> str:
    """本次任务的结果只在内存中聚合，未知结果不混进胜率。"""
    won = outcomes.count(True)
    lost = outcomes.count(False)
    rate = f"{won / (won + lost):.1%}" if won + lost else "暂无"
    return f"已确认 {won} 胜 {lost} 负，未识别 {outcomes.count(None)} 局，已确认胜率 {rate}"


@dataclass
class _RoundHud(TableState):
    """保留本帧有无读到实分，避免拿回退值校准牌型。"""

    score_read: bool = False


def _read_round_hud(
    image: Any,
    ocr: OcrEngine,
    page: RedvinePageResult,
    *,
    last_round: int,
    last_total_rounds: int,
    last_target_score: int,
    last_slots: tuple[int, int, int, int] | None,
    read_speed: bool,
    character_index: int = 0,
    difficulty: int = 0,
    last_actions: tuple[int, int] | None = None,
    known_effects: Sequence[InformantEffect] = (),
    last_my_score: int = 0,
) -> _RoundHud:
    """回合漏读时沿用上一帧。双方分数只能在同一轮内复用，显式读到我方 0 分优先。"""
    profile = round_profile(character_index, difficulty)
    state = _RoundHud(round_index=max(1, last_round), total_rounds=last_total_rounds, target_score=0, my_score=-1,
                      character_index=character_index, plays_left=-1, discards_left=-1,
                      informants_cap=profile.informants_cap, deck_remaining=40 if character_index == 3 else 52)
    if last_slots is not None:
        state.informants_used, state.informants_cap, state.wax_used, state.wax_cap = last_slots
    parse_table_hud(image, ocr, base_state=state, action_lines=page.action_lines, read_speed=read_speed)
    state.score_read = state.my_score >= 0
    if not state.score_read:
        state.my_score = last_my_score if state.round_index == last_round else 0
    if known_effects and state.informants_used == len(known_effects) and state.round_index >= last_round:
        profile = round_profile(character_index, difficulty, known_effects)
    # 0 是合法读数。同轮偶发漏字时不能凭空恢复已消耗的次数。
    before = last_actions if last_actions and state.round_index == last_round else (profile.plays, profile.discards)
    if state.plays_left < 0:
        state.plays_left = before[0]
    if state.discards_left < 0:
        state.discards_left = before[1]
    if state.target_score == 0 and state.round_index == last_round:
        state.target_score = last_target_score
    # 新一轮尚无目标时保留 0，求解器会正常算牌并跳过斩杀判断。
    return state


class RedvineAdvisorSession:
    """100% 纯只读后台算牌参谋会话（绝不调用任何键鼠输入接口）。"""

    def __init__(
        self,
        *,
        on_snapshot: Callable[[AdvisorSnapshot, tuple[int, int, int, int] | None], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        keep_interest: bool = False,
        character_index: int = 0,
        difficulty: int = 0,
        display_mode: str = "both",
        overlay_hwnd_getter: Callable[[], int] | None = None,
        poll_s: float = 0.65,
    ) -> None:
        self._on_snapshot = on_snapshot
        self._on_status = on_status
        self.keep_interest = bool(keep_interest)
        self.display_mode = display_mode if display_mode in ADVISOR_DISPLAY_MODES else "both"
        self._overlay_hwnd_getter = overlay_hwnd_getter
        self.poll_s = max(0.25, float(poll_s))
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.character_index = character_index
        self._character_index = character_index
        self.difficulty = self._difficulty = difficulty
        self._last_actions: tuple[int, int] | None = None
        self._tracker = DeckTracker(character_index=character_index)
        self._last_round = 0
        self._last_total_rounds = 8
        self._last_target_score = 0
        self._last_my_score = 0
        self._last_slot_state: tuple[int, int, int, int] | None = None
        self._last_frame_sig: Any = None
        self._last_snap: AdvisorSnapshot | None = None
        self._last_snap_display: str = self.display_mode
        self._ocr = OcrEngine()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="redvine-advisor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _emit_status(self, text: str) -> None:
        if self._on_status is not None:
            self._on_status(text)

    def _emit_snapshot(self, snap: AdvisorSnapshot, client_phys: tuple[int, int, int, int] | None = None) -> None:
        if self._on_snapshot is not None:
            self._on_snapshot(snap, client_phys)

    def _is_game_or_overlay_foreground(self, info: Any) -> bool:
        if info is not None and info.is_foreground:
            return True
        if self._overlay_hwnd_getter is not None:
            try:
                from svhp.window import get_foreground_window

                ov_hwnd = int(self._overlay_hwnd_getter() or 0)
                if ov_hwnd and get_foreground_window() == ov_hwnd:
                    return True
            except Exception:
                pass
        return False

    def _loop(self) -> None:
        source = None
        current_hwnd = 0
        self._emit_status("参谋运行中（等待游戏窗口）")
        try:
            while not self._stop_evt.is_set():
                wins = find_game_windows(include_minimized=False)
                win = wins[0] if wins else None
                if win is None or not win.is_visible or win.is_minimized:
                    self._emit_snapshot(AdvisorSnapshot(visible=False, status_text="未检测到游戏窗口"))
                    self._stop_evt.wait(1.0)
                    continue

                info = window_info(win.hwnd)
                if info is None or not self._is_game_or_overlay_foreground(info):
                    # 切出游戏自动隐藏浮窗，不遮挡桌面或浏览器
                    self._emit_snapshot(AdvisorSnapshot(visible=False, status_text="游戏未在前台，浮窗已隐藏"))
                    self._stop_evt.wait(0.4)
                    continue

                if source is None or current_hwnd != win.hwnd:
                    if source is not None:
                        source.close()
                    try:
                        source = open_window_source(win.hwnd, prefer="wgc")
                    except Exception:
                        source = open_window_source(win.hwnd, prefer="mss")
                    current_hwnd = win.hwnd

                try:
                    frame = source.grab()
                except BlackFrameError:
                    self._stop_evt.wait(0.4)
                    continue
                except Exception as exc:
                    self._emit_status(f"抓帧异常：{exc}")
                    self._stop_evt.wait(0.8)
                    continue

                snap = self.analyze_frame(frame.image)
                ox, oy = info.client_origin
                cw, ch = info.client_size
                # 传递原始物理客户区，由 UI 主线程按 QScreen 真实 DPI 换算逻辑坐标并夹紧在游戏窗口内
                client_phys = (ox, oy, cw, ch)
                self._emit_snapshot(snap, client_phys)
                self._emit_status(snap.status_text)
                self._stop_evt.wait(self.poll_s)
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
            self._emit_snapshot(AdvisorSnapshot(visible=False, status_text="参谋浮窗已停止"))

    def _compute_frame_sig(self, image: Any) -> Any:
        import cv2

        if image is None or getattr(image, "size", 0) == 0:
            return None
        h, w = image.shape[:2]
        bot = cv2.resize(
            cv2.cvtColor(image[int(h * 0.58) : int(h * 0.96), int(w * 0.22) : int(w * 0.78)], cv2.COLOR_BGR2GRAY),
            (48, 24),
            interpolation=cv2.INTER_AREA,
        )
        top = cv2.resize(
            cv2.cvtColor(image[int(h * 0.05) : int(h * 0.20), int(w * 0.76) : int(w * 0.99)], cv2.COLOR_BGR2GRAY),
            (24, 12),
            interpolation=cv2.INTER_AREA,
        )
        return bot, top

    def _frame_unchanged(self, sig: Any) -> bool:
        """极轻量帧指纹对比：牌桌完全静止（如用户看浮窗思考）时跳过整轮 OCR；哪怕仅 1 张牌选中或变动立即触发刷新。"""
        import numpy as np

        if sig is None or self._last_frame_sig is None or self._last_snap is None:
            return False
        bot, top = sig
        prev_bot, prev_top = self._last_frame_sig
        diff_b = np.abs(bot.astype(np.int16) - prev_bot.astype(np.int16))
        diff_t = np.abs(top.astype(np.int16) - prev_top.astype(np.int16))
        return (
            float(np.mean(diff_b)) < 0.8
            and float(np.count_nonzero(diff_b > 8)) / float(diff_b.size) < 0.002
            and float(np.mean(diff_t)) < 0.8
            and float(np.count_nonzero(diff_t > 8)) / float(diff_t.size) < 0.004
        )

    def analyze_frame(self, image: Any) -> AdvisorSnapshot:
        """纯只读分析单帧图像并返回浮窗快照（含静止帧极速跳过与零重复 OCR 优化）。"""
        if self._character_index != self.character_index or self._difficulty != self.difficulty:
            self._difficulty = self.difficulty
            self._last_actions = None
            self._character_index = self.character_index
            self._tracker.reset_run(character_index=self._character_index)
            self._last_round = 0
            self._last_total_rounds = 8
            self._last_target_score = 0
            self._last_my_score = 0
            self._last_snap = None
            self._last_slot_state = None
        sig = self._compute_frame_sig(image)
        if self._last_snap is not None and self._last_snap.page == "table" and self._frame_unchanged(sig):
            if self._last_snap_display != self.display_mode and self._last_snap.action_rec is not None:
                self._last_snap_display = self.display_mode
                self._last_snap = AdvisorSnapshot(
                    page=self._last_snap.page,
                    visible=self._last_snap.visible,
                    status_text=self._last_snap.action_rec.summary_text(self.display_mode),
                    hand_cards=self._last_snap.hand_cards,
                    action_rec=self._last_snap.action_rec,
                    shop_rec=self._last_snap.shop_rec,
                    suit_counts=self._last_snap.suit_counts,
                    deck_remaining=self._last_snap.deck_remaining,
                    clues=self._last_snap.clues,
                    round_text=self._last_snap.round_text,
                    score_text=self._last_snap.score_text,
                )
            return self._last_snap

        # 只读浮窗不点击重置/排序/倍速按钮，直接关闭其 OCR 提速 ~290ms
        page_res = detect_redvine_page(image, self._ocr, include_tools=False, include_speed=False)
        if page_res.page == "table":
            state = _read_round_hud(
                image,
                self._ocr,
                page_res,
                last_round=self._last_round,
                last_total_rounds=self._last_total_rounds,
                last_target_score=self._last_target_score,
                last_my_score=self._last_my_score,
                last_slots=self._last_slot_state,
                read_speed=False,
                character_index=self._character_index,
                difficulty=self._difficulty,
                last_actions=self._last_actions,
            )
            self._last_actions = (state.plays_left, state.discards_left)
            self._last_total_rounds = state.total_rounds
            self._last_target_score = state.target_score
            self._last_my_score = state.my_score
            self._last_slot_state = (
                state.informants_used,
                state.informants_cap,
                state.wax_used,
                state.wax_cap,
            )
            if state.round_index != self._last_round:
                self._tracker.reset_round()
                self._last_round = state.round_index
            hand_cards = detect_hand_cards(image, ocr=self._ocr)
            cards = [hc.card for hc in hand_cards]
            self._tracker.observe_hand(cards)
            rec = recommend_action(cards, self._tracker, state)
            snap = AdvisorSnapshot(
                page="table",
                visible=True,
                status_text=rec.summary_text(self.display_mode),
                hand_cards=tuple(hand_cards),
                action_rec=rec,
                suit_counts=self._tracker.suit_counts(),
                deck_remaining=min(state.deck_remaining, self._tracker.remaining_count),
                clues=state.clues,
                round_text=f"R{state.round_index}/{state.total_rounds}",
                score_text=f"{state.my_score}/{state.target_score or '?'}",
            )
            # 分数漏读时下次仍要重扫，不能让一次漏字冻结整张牌桌。
            self._last_frame_sig = sig if state.score_read else None
            self._last_snap = snap
            self._last_snap_display = self.display_mode
            return snap

        self._last_snap = None
        self._last_frame_sig = None

        if page_res.page == "shop":
            self._last_target_score = 0
            self._last_my_score = 0
            self._last_actions = None
            offers, clues = parse_shop_offers(image, self._ocr)
            profile = round_profile(self._character_index, self._difficulty)
            fallback = self._last_slot_state or (0, profile.informants_cap, 0, 2)
            self._last_slot_state = parse_shop_slots(image, self._ocr, fallback=fallback) or fallback
            inf_used, inf_cap, wax_used, wax_cap = self._last_slot_state
            st = TableState(
                clues=clues or 0,
                character_index=self._character_index,
                plays_left=profile.plays,
                discards_left=profile.discards,
                informants_used=inf_used,
                informants_cap=inf_cap,
                wax_used=wax_used,
                wax_cap=wax_cap,
            )
            srec = recommend_shop(offers, clues or 0, st, keep_interest=self.keep_interest)
            return AdvisorSnapshot(
                page="shop",
                visible=True,
                status_text=srec.reason,
                shop_rec=srec,
                suit_counts=self._tracker.suit_counts(),
                deck_remaining=self._tracker.remaining_count,
                clues=clues or 0,
                round_text="桌边服务",
            )

        if page_res.page == "round_banner":
            return AdvisorSnapshot(
                page="round_banner",
                visible=True,
                status_text=page_res.reason + "（点击空白继续）",
                suit_counts=self._tracker.suit_counts(),
                deck_remaining=self._tracker.remaining_count,
            )

        if page_res.page == "wax_select":
            return AdvisorSnapshot(
                page="wax_select",
                visible=True,
                status_text="火漆印章选牌中（选牌后点击确认）",
                suit_counts=self._tracker.suit_counts(),
                deck_remaining=self._tracker.remaining_count,
            )

        if page_res.page in ("stage_select", "result_claim", "character_select"):
            self._tracker.reset_round()
            self._last_round = 0
            self._last_total_rounds = 8
            self._last_target_score = 0
            self._last_my_score = 0
            self._last_actions = None
            self._last_slot_state = None

        return AdvisorSnapshot(
            page=page_res.page,
            visible=False,
            status_text=page_res.reason,
            suit_counts=self._tracker.suit_counts(),
            deck_remaining=self._tracker.remaining_count,
        )


_RV_WORLD_HUD_BR = (0.86, 0.78, 0.99, 0.99)
_RV_WORLD_HUD_WORDS = ("功能轮盘", "奔跑", "冲刺", "缓行", "跳跃", "抓取", "观察")


def _is_rv_world_hud(ctx: BotContext, frame: Any, detect_nav_page: Callable[..., Any]) -> bool:
    """兼容室外与室内（酒馆/咖啡馆内右下角为「抓取/观察/奔跑/功能轮盘」）的大世界 HUD 判定。"""
    lines = ctx.read_ocr(frame, roi=_RV_WORLD_HUD_BR)
    hits = sum(1 for w in _RV_WORLD_HUD_WORDS if find_text(lines, [w], min_confidence=0.65) is not None)
    if hits >= 2:
        return True
    return detect_nav_page(frame.image, ctx.ocr).page == "hud"


def _wait_enter_redvine_after_teleport(
    ctx: BotContext,
    detect_nav_page: Callable[..., Any],
    *,
    timeout_s: float = 20.0,
    interact_interval_s: float = 0.70,
    walk_step_s: float = 0.65,
) -> bool:
    """点击大地图「快速移动」后等待传送落地，回到大世界 HUD（兼容室内）后小步向前靠近牌桌并按 F 进入。"""
    deadline = ctx._clock() + max(1.0, float(timeout_s))
    last_interact_t = -1e9
    saw_hud = False
    walk_steps = 0
    f_presses = 0
    while True:
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            if ctx._clock() >= deadline:
                raise TaskTimeoutError(f"快速移动传送超时（持续黑屏过场 {timeout_s:.1f}s）")
            ctx.sleep(0.35)
            continue

        rv_page = detect_redvine_page(frame.image, ctx.ocr, include_tools=False, include_speed=False)
        if rv_page.page != "unknown":
            return True

        now = ctx._clock()
        if _is_rv_world_hud(ctx, frame, detect_nav_page):
            saw_hud = True
            if now - last_interact_t >= interact_interval_s:
                # 首次先尝试就地按 F；若未进本则按前方「红藤秘弈」路标微调朝向并小步向前靠近牌桌再按 F
                if f_presses > 0:
                    beacon = ctx.find_text(["红藤秘弈"], frame=frame, roi=REDVINE_ROIS["world_beacon"], min_confidence=0.60)
                    if beacon is not None:
                        nx = beacon.center[0] / float(max(1, frame.image.shape[1]))
                        if nx < 0.42:
                            ctx.hold_key("a", 0.22, cooldown_s=0.05)
                        elif nx > 0.58:
                            ctx.hold_key("d", 0.22, cooldown_s=0.05)
                    ctx.hold_key("w", walk_step_s, cooldown_s=0.08)
                    walk_steps += 1
                ctx.press("f", cooldown_s=0.35)
                f_presses += 1
                last_interact_t = ctx._clock()

        if now >= deadline:
            reason = (
                f"已传送回大世界 HUD，前进 {walk_steps} 步、按 F {f_presses} 次后仍未检测到红藤秘弈界面"
                if saw_hud
                else "未检测到传送落地（HUD）或红藤秘弈界面"
            )
            raise TaskTimeoutError(f"快速移动进入红藤秘弈超时（{timeout_s:.1f}s）：{reason}")
        ctx.sleep(0.35)


def _navigate_from_world(ctx: BotContext, cfg: RedvineConfig, *, teleport_timeout_s: float = 18.0) -> bool:
    """从室外/室内大世界 HUD、Esc 菜单或大地图侧栏「快速移动」页自动导航至「红藤秘弈」。"""
    from svhp.tasks.nav import detect_page, open_menu

    frame = ctx.grab()
    # 1) 重试场景：若已停在大地图且右侧详情栏可见「快速移动」，直接接管传送
    teleport_hit = ctx.find_text(["快速移动"], frame=frame, roi=REDVINE_ROIS["map_teleport"])
    if teleport_hit is not None:
        ctx.click_match(teleport_hit, frame, cooldown_s=0.6)
        if ctx.dry_run:
            ctx.press("f")
            return True
        return _wait_enter_redvine_after_teleport(ctx, detect_page, timeout_s=teleport_timeout_s)

    nav_state = detect_page(frame.image, ctx.ocr)
    in_hud = nav_state.page == "hud" or (nav_state.page != "menu" and _is_rv_world_hud(ctx, frame, detect_page))
    if nav_state.page != "menu" and not in_hud:
        return False

    # 2) 若已在大世界且面前可见「红藤秘弈」3D 浮标/交互提示，直接就地走近按 F 进本（免重复开菜单传送）
    if in_hud:
        nearby = ctx.find_text(["红藤秘弈"], frame=frame, roi=REDVINE_ROIS["world_beacon"], min_confidence=0.65)
        if nearby is not None:
            log.info("[红藤] 检测到已身处红藤秘弈牌桌附近，直接走近按 F 进本")
            if ctx.dry_run:
                ctx.press("f")
                return True
            return _wait_enter_redvine_after_teleport(ctx, detect_page, timeout_s=teleport_timeout_s)

        if nav_state.page == "hud":
            open_menu(ctx)
        elif ctx.dry_run:
            ctx.press("esc")
        else:
            # 室内大世界 HUD 按 ESC 打开菜单
            ctx.press("esc")
            ctx.wait_for(
                lambda f: r if (r := detect_page(f.image, ctx.ocr)).page == "menu" else None,
                timeout_s=4.5,
                poll_s=0.35,
                desc="Esc 菜单页",
            )

    # Esc 菜单 -> 城中动向 -> 万能事务 -> 红藤秘弈 -> 快速移动
    steps = (
        ("城中动向", (0.12, 0.32, 0.48, 0.65)),
        ("万能事务", REDVINE_ROIS["activity_list"]),
        ("红藤秘弈", REDVINE_ROIS["activity_list"]),
        ("快速移动", REDVINE_ROIS["map_teleport"]),
    )
    for label, roi in steps:
        ctx.check_stop()
        if ctx.dry_run:
            log.info("[演练] 计划导航点击「%s」", label)
            continue
        ctx.click_text(label, roi=roi, timeout_s=8.0)
        ctx.sleep(0.9)

    if ctx.dry_run:
        ctx.press("f")
        return True

    return _wait_enter_redvine_after_teleport(ctx, detect_page, timeout_s=teleport_timeout_s)


def _click_ref_point(ctx: BotContext, frame: Any, x: float, y: float, label: str, *, cooldown_s: float = 0.2) -> tuple[int, int]:
    """统一通过 MatchResult + click_match 执行参考画布点击（复用前台守卫、坐标映射与日志）。"""
    ix, iy = int(round(x)), int(round(y))
    m = MatchResult(label=label, confidence=1.0, center=(ix, iy), rect=(ix, iy, ix, iy), source="redvine")
    return ctx.click_match(m, frame, cooldown_s=cooldown_s)


def _sync_select_cards(
    ctx: BotContext,
    frame: Any,
    hand_cards: list[HandCard],
    target_indices: tuple[int, ...],
    buttons: dict[str, MatchResult],
) -> None:
    """按目标槽位点击选中牌（比对当前 selected 态避免重复反选）。"""
    target_set = set(target_indices)
    currently_selected = {i for i, hc in enumerate(hand_cards) if hc.selected}

    # 若有多余误选牌且存在「重置」按钮，一键重置最稳妥
    extra_selected = currently_selected - target_set
    if extra_selected and "reset" in buttons:
        ctx.click_match(buttons["reset"], frame, cooldown_s=0.28)
        currently_selected = set()
    elif extra_selected:
        for i in sorted(extra_selected):
            ctx.check_stop()
            cx, cy = hand_cards[i].center
            _click_ref_point(ctx, frame, cx, cy, f"取消选中第{i + 1}张", cooldown_s=0.22)

    for i in sorted(target_set - currently_selected):
        ctx.check_stop()
        if i >= len(hand_cards):
            continue
        cx, cy = hand_cards[i].center
        _click_ref_point(ctx, frame, cx, cy, f"选中第{i + 1}张({hand_cards[i].card.label})", cooldown_s=0.24)


def _select_and_verify_cards(
    ctx: BotContext,
    frame: Any,
    hand_cards: list[HandCard],
    target_indices: tuple[int, ...],
    buttons: dict[str, MatchResult],
    *,
    hand_roi: tuple[float, float, float, float],
    expected_count: int | None = None,
) -> bool:
    """选牌并在实机下通过纯像素上移检测核实选中态（防漏点把 5 张同花打成 4 张散证）。"""
    _sync_select_cards(ctx, frame, hand_cards, target_indices, buttons)
    if ctx.dry_run or not target_indices:
        return True

    target_slots = {hand_cards[i].slot_index for i in target_indices if i < len(hand_cards)}
    ctx.sleep(0.25)
    try:
        chk_frame = ctx.grab()
    except BlackFrameError:
        return True

    slots = detect_card_slots(chk_frame.image, roi=hand_roi, expected_count=expected_count)
    # 若分割槽位数异常（如覆盖不了最大目标槽位），宁可信任刚执行的点击也绝不乱点重置清牌
    if not slots or (target_slots and max(target_slots) >= len(slots)):
        return True
    actual_selected = {idx for idx, s in enumerate(slots) if s[3]}
    if actual_selected == target_slots:
        return True

    # 精细纠偏 1 次：
    # - 仅多选 1 张时只点取消那 1 张，绝不暴力点击「重置」把已经选好的 4~5 张大牌全部放下！
    # - 仅在真正误选 >= 2 张非目标牌时才使用「重置」清盘重选；
    # - 发现漏选时直接补点漏掉的槽位。
    log.info("[红藤] 选牌核验发现偏差（期望槽位 %s，实际弹起 %s），执行精确纠偏", sorted(target_slots), sorted(actual_selected))
    extra = actual_selected - target_slots
    if len(extra) >= 2 and "reset" in buttons:
        ctx.click_match(buttons["reset"], chk_frame, cooldown_s=0.35)
        actual_selected = set()
        # 重置后牌会从弹起高度落回桌面（y 变化 ~67px），必须重新抓帧刷新槽位坐标，绝不复用旧弹起坐标补选
        try:
            reset_frame = ctx.grab()
            reset_slots = detect_card_slots(reset_frame.image, roi=hand_roi, expected_count=expected_count)
            if reset_slots and (not target_slots or max(target_slots) < len(reset_slots)):
                chk_frame = reset_frame
                slots = reset_slots
        except BlackFrameError:
            pass
    elif extra:
        for s_idx in sorted(extra):
            if s_idx < len(slots):
                rx0, ry0, rx1, ry1 = slots[s_idx][0]
                _click_ref_point(ctx, chk_frame, (rx0 + rx1) / 2, (ry0 + ry1) / 2, f"纠偏取消槽位{s_idx + 1}", cooldown_s=0.22)
        actual_selected -= extra

    for s_idx in sorted(target_slots - actual_selected):
        if s_idx < len(slots):
            rx0, ry0, rx1, ry1 = slots[s_idx][0]
            _click_ref_point(ctx, chk_frame, (rx0 + rx1) / 2, (ry0 + ry1) / 2, f"纠偏补选槽位{s_idx + 1}", cooldown_s=0.24)

    ctx.sleep(0.25)
    try:
        chk2 = ctx.grab()
        slots2 = detect_card_slots(chk2.image, roi=hand_roi, expected_count=expected_count)
        if slots2 and (not target_slots or max(target_slots) < len(slots2)):
            final_selected = {idx for idx, s in enumerate(slots2) if s[3]}
            return final_selected == target_slots
    except BlackFrameError:
        pass
    return True


def _pick_wax_target_indices(
    hand_cards: list[HandCard],
    need_cards: int,
    target_mode: str,
    target_suit: str | None,
    *,
    preferred_indices: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """根据火漆效果策略挑选要施加印记/改造/摧毁的手牌下标。"""
    if need_cards <= 0 or len(hand_cards) < need_cards:
        return ()
    pref_set = set(preferred_indices)
    # 排除本身已是无面混沌牌的槽位（避免重复把混沌/改色/正面印记浪费在混沌牌上）
    regular_idxs = [i for i in range(len(hand_cards)) if not hand_cards[i].card.is_stone]
    idxs = regular_idxs if len(regular_idxs) >= need_cards else list(range(len(hand_cards)))

    if target_mode == "lowest":
        # 摧毁/混沌转化：严格避开本手即将打出的核心牌，专挑最低点数废牌变废为宝或精简牌库
        idxs.sort(key=lambda i: (i in pref_set, hand_cards[i].card.rank))
    elif target_mode == "hold_keep":
        # 留手触发印记（如蛰伏 ×1.5）：严格避开本手即将打出的核心牌，贴在留手的中低点数牌上避免下一秒被打出
        idxs.sort(key=lambda i: (i in pref_set, hand_cards[i].card.rank))
    elif target_mode == "non_suit" and target_suit is not None:
        # 改花色凑同花：优先改造非目标花色且不在当前强牌核心内的牌，同条件优先高点数让同花分更高
        idxs.sort(key=lambda i: (hand_cards[i].card.suit == target_suit, -hand_cards[i].card.rank))
    else:
        # 打出计分强化印记（愉悦/加传闻/加可信度）：优先贴在本手即将打出的最强组合核心牌上，立竿见影打出吃满加成
        idxs.sort(key=lambda i: (i in pref_set, hand_cards[i].card.rank), reverse=True)
    return tuple(sorted(idxs[:need_cards]))


def _should_use_wax_now(
    inst: WaxInstruction,
    hand_cards: Sequence[HandCard],
    rec: ActionRecommendation | None,
    *,
    clues: int = 0,
    round_index: int = 1,
    total_rounds: int = 12,
) -> bool:
    """结合火漆真实效果与当前手牌规划择机使用：
    - 线索加倍（溢流）：存够 >=15 线索再一键翻倍（或临近尾关且 >=6 线索）；
    - 永久染色（最多 3 张）：松绑为永久改牌库模式，有足够非目标花色杂牌即果断染色并腾空火漆槽；
    - 留手触发（蛰伏/挟持）：贴给不打出的留手牌并受本回合保护；
    - 打出强化（愉悦/献身/重啸等）：仅在即将出牌时贴给即将打出的核心牌，绝不贴完被弃。
    """
    if not inst.usable:
        return False
    need = inst.need_cards
    if need > len(hand_cards):
        return False

    if inst.effect_kind == "clue_double":
        # 线索翻倍火漆绝不在 0~5 线索时浪费，存到 >=15 线索（或尾关 >=6 线索）再触发收益最大化
        if clues >= 15:
            return True
        return total_rounds > 0 and round_index >= max(1, total_rounds - 1) and clues >= 6

    if need <= 0:
        return True

    if inst.effect_kind == "suit_convert" and inst.target_suit is not None:
        # 永久染色改牌库策略：只要手牌中存在非目标花色的常规牌（且不会拆散已成型的四条/葫芦/同花顺），
        # 就果断永久染色把牌库越染越纯，同时立刻腾出火漆槽位继续购入新火漆！
        if rec is not None and rec.hand_type in ("flush_five", "flush_house", "five_of_a_kind", "straight_flush", "four_of_a_kind", "full_house"):
            return False
        cur_other = sum(1 for hc in hand_cards if not hc.card.is_stone and hc.card.suit != inst.target_suit)
        return cur_other >= min(need, 2)

    if inst.effect_kind == "destroy":
        non_core = len(hand_cards) - (len(rec.indices) if (rec is not None and rec.action == "play") else 0)
        return non_core >= need or (rec is not None and rec.action == "discard")

    if inst.effect_kind == "stone_transform":
        if rec is None or rec.action != "play":
            return False
        non_core = [i for i in range(len(hand_cards)) if i not in set(rec.indices) and not hand_cards[i].card.is_stone]
        return len(non_core) >= need

    if inst.effect_kind == "hold_buff":
        if rec is None or rec.action != "play":
            return False
        non_play = [i for i in range(len(hand_cards)) if i not in set(rec.indices) and not hand_cards[i].card.is_stone]
        return len(non_play) >= need

    if rec is not None and rec.action != "play":
        return False
    return True


def _try_use_wax_seals(
    ctx: BotContext,
    state: TableState,
    *,
    hand_cards: Sequence[HandCard] = (),
    rec: ActionRecommendation | None = None,
) -> WaxInstruction | None:
    """点击右侧已持有的火漆印章，读懂效果并择机触发「使用」；返回已触发的 WaxInstruction 供 wax_select 页面精准选牌。"""
    if state.wax_used <= 0:
        return None
    slot_points = compute_wax_slot_points(state.wax_used)
    for pt in slot_points:
        ctx.check_stop()
        ctx.click_norm(*pt, cooldown_s=0.35)
        try:
            pop_frame = ctx.grab()
        except BlackFrameError:
            break
        name, desc, use_btn, _sell_btn = parse_wax_popup(pop_frame.image, ctx.ocr)
        if use_btn is not None:
            inst = parse_wax_instruction(name, desc)
            # 当手牌上下文存在时，严格按效果择机使用；时机不合适则收起弹窗留待更好时机
            if hand_cards and not _should_use_wax_now(
                inst,
                hand_cards,
                rec,
                clues=state.clues,
                round_index=state.round_index,
                total_rounds=state.total_rounds,
            ):
                log.info(
                    "[红藤] 火漆印章「%s」(类型=%s) 当前时机不佳（计划=%s，线索=%d），暂保留不使用",
                    name or "未知",
                    inst.effect_kind,
                    rec.action if rec is not None else "unknown",
                    state.clues,
                )
                ctx.click_norm(0.50, 0.25, cooldown_s=0.2)
                continue
            log.info(
                "[红藤] 点击使用火漆印章「%s」（类型=%s，需选牌 %d 张，策略=%s）",
                name or "未知",
                inst.effect_kind,
                inst.need_cards,
                inst.target_mode,
            )
            ctx.click_match(use_btn, pop_frame, cooldown_s=0.65)
            return inst
        if name or desc:
            # 按钮不可用时收起弹窗，尝试下一个槽位
            ctx.click_norm(0.50, 0.25, cooldown_s=0.2)
    return None


# 知情者竖排拖拽过冲量（归一化画面高度，约 35px ≈ 0.58 个槽位步长），
# 克服 UE5 列表拖拽阻尼与换位中线阈值，防止拖到目标中心力度不够而弹回原槽
INFORMANT_DRAG_OVERSHOOT_Y: float = 0.032


def _compute_informant_drag_target(
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    *,
    overshoot_y: float = INFORMANT_DRAG_OVERSHOOT_Y,
) -> tuple[float, float]:
    """根据拖拽方向对目标槽位追加过冲偏移（上拖再往上多拉半格、下拖再往下多拉半格），并安全夹紧。"""
    tx, ty = float(p_to[0]), float(p_to[1])
    if ty < p_from[1]:
        ty = max(0.138, ty - abs(overshoot_y))
    elif ty > p_from[1]:
        ty = min(0.585, ty + abs(overshoot_y))
    return (tx, round(ty, 4))


def _drag_ref_norm(
    ctx: BotContext,
    frame: Any,
    p0: tuple[float, float],
    p1: tuple[float, float],
    label: str,
    *,
    duration_s: float = 0.65,
    steps: int = 26,
    grab_hold_s: float = 0.12,
    drop_hold_s: float = 0.24,
    cooldown_s: float = 0.45,
) -> None:
    """将 1920×1080 归一化起止坐标映射到屏幕并执行高可靠鼠标拖动（支持 F8 急停与 DryRunInput 演练记录）。

    实机 UE5 列表拖拽需要“按住抓稳 -> 缓动越过中线 -> 终点悬停等让位吸附 -> 松手”，
    避免普通线性快拖因力度/停留不足导致松手后弹回原位。
    """
    ctx._guard_live_input()
    f = frame or ctx.last_frame or ctx.grab()
    sx0, sy0 = f.transform.norm_to_screen(p0[0], p0[1])
    sx1, sy1 = f.transform.norm_to_screen(p1[0], p1[1])
    mode = "演练" if ctx.dry_run else "实机"
    log.info(
        "[%s] 拖动 %s norm=(%.3f,%.3f)->(%.3f,%.3f) screen=(%d,%d)->(%d,%d)",
        mode,
        label,
        p0[0],
        p0[1],
        p1[0],
        p1[1],
        sx0,
        sy0,
        sx1,
        sy1,
    )
    if (
        not ctx.dry_run
        and hasattr(ctx.input, "_ensure_front")
        and hasattr(ctx.input, "_move")
        and hasattr(ctx.input, "_send")
    ):
        from svhp.input import _INPUT, _INPUT_MOUSE, _MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP, _MOUSEINPUT

        n = max(8, int(steps))
        step_sleep = max(0.010, float(duration_s) / n)
        ctx.input._ensure_front()
        ctx.input._move(sx0, sy0)
        ctx.sleep(0.08)
        ctx.input._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0)))
        try:
            # 1) 按住左键停顿抓稳，让 UE5 识别进入拖拽态
            ctx.sleep(max(0.05, float(grab_hold_s)))
            # 2) 平滑分步拖至带过冲的目标位置（逐帧检测 F8 急停）
            for i in range(1, n + 1):
                ctx.check_stop()
                t = i / n
                # 轻度缓出曲线：起步稳健越过死区，后段从容推入目标卡槽
                eased = 1.0 - (1.0 - t) * (1.0 - t) * 0.35 - (1.0 - t) * 0.65
                cx = int(round(sx0 + (sx1 - sx0) * eased))
                cy = int(round(sy0 + (sy1 - sy0) * eased))
                ctx.input._move(cx, cy)
                ctx.sleep(step_sleep)
            # 3) 到达终点后微移 2px 刷新 Slate OnDragOver 并悬停，等列表完成让位吸附后再松手
            ctx.input._move(sx1, sy1 + (-2 if sy1 < sy0 else 2))
            ctx.sleep(max(0.08, float(drop_hold_s) * 0.5))
            ctx.input._move(sx1, sy1)
            ctx.sleep(max(0.08, float(drop_hold_s) * 0.5))
        finally:
            ctx.input._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0)))
    else:
        ctx.input.drag(sx0, sy0, sx1, sy1, duration_s=duration_s, steps=steps)

    if cooldown_s > 0 and not ctx.dry_run:
        ctx.sleep(cooldown_s)


def _reorder_informants_by_priority(
    ctx: BotContext,
    frame: Any,
    effects: list[InformantEffect],
    slot_points: Sequence[tuple[float, float]] | None = None,
    *,
    in_shop: bool = False,
) -> tuple[list[InformantEffect], int]:
    """按「纯传闻/辅助 -> +可信度加算 -> 复合乘算 -> 纯独立/成长乘算」顺序自动拖动重排左侧知情者。

    确保从上到下依次结算时先把可信度加满，再吃独立乘算（(基础+加算)×乘算 远大于 基础×乘算+加算）。
    自动按实际数量 ``len(effects)`` 生成动态叠瓦槽位坐标（完美兼容 5/6/7/8+ 任意槽位数）。
    返回 ``(重排后的效果列表, 实际执行拖动次数)``。
    """
    pts = list(slot_points) if slot_points is not None else compute_informant_slot_points(len(effects), in_shop=in_shop)
    n = min(len(effects), len(pts))
    if n < 2:
        return list(effects), 0
    cur = list(effects[:n])
    moves = plan_informant_reorder_moves(cur)
    if not moves:
        return list(effects), 0

    # 按实际相邻槽位步长动态缩放过冲量，避免 >=6 槽压缩时过冲冲错两格或 <=5 槽力度不足
    avg_step = abs(pts[-1][1] - pts[0][1]) / float(max(1, n - 1))
    dyn_overshoot = max(0.022, min(0.036, avg_step * 0.56))

    for f_idx, t_idx in moves:
        ctx.check_stop()
        card_name = cur[f_idx].name or f"槽位{f_idx + 1}"
        p_from = pts[f_idx]
        p_to = _compute_informant_drag_target(p_from, pts[t_idx], overshoot_y=dyn_overshoot)
        log.info(
            "[红藤] 自动拖动排序知情者（加算在前、乘算在后）：将「%s」从槽位 %d 拖至槽位 %d（共 %d 槽，过冲 %.3f）",
            card_name,
            f_idx + 1,
            t_idx + 1,
            n,
            dyn_overshoot,
        )
        _drag_ref_norm(ctx, frame, p_from, p_to, f"知情者排序:{card_name}({f_idx + 1}->{t_idx + 1})")
        moved = cur.pop(f_idx)
        cur.insert(t_idx, moved)

    return cur + list(effects[n:]), len(moves)


def _merge_informant_scan(
    previous: Sequence[InformantEffect], observed: dict[int, InformantEffect], count: int,
) -> list[InformantEffect]:
    """仅在槽位数及已读名称都吻合时，沿用本局漏读的已知卡，避免把后续槽位整体前移。"""
    if (not observed or len(previous) != count or any(
        not 0 <= slot < count or not current.name or current.name != previous[slot].name
        for slot, current in observed.items()
    )):
        return [observed[i] for i in sorted(observed)]
    result = list(previous)
    for slot, current in observed.items():
        if current.raw_text.strip() or not previous[slot].raw_text.strip():
            result[slot] = current
    return result


def _scan_and_prune_informants(
    ctx: BotContext,
    state: TableState,
    *,
    allow_sell: bool = True,
    reorder: bool = True,
    in_shop: bool = False,
) -> tuple[list[InformantEffect], bool]:
    """扫描左侧已持有知情者实时弹窗效果供算牌使用；满槽时安全出售 1 张低效普通卡腾位，并自动将乘算卡拖至底部。"""
    count = max(0, min(12, int(state.informants_used)))
    if count <= 0:
        return [], False
    slot_points = compute_informant_slot_points(count, in_shop=in_shop)

    scanned: list[tuple[int, InformantEffect, str, float]] = []
    last_frame = ctx.last_frame
    for slot_idx in range(count):
        ctx.check_stop()
        pt = slot_points[slot_idx]
        ctx.click_norm(*pt, cooldown_s=0.36)
        try:
            pop_frame = ctx.grab()
            last_frame = pop_frame
        except BlackFrameError:
            break
        name, rarity, desc, _sell_btn = parse_informant_popup(pop_frame.image, ctx.ocr, in_shop=in_shop)
        if not name and not desc:
            log.info("[红藤] 扫描知情者 %d/%d：弹窗未检出文字，跳过该槽", slot_idx + 1, count)
            continue
        eff = parse_informant_effect(name, desc)
        val = score_owned_informant(eff, rarity_text=rarity)
        log.info(
            "[红藤] 扫描知情者 %d/%d：「%s」(%s) 层级=%d 评=%.1f",
            slot_idx + 1,
            count,
            eff.name or "未知",
            rarity or "普通",
            informant_order_priority(eff)[0],
            val,
        )
        scanned.append((slot_idx, eff, rarity, val))

    sold = False
    # 满槽 (5/5 或 6/6) 时，优先出售 1 张低效普通过渡知情者腾出活槽接乘算神卡（绝不卖乘算/成长/至高/稀有/宿命）
    if (
        allow_sell
        and scanned
        and state.informants_used >= state.informants_cap
        and state.clues >= 4
    ):
        candidates = [
            item
            for item in scanned
            if item[1].mult_cred <= 1.0
            and not any(tok in item[2] for tok in ("至高", "稀有", "史诗", "传说"))
            and "宿命" not in item[1].raw_text
            and not any(
                kw in item[1].raw_text
                for kw in (
                    "每次", "每回合", "永久", "叠加", "成长", "额外触发", "再次触发", "重新触发",
                    "4张传闻组成", "视作同花色", "相隔一个点数", "都会被计分", "视为人物",
                    "获得x", "获得×", "等级总和", "少1张",
                )
            )
            and item[3] < 5.5
        ]
        if candidates:
            weakest = min(candidates, key=lambda x: x[3])
            w_idx, w_eff, w_rar, w_val = weakest
            ctx.click_norm(*slot_points[w_idx], cooldown_s=0.32)
            try:
                sell_frame = ctx.grab()
                last_frame = sell_frame
            except BlackFrameError:
                sell_frame = None
            if sell_frame is not None:
                _, _, _, sell_btn = parse_informant_popup(sell_frame.image, ctx.ocr, in_shop=in_shop)
                if sell_btn is not None:
                    log.info(
                        "[红藤] 知情者满槽 (%d/%d)，出售低效%s知情者「%s」(评分 %.1f) 腾位",
                        state.informants_used,
                        state.informants_cap,
                        w_rar or "普通",
                        w_eff.name,
                        w_val,
                    )
                    ctx.click_match(sell_btn, sell_frame, cooldown_s=0.55)
                    scanned = [item for item in scanned if item[0] != w_idx]
                    sold = True

    if not sold:
        # 先收起知情者弹窗，避免遮挡拖动与牌桌
        ctx.click_norm(0.50, 0.25, cooldown_s=0.22)

    effects = [item[1] for item in scanned]
    complete = len(effects) == count - int(sold)
    if not sold and not in_shop and not allow_sell:
        effects = _merge_informant_scan(state.informants, {i: e for i, e, _, _ in scanned}, count)
    # 扫描完整（每张槽位均被成功读取）且 >=2 张知情者时，按当前最新槽位数动态算坐标并把乘算卡拖至下方最晚结算位置
    if reorder and len(effects) >= 2 and complete:
        effects, drag_cnt = _reorder_informants_by_priority(ctx, last_frame, effects, in_shop=in_shop)
        if drag_cnt > 0:
            # 拖动完成后轻点空白处收起可能弹出的卡片详情浮层
            ctx.click_norm(0.50, 0.25, cooldown_s=0.20)

    return effects, sold


def _try_swap_weak_informant_in_shop(
    ctx: BotContext,
    state: TableState,
    *,
    target_offer_name: str,
    target_offer_score: float,
) -> tuple[list[InformantEffect] | None, bool]:
    """商店内现卖现买（以旧换新）：扫描商店左侧在场知情者，若存在明显低权重的可卖旧卡，当场点击「出售」腾位+回血！"""
    count = max(0, min(12, int(state.informants_used)))
    if count <= 0:
        return None, False
    slot_points = compute_informant_slot_points(count, in_shop=True)
    scanned: list[tuple[int, InformantEffect, str, float, bool]] = []

    for slot_idx in range(count):
        ctx.check_stop()
        ctx.click_norm(*slot_points[slot_idx], cooldown_s=0.36)
        try:
            pop_frame = ctx.grab()
        except BlackFrameError:
            break
        name, rarity, desc, sell_btn = parse_informant_popup(pop_frame.image, ctx.ocr, in_shop=True)
        if not name and not desc:
            continue
        eff = parse_informant_effect(name, desc)
        can_sell, owned_val = should_sell_for_shop_upgrade(eff, rarity, target_offer_score)
        can_sell = can_sell and (sell_btn is not None)
        scanned.append((slot_idx, eff, rarity, owned_val, can_sell))

    candidates = [item for item in scanned if item[4]]
    if not candidates:
        # 没有可卖的更弱旧卡，收起弹窗以免挡住商店操作
        ctx.click_norm(0.50, 0.20, cooldown_s=0.22)
        return ([item[1] for item in scanned] if scanned else None), False

    weakest = min(candidates, key=lambda x: x[3])
    w_idx, w_eff, w_rar, w_val, _ = weakest
    ctx.click_norm(*slot_points[w_idx], cooldown_s=0.36)
    try:
        sell_frame = ctx.grab()
    except BlackFrameError:
        return [item[1] for item in scanned], False
    _, _, _, sell_btn = parse_informant_popup(sell_frame.image, ctx.ocr, in_shop=True)
    if sell_btn is None:
        ctx.click_norm(0.50, 0.20, cooldown_s=0.22)
        return [item[1] for item in scanned], False

    log.info(
        "[红藤] 商店以旧换新：发现更高权重知情者「%s」(评 %.1f)，当场出售%s旧卡「%s」(评 %.1f) 腾位换代！",
        target_offer_name,
        target_offer_score,
        w_rar or "普通",
        w_eff.name,
        w_val,
    )
    ctx.click_match(sell_btn, sell_frame, cooldown_s=0.60)
    remaining = [item[1] for item in scanned if item[0] != w_idx]
    return remaining, True


def _select_difficulty(ctx: BotContext, frame: Any, difficulty: int) -> None:
    """在关卡选择页点击左侧目标难度（I~VIII）。

    实机中 I~VIII 竖排在左侧 x≈0.086 且罗马数字（如 II/V/VIII）常被 OCR 漏识或误识，
    优先在目标行附近使用 OCR 命中，否则直接回退实测等差坐标 STAGE_DIFFICULTY_POINTS 精准点击。
    """
    diff = max(1, min(8, int(difficulty)))
    roman = DIFFICULTY_ROMAN[diff - 1]
    nx, ny = STAGE_DIFFICULTY_POINTS[diff - 1]
    h, w = frame.image.shape[:2]

    lines = ctx.ocr.read(frame.image, roi=REDVINE_ROIS["stage_difficulties"])
    hit = find_text(lines, [roman], min_confidence=0.60, exact=True)
    # 仅当 OCR 命中 y 落在目标难度行附近 (±0.055) 时采用，防止把误识成 'III' 的 II 行点错
    if hit is not None and abs(hit.center[1] / float(max(1, h)) - ny) <= 0.055:
        ctx.click_match(hit, frame, cooldown_s=0.5)
    else:
        _click_ref_point(ctx, frame, nx * w, ny * h, f"选择难度 {roman}", cooldown_s=0.5)


def run_redvine(
    ctx: BotContext,
    config: RedvineConfig | None = None,
    *,
    rank_matcher: RankMatcherFn | None = None,
    max_steps: int = 2400,
    single_step: bool | None = None,
) -> str:
    """「红藤秘弈」全自动纯视觉任务入口（接入 BotContext 与 F8 急停）。"""
    cfg = (config or RedvineConfig()).normalized()
    one_shot = bool(ctx.dry_run) if single_step is None else bool(single_step)
    if not one_shot:
        log.info(
            "[红藤] 全自动竞秘已启动（起步：%s），正在识别当前游戏画面...",
            "大世界自动导航 / 局内接管" if cfg.entry_mode == "world" else "仅局内接管",
        )
    ctx.wait_foreground(timeout_s=8.0)

    active_character_index = int(cfg.character_index)
    tracker = DeckTracker(character_index=active_character_index)
    calibrator = ScoreCalibrator()
    # 记录最近一次出牌用于下一帧实测得分闭环自校准：(round_index, hand_type, raw_pred_score, score_before)
    pending_score_check: tuple[int, str, int, int | None] | None = None
    score_retries = 0
    last_actions: tuple[int, int] | None = None
    pending_move = None
    # 记录本局商店购入的饮品牌型强化：hand_type -> (bonus_rumor, bonus_cred, levels)
    run_drink_upgrades: dict[str, tuple[int, float, int]] = {}
    counted_shop_drinks: set[tuple[int, int, str]] = set()
    # 记录本局已持有知情者词条（商店购入即记 + 满槽扫描同步），零额外耗时注入牌桌算牌与商店流派协同
    run_owned_informants: list[InformantEffect] = []
    counted_shop_informants: set[tuple[int, int, str]] = set()
    shop_rerolled_round = -1
    shop_rerolls_in_round = 0
    shop_swaps_in_round = 0
    informant_synced_once = False
    informant_order_dirty = False
    last_sorted_informant_count = 0
    last_round = 0
    last_total_rounds = 8
    last_target_score = 0
    last_my_score = 0
    round_max_plays = round_profile(active_character_index, cfg.difficulty).plays
    last_slot_state: tuple[int, int, int, int] | None = None
    wax_attempts_round = -1
    wax_attempts_count = 0
    wax_select_stuck = 0
    pending_wax_inst: WaxInstruction | None = None
    pending_insignia = None
    round_protected_play_keys: set[tuple[int, str]] = set()
    round_hold_keys: set[tuple[int, str]] = set()
    informant_prune_last_round = -99
    select_verify_retries = 0
    speed_bumped = False
    cached_reset_btn: MatchResult | None = None
    world_nav_attempted = False
    low_hand_retries = 0
    current_char_total = max_difficulty_for_character(cfg.character_index)
    current_difficulty = min(cfg.difficulty, current_char_total)
    target_char_reached = cfg.character_index == 0
    advance_switch_char = False
    char_scan_steps = 0
    char_locked_retries = 0
    completed_runs = 0
    cleared_runs = 0
    outcomes: dict[tuple[int, int], list[bool | None]] = {}
    result_counted = False
    claimed_runs = 0
    skipped_runs = 0
    pending_result_claim_done = False
    pending_result_victory: bool | None = None
    pending_result_tag = ""
    actions_taken = 0

    def _reset_run_state() -> None:
        """统一清空单局所有跨回合追踪状态（含永久改牌库、得分自校准、知情者与饮品），根绝重开状态污染。"""
        nonlocal shop_rerolled_round, shop_rerolls_in_round, shop_swaps_in_round, informant_synced_once
        nonlocal informant_order_dirty, last_sorted_informant_count
        nonlocal last_round, last_total_rounds, last_target_score, round_max_plays, last_slot_state
        nonlocal last_actions, pending_move, last_my_score, score_retries
        nonlocal wax_attempts_round, wax_attempts_count, wax_select_stuck, pending_wax_inst, pending_insignia
        nonlocal informant_prune_last_round, select_verify_retries, speed_bumped, pending_score_check
        tracker.reset_run(character_index=active_character_index)
        calibrator.reset()
        pending_score_check = None
        last_actions = pending_move = None
        score_retries = last_my_score = 0
        run_drink_upgrades.clear()
        counted_shop_drinks.clear()
        run_owned_informants.clear()
        counted_shop_informants.clear()
        round_protected_play_keys.clear()
        round_hold_keys.clear()
        pending_wax_inst = None
        pending_insignia = None
        shop_rerolled_round = -1
        shop_rerolls_in_round = 0
        shop_swaps_in_round = 0
        informant_synced_once = False
        informant_order_dirty = False
        last_sorted_informant_count = 0
        last_round = 0
        last_total_rounds = 8
        last_target_score = 0
        round_max_plays = round_profile(active_character_index, current_difficulty).plays
        last_slot_state = None
        wax_attempts_round = -1
        wax_attempts_count = 0
        wax_select_stuck = 0
        informant_prune_last_round = -99
        select_verify_retries = 0
        speed_bumped = False

    for _step in range(max(1, int(max_steps))):
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            ctx.sleep(0.5)
            continue

        need_tools = cached_reset_btn is None
        need_speed = cfg.auto_speed_up and not speed_bumped
        page_res = detect_redvine_page(
            frame.image,
            ctx.ocr,
            include_tools=need_tools,
            include_speed=need_speed,
            fresh_actions=True,
        )
        page = page_res.page
        if page in ("table", "shop", "stage_select", "character_select"):
            result_counted = False
        if page == "table":
            if "reset" in page_res.buttons:
                cached_reset_btn = page_res.buttons["reset"]
            elif cached_reset_btn is not None:
                page_res.buttons["reset"] = cached_reset_btn

        # 若为起步大世界模式且当前未在红藤界面内，尝试自动导航进本（避免首帧黑屏吞掉 step==0）
        if page == "unknown" and cfg.entry_mode == "world" and not world_nav_attempted:
            world_nav_attempted = True
            if _navigate_from_world(ctx, cfg):
                actions_taken += 1
                if one_shot:
                    return f"[演练] 已规划从大世界导航进入红藤秘弈（目标难度 {DIFFICULTY_ROMAN[current_difficulty - 1]}）"
                ctx.sleep(0.5)
                continue

        if page == "character_select":
            cur_char_id = parse_char_index(frame.image, ctx.ocr)

            # 若用户明确指定了目标角色（01~06）且尚未切到该角色，无论是否开启「自动闯关」都先按 E 切到指定角色！
            if cfg.character_index > 0 and not target_char_reached and cur_char_id is not None:
                if cur_char_id != cfg.character_index:
                    if char_scan_steps >= CHARACTER_COUNT:
                        return f"未能在角色列表切换到目标角色 0{cfg.character_index}，已安全停止"
                    char_scan_steps += 1
                    log.info(
                        "[红藤] 当前为角色 0%d，按 E 切换至指定目标角色 0%d (%d/%d)",
                        cur_char_id,
                        cfg.character_index,
                        char_scan_steps,
                        CHARACTER_COUNT,
                    )
                    ctx.press("e", cooldown_s=0.65)
                    actions_taken += 1
                    if one_shot:
                        return f"[演练] 角色选择页：当前 0{cur_char_id}，计划按 E 切换至角色 0{cfg.character_index}"
                    continue
                target_char_reached = True
                char_scan_steps = 0

            if cfg.auto_advance:
                # 刚通关当前角色全部关卡返回角色页时，先按 E 切换到下一个角色
                if advance_switch_char:
                    advance_switch_char = False
                    char_scan_steps += 1
                    log.info("[红藤] 当前角色已全通，按 E 切换下一个角色 (%d/%d)", char_scan_steps, CHARACTER_COUNT)
                    ctx.press("e", cooldown_s=0.65)
                    actions_taken += 1
                    if one_shot:
                        return "[演练] 自动闯关：当前角色已全通，计划按 E 切换下一角色"
                    continue

                progress = parse_char_progress(frame.image, ctx.ocr)
                is_unlocked = "challenge" in page_res.buttons
                is_all_cleared = progress is not None and progress[0] >= progress[1]

                if not is_unlocked or is_all_cleared:
                    if char_scan_steps >= CHARACTER_COUNT:
                        return f"自动闯关已完成当前全部已解锁关卡（累计通关 {cleared_runs} 关，领奖 {claimed_runs}，跳过 {skipped_runs}）"
                    char_scan_steps += 1
                    why = "已全部通关" if is_all_cleared else "尚未解锁"
                    log.info("[红藤] 自动闯关：当前角色%s，按 E 切换下一角色 (%d/%d)", why, char_scan_steps, CHARACTER_COUNT)
                    ctx.press("e", cooldown_s=0.65)
                    actions_taken += 1
                    if one_shot:
                        return f"[演练] 自动闯关：当前角色{why}，计划按 E 切换下一角色"
                    continue

                char_scan_steps = 0
                if progress is not None:
                    current_char_total = max(1, min(8, int(progress[1])))
                    if progress[0] < progress[1]:
                        current_difficulty = max(1, min(current_char_total, progress[0] + 1))
                        log.info(
                            "[红藤] 自动闯关：角色 %s 进度 %d/%d，准备挑战难度 %s",
                            f"0{cur_char_id}" if cur_char_id else "当前",
                            progress[0],
                            progress[1],
                            DIFFICULTY_ROMAN[current_difficulty - 1],
                        )
                elif cur_char_id is not None:
                    current_char_total = max_difficulty_for_character(cur_char_id)
                if cur_char_id is not None:
                    active_character_index = int(cur_char_id)
                ctx.click_match(page_res.buttons["challenge"], frame, cooldown_s=0.7)
                actions_taken += 1
                if one_shot:
                    return f"[演练] 自动闯关：点击「挑战」（目标难度 {DIFFICULTY_ROMAN[current_difficulty - 1]}）"
                continue

            char_scan_steps = 0
            progress = parse_char_progress(frame.image, ctx.ocr)
            if progress is not None:
                current_char_total = max(1, min(8, int(progress[1])))
            elif cur_char_id is not None:
                current_char_total = max_difficulty_for_character(cur_char_id)
            current_difficulty = max(1, min(current_char_total, current_difficulty))

            if "challenge" in page_res.buttons:
                char_locked_retries = 0
                if cur_char_id is not None:
                    active_character_index = int(cur_char_id)
                ctx.click_match(page_res.buttons["challenge"], frame, cooldown_s=0.7)
                actions_taken += 1
                if one_shot:
                    return "[演练] 角色选择页：计划点击「挑战」"
                continue
            if one_shot:
                return "[演练] 角色选择页：当前角色未解锁，未发送输入"
            char_locked_retries += 1
            if char_locked_retries >= 3:
                who = f"角色 0{cur_char_id}" if cur_char_id else "目标角色"
                return f"{who}尚未解锁（未检测到「挑战」按钮），已安全停止"
            ctx.sleep(0.6)
            continue

        if page == "stage_select":
            stage_char_id = parse_stage_char_index(frame.image, ctx.ocr)
            if stage_char_id is not None:
                active_character_index = int(stage_char_id)
                current_char_total = max_difficulty_for_character(stage_char_id)
                # 防呆：若起步时停在别的角色的选关页（例如停在 01 选关页但指定了目标角色 02），先返回角色页再切换！
                if cfg.character_index > 0 and not target_char_reached and stage_char_id != cfg.character_index:
                    log.info(
                        "[红藤] 当前处于角色 0%d 选关页，与目标角色 0%d 不符，返回角色选择页切换",
                        stage_char_id,
                        cfg.character_index,
                    )
                    ctx.click_norm(*STAGE_BACK_POINT, cooldown_s=0.8)
                    actions_taken += 1
                    if one_shot:
                        return f"[演练] 选关页角色 0{stage_char_id} != 目标 0{cfg.character_index}，计划返回角色选择页切换"
                    continue
                if cfg.character_index > 0 and stage_char_id == cfg.character_index:
                    target_char_reached = True
            # 中途退出后重进：若存在未打完对局（「继续游戏」），优先续打当前进度，并同步正在挑战的难度
            if "resume" in page_res.buttons:
                resumed_diff = parse_stage_selected_difficulty(frame.image, ctx.ocr)
                if resumed_diff is not None:
                    current_difficulty = min(current_char_total, resumed_diff)
                diff_lbl = DIFFICULTY_ROMAN[max(1, min(8, current_difficulty)) - 1]
                log.info("[红藤] 检测到中途未完成进度（难度 %s），点击「继续游戏」续打", diff_lbl)
                ctx.click_match(page_res.buttons["resume"], frame, cooldown_s=0.9)
                actions_taken += 1
                _reset_run_state()
                if one_shot:
                    return f"[演练] 关卡选择页：检测到中途进度（难度 {diff_lbl}），计划点击「继续游戏」"
                continue

            # 自动闯关模式下，当前角色全部难度（01 为 8 关，02~06 为 3 关）已全通，退回角色选择页切换下一个角色
            if cfg.auto_advance and current_difficulty > current_char_total:
                advance_switch_char = True
                current_difficulty = 1
                log.info(
                    "[红藤] 自动闯关：当前角色已通关全部 %d 个难度（%s），返回角色选择页切换下一个角色",
                    current_char_total,
                    DIFFICULTY_ROMAN[current_char_total - 1],
                )
                ctx.click_norm(*STAGE_BACK_POINT, cooldown_s=0.8)
                actions_taken += 1
                if one_shot:
                    return f"[演练] 自动闯关：难度 {DIFFICULTY_ROMAN[current_char_total - 1]} 已通关，计划返回角色选择页切换下一角色"
                continue

            cur, _cap, cost = parse_stage_tickets(frame.image, ctx.ocr)
            need_cost = cost if cost is not None else cfg.ticket_cost_fallback
            # 严禁点击右上角 '+' 号买票或充值！票券不足且开启领奖时直接安全停止
            if cfg.claim_rewards and cur is not None and cur < need_cost:
                return f"票券不足（当前 {cur} < 单次 {need_cost}），已安全停止且未点击充值/买票"
            target_diff = max(1, min(current_char_total, current_difficulty))
            _select_difficulty(ctx, frame, target_diff)
            if "start" in page_res.buttons:
                ctx.click_match(page_res.buttons["start"], frame, cooldown_s=0.9)
                actions_taken += 1
            _reset_run_state()
            if one_shot:
                return f"[演练] 关卡选择页：难度 {DIFFICULTY_ROMAN[target_diff - 1]}，票券 {cur}/{need_cost}，计划点击「开始竞秘」"
            continue

        if page == "round_banner":
            if "settle" in page_res.buttons:
                log.info("[红藤] 常规回合已通关，点击「结算」跳过无尽模式（红藤尽头）")
                ctx.click_match(page_res.buttons["settle"], frame, cooldown_s=0.9)
                actions_taken += 1
                if one_shot:
                    return "[演练] 通关结算选择：计划点击「结算」跳过红藤尽头"
                continue
            ctx.click_norm(*SAFE_BLANK_BANNER_POINT, cooldown_s=0.6)
            actions_taken += 1
            if one_shot:
                return f"[演练] {page_res.reason}：计划点击空白处继续"
            continue

        if page == "table":
            state = _read_round_hud(
                frame.image,
                ctx.ocr,
                page_res,
                last_round=last_round,
                last_total_rounds=last_total_rounds,
                last_target_score=last_target_score,
                last_my_score=last_my_score,
                last_slots=last_slot_state,
                read_speed=(cfg.auto_speed_up and not speed_bumped),
                character_index=active_character_index,
                difficulty=current_difficulty,
                last_actions=last_actions,
                known_effects=run_owned_informants,
            )
            # 跨局回退守卫：若回合号倒退（例如外部/重开进入新局），立刻清空上一局遗留的知情者与饮品状态
            if last_round > 1 and 1 <= state.round_index < last_round:
                log.info("[红藤] 检测到回合从 R%d 回退至 R%d，自动重置单局知情者与饮品追踪状态", last_round, state.round_index)
                _reset_run_state()
            # 知情者槽位一致性守卫：防止幽灵知情者或未购成卡污染算牌得分
            if state.informants_used == 0 and run_owned_informants:
                log.info("[红藤] 牌桌在场知情者为 0，清空残留追踪列表 (%d 张)", len(run_owned_informants))
                run_owned_informants.clear()
                counted_shop_informants.clear()
                informant_synced_once = False
            elif state.informants_used > 0 and len(run_owned_informants) > state.informants_used:
                log.info(
                    "[红藤] 追踪知情者 (%d) 超出牌桌实际在场数 (%d)，截断并触发重同步",
                    len(run_owned_informants),
                    state.informants_used,
                )
                del run_owned_informants[state.informants_used :]
                informant_synced_once = False

            _restore_drinks(state, run_drink_upgrades)

            # 实机得分闭环自校准：对比上一手实际得分增量与理论原始估算，自动纠偏虚高或隐藏倍率
            if pending_score_check is not None:
                p_round, p_htype, p_raw_pred, p_before = pending_score_check
                if state.round_index != p_round or (state.score_read and p_before is None):
                    pending_score_check = None
                elif state.score_read and p_before is not None and state.my_score > p_before:
                    actual_delta = state.my_score - p_before
                    new_scale = calibrator.record(p_htype, p_raw_pred, actual_delta)
                    if new_scale is not None:
                        log.info(
                            "[红藤] 得分自校准：%s 理论 %d -> 实测 +%d（校准系数 %.2fx，%s）",
                            p_htype,
                            p_raw_pred,
                            actual_delta,
                            new_scale,
                            calibrator.summary_text(),
                        )
                    pending_score_check = None

            calibrator.apply_to_state(state)

            if pending_insignia is not None:
                before_wax, marked, description = pending_insignia
                if state.round_index == last_round and state.wax_used == before_wax - 1:
                    tracker.apply_insignia(marked, description)
                pending_insignia = None

            last_slot_state = (
                state.informants_used,
                state.informants_cap,
                state.wax_used,
                state.wax_cap,
            )
            if state.round_index != last_round:
                tracker.reset_round()
                pending_move = None
                round_protected_play_keys.clear()
                round_hold_keys.clear()
                pending_wax_inst = None
                pending_score_check = None
                last_round = state.round_index
                round_max_plays = max(1, int(state.plays_left))
            else:
                round_max_plays = max(round_max_plays, int(state.plays_left))
            last_actions = (state.plays_left, state.discards_left)
            if pending_move is not None:
                expected, previous, indices = pending_move
                if last_actions == expected:
                    tracker.commit_move(previous, indices)
                    pending_move = None
            if state.total_rounds > 0:
                last_total_rounds = int(state.total_rounds)
            last_target_score = int(state.target_score)
            last_my_score = state.my_score
            # 刚出牌时旧分只是下界。短暂等待实分刷新，连续漏读后按下界决策，不拿它推断倍率。
            if pending_score_check is not None and not state.score_read:
                if not one_shot and score_retries < 2:
                    score_retries += 1
                    ctx.sleep(0.35)
                    continue
                pending_score_check = None
            score_retries = 0

            # 自动切高倍速（仅切一次）
            if cfg.auto_speed_up and not speed_bumped and state.speed <= 1.05 and "speed" in page_res.buttons:
                ctx.click_match(page_res.buttons["speed"], frame, cooldown_s=0.25)
                speed_bumped = True
                if ctx.dry_run:
                    log.info("[演练] 计划切换至高倍速")

            # 实机：左侧知情者同步 + 自动拖动排序（加算在前、乘算在后）
            # 注：不再在牌桌盲目提前卖卡（避免商店没刷出更好卡反而白少 1 张战力）；
            #     满槽换代改由商店遇到明确更高权重知情者时「当场现卖现买」！
            need_reorder_sync = (
                state.informants_used >= 2
                and (informant_order_dirty or state.informants_used != last_sorted_informant_count)
            )
            need_resume_sync = (
                not informant_synced_once
                and state.informants_used >= 1
                and len(run_owned_informants) != state.informants_used
                and state.round_index >= 2
            )
            if not one_shot and not ctx.dry_run and (need_resume_sync or need_reorder_sync):
                informant_synced_once = True
                informant_order_dirty = False
                scanned_infs, _ = _scan_and_prune_informants(
                    ctx,
                    replace(state, informants=list(run_owned_informants)),
                    allow_sell=False,
                    reorder=True,
                    in_shop=False,
                )
                if scanned_infs:
                    run_owned_informants = list(scanned_infs)
                    log.info(
                        "[红藤] 当前计入 %d 张知情者（含乘算卡 %d 张）",
                        len(run_owned_informants),
                        sum(1 for e in run_owned_informants if informant_order_priority(e)[0] >= 2),
                    )
                last_sorted_informant_count = state.informants_used

            expected_cnt = parse_hand_count(frame.image, ctx.ocr)
            hand_cards = detect_hand_cards(
                frame.image,
                ocr=ctx.ocr,
                rank_matcher=rank_matcher,
                expected_count=expected_cnt,
            )
            # 实机发牌动画缓冲保护：
            # 刚弃牌/出牌后新牌从牌库飞入需要 ~1.5~2.2s 落定；一旦缺少任意 1 张手牌（或漏读 N/M 且识别 <5 张）
            # 绝不急着拿半成品手牌（尤其是弃牌刚归 0 时）强行出牌，最多等待 4 帧让手牌完整落稳。
            normal_size = round_profile(active_character_index, current_difficulty, run_owned_informants).hand_size
            incomplete_hand = (
                (expected_cnt is not None and expected_cnt >= 3 and len(hand_cards) < expected_cnt)
                or (expected_cnt is None and len(hand_cards) < (normal_size if low_hand_retries < 1 else 5)
                    and state.deck_remaining > 0)
            )
            if not one_shot and not ctx.dry_run and incomplete_hand and low_hand_retries < 4:
                low_hand_retries += 1
                log.info(
                    "[红藤] 本帧手牌识别不完整 (%d/%s)，等待发牌动画落定后重试 (%d/4)",
                    len(hand_cards),
                    str(expected_cnt) if expected_cnt is not None else "?",
                    low_hand_retries,
                )
                ctx.sleep(0.55)
                continue
            low_hand_retries = 0
            wax_select_stuck = 0

            cards = tracker.known_cards([hc.card for hc in hand_cards])
            tracker.observe_hand(cards)
            rec = recommend_action(
                cards,
                tracker,
                state,
                informants=run_owned_informants or None,
                protected_discard_keys=round_protected_play_keys,
                hold_keys=round_hold_keys,
            )

            # 实机：先算清当前手牌决策，再结合火漆真实效果择机使用（每回合最多检查 3 次防死循环）
            if state.round_index != wax_attempts_round:
                wax_attempts_round = state.round_index
                wax_attempts_count = 0
            if not one_shot and not ctx.dry_run and state.wax_used > 0 and wax_attempts_count < 3 and hand_cards:
                wax_attempts_count += 1
                used_inst = _try_use_wax_seals(ctx, state, hand_cards=hand_cards, rec=rec)
                if used_inst is not None:
                    pending_wax_inst = used_inst
                    actions_taken += 1
                    ctx.sleep(0.55)
                    continue

            cards_str = " ".join(c.label for c in cards) if cards else "无"
            cal_tag = f" | {calibrator.summary_text()}" if calibrator.summary_text() else ""
            log.info(
                "[红藤] R%d/%d 分%d/%d 出%d 弃%d %s 手牌%d/%s[%s] -> %s（%s%s）",
                state.round_index,
                state.total_rounds,
                state.my_score,
                state.target_score,
                state.plays_left,
                state.discards_left,
                tracker.format_suit_summary(),
                len(cards),
                str(expected_cnt) if expected_cnt is not None else "?",
                cards_str,
                rec.summary_text(cfg.advisor_display),
                rec.reason,
                cal_tag,
            )

            if rec.action == "wait" or not rec.indices:
                if one_shot:
                    return f"[演练] 牌桌等待：{rec.reason}"
                ctx.sleep(0.5)
                continue

            sel_ok = _select_and_verify_cards(
                ctx,
                frame,
                hand_cards,
                rec.indices,
                page_res.buttons,
                hand_roi=REDVINE_ROIS["hand_area"],
                expected_count=expected_cnt,
            )
            if not sel_ok and not ctx.dry_run and select_verify_retries < 2:
                select_verify_retries += 1
                log.warning("[红藤] 选牌核验仍未对齐目标 %s，放弃本帧盲目出牌并重试 (%d/2)", rec.slots, select_verify_retries)
                ctx.sleep(0.45)
                continue
            select_verify_retries = 0

            btn_key = "play" if rec.action == "play" else "discard"
            if btn_key == "play" and rec.cards:
                # 记录未校准前的理论原始得分，用于下一帧计算真实/理论自校准比值
                raw_st = replace(state, score_scale_by_hand={}, global_score_scale=1.0)
                raw_pred = score_hand(
                    rec.cards, raw_st, informants=run_owned_informants or None,
                    held_multiplier=held_multiplier(cards, rec.indices),
                ).total_score
                pending_score_check = (state.round_index, rec.hand_type, raw_pred, state.my_score if state.score_read else None)
            else:
                pending_score_check = None
            if btn_key in page_res.buttons:
                ctx.click_match(page_res.buttons[btn_key], frame, cooldown_s=0.8)
            else:
                # 兜底点击中下出牌/弃牌按钮实机位置（避免点到下方手牌区）
                fallback_pt = (0.638, 0.640) if btn_key == "play" else (0.360, 0.641)
                ctx.click_norm(*fallback_pt, cooldown_s=0.8)
            # 只在后续画面确认次数扣减时记账。点击失败和换轮都不会重复扣牌。
            expected = (state.plays_left - int(btn_key == "play"), state.discards_left - int(btn_key == "discard"))
            pending_move = (expected, tuple(cards), rec.indices)
            actions_taken += 1

            if one_shot:
                return f"[演练] 牌桌决策：{rec.summary_text(cfg.advisor_display)}（{rec.reason}）"
            # 留足弃牌补牌 / 出牌计分动画时间，防止抢跑抓到飞牌半成品帧导致误打左右残牌
            ctx.sleep(1.65 if btn_key == "discard" else 2.0)
            continue

        if page == "wax_select":
            prompt_lines = ctx.ocr.read(frame.image, roi=REDVINE_ROIS["wax_select_prompt"])
            prompt_text = " ".join(b.text.strip() for b in prompt_lines if b.text and b.text.strip())
            # 优先复用刚点击火漆弹窗时读到的完整效果说明（比选牌页简短提示更完整）
            parsed_prompt = parse_wax_instruction("火漆印章", prompt_text)
            if pending_wax_inst is not None and pending_wax_inst.usable:
                inst = pending_wax_inst
                if inst.need_cards <= 0 and parsed_prompt.need_cards > 0:
                    inst = WaxInstruction(
                        name=inst.name,
                        raw_text=inst.raw_text or parsed_prompt.raw_text,
                        need_cards=parsed_prompt.need_cards,
                        target_mode=inst.target_mode,
                        effect_kind=inst.effect_kind,
                        target_suit=inst.target_suit or parsed_prompt.target_suit,
                        usable=True,
                    )
            else:
                inst = parsed_prompt
            need_cards = inst.need_cards if inst.need_cards > 0 else 1

            expected_cnt = parse_hand_count(frame.image, ctx.ocr)
            hand_cards = detect_hand_cards(
                frame.image,
                ocr=ctx.ocr,
                rank_matcher=rank_matcher,
                roi=REDVINE_ROIS["wax_hand_area"],
                expected_count=expected_cnt,
            )
            # 若连续 2 次点确认仍滞留火漆选牌页（如特殊条件不满足），果断取消返回牌桌绝不卡死
            if not one_shot and wax_select_stuck >= 2:
                wax_select_stuck = 0
                pending_wax_inst = None
                if "cancel" in page_res.buttons:
                    log.warning("[红藤] 火漆选牌连续确认未生效，点击「取消」安全返回牌桌")
                    ctx.click_match(page_res.buttons["cancel"], frame, cooldown_s=0.6)
                    actions_taken += 1
                continue

            # 统一算本手最强出牌核心：打出强化贴核心牌；留手/摧毁/混沌转化严格避开核心牌
            pref_idxs: tuple[int, ...] = ()
            if hand_cards:
                try:
                    wax_state = TableState(plays_left=1, discards_left=0, character_index=active_character_index,
                                           informants=list(run_owned_informants))
                    _restore_drinks(wax_state, run_drink_upgrades)
                    best_rec = recommend_action(tracker.known_cards([hc.card for hc in hand_cards]), tracker, wax_state)
                    if best_rec.action == "play" and best_rec.indices:
                        pref_idxs = best_rec.indices
                except Exception:
                    pref_idxs = ()

            targets = _pick_wax_target_indices(
                hand_cards,
                need_cards,
                inst.target_mode,
                inst.target_suit,
                preferred_indices=pref_idxs,
            )
            if targets and "confirm" in page_res.buttons:
                picked_labels = " ".join(hand_cards[i].card.label for i in targets)
                log.info(
                    "[红藤] 火漆选牌确认：%s（类型=%s）-> 选中 [%s] (%s) 并点击「确认」",
                    inst.name or prompt_text or f"需选{need_cards}张",
                    inst.effect_kind,
                    picked_labels,
                    inst.target_mode,
                )
                selected_ok = _select_and_verify_cards(
                    ctx,
                    frame,
                    hand_cards,
                    targets,
                    page_res.buttons,
                    hand_roi=REDVINE_ROIS["wax_hand_area"],
                    expected_count=expected_cnt,
                )
                if not selected_ok:
                    wax_select_stuck += 1
                    continue
                if not ctx.dry_run:
                    ctx.sleep(0.2)
                ctx.click_match(page_res.buttons["confirm"], frame, cooldown_s=0.9)
                # 追踪刚强化的牌并同步记牌器永久改牌库（染色/摧毁/混沌转化实时刷新后续花色成牌概率）
                known = tracker.known_cards([hc.card for hc in hand_cards])
                picked_cards = [known[i] for i in targets]
                if inst.effect_kind in ("hold_buff", "play_buff") and last_slot_state:
                    pending_insignia = (last_slot_state[2], picked_cards, f"{inst.name} {inst.raw_text}")
                if inst.effect_kind == "hold_buff":
                    for i in targets:
                        round_hold_keys.add(hand_cards[i].card.key)
                elif inst.effect_kind in ("play_buff", "generic"):
                    for i in targets:
                        round_protected_play_keys.add(hand_cards[i].card.key)
                elif inst.effect_kind == "suit_convert" and inst.target_suit is not None:
                    tracker.apply_suit_convert(picked_cards, inst.target_suit)
                elif inst.effect_kind == "destroy":
                    tracker.apply_destroy(picked_cards)
                elif inst.effect_kind == "stone_transform":
                    tracker.apply_stone_transform(picked_cards)
                pending_wax_inst = None
                wax_select_stuck += 1
                actions_taken += 1
                if one_shot:
                    return f"[演练] 火漆选牌：选中 [{picked_labels}] 并计划点击「确认」"
                ctx.sleep(0.6)
                continue

            # 手牌不足或异常无法选牌时安全取消返回牌桌，绝不卡死
            if "cancel" in page_res.buttons:
                log.warning("[红藤] 火漆选牌页无法选足 %d 张牌（当前识别 %d 张），点击「取消」返回牌桌", need_cards, len(hand_cards))
                ctx.click_match(page_res.buttons["cancel"], frame, cooldown_s=0.6)
                pending_wax_inst = None
                wax_select_stuck = 0
                actions_taken += 1
            if one_shot:
                return f"[演练] 火漆选牌：手牌不足（识别 {len(hand_cards)}/{need_cards}），计划点击「取消」"
            continue

        if page == "shop":
            offers, clues = parse_shop_offers(frame.image, ctx.ocr)
            profile = round_profile(active_character_index, current_difficulty, run_owned_informants)
            fallback = last_slot_state or (0, profile.informants_cap, 0, 2)
            last_slot_state = parse_shop_slots(frame.image, ctx.ocr, fallback=fallback) or fallback
            inf_used, inf_cap, wax_used, wax_cap = last_slot_state
            st = TableState(
                round_index=max(1, last_round),
                total_rounds=last_total_rounds,
                clues=clues or 0,
                plays_left=profile.plays,
                discards_left=profile.discards,
                informants_used=inf_used,
                informants_cap=inf_cap,
                wax_used=wax_used,
                wax_cap=wax_cap,
                character_index=active_character_index,
                informants=list(run_owned_informants),
            )
            _restore_drinks(st, run_drink_upgrades)
            # 优先用对应难度下一关的门槛。当前目标有出入时保留原有增长估计。
            max_play_sc = calibrator.max_observed_play_score()
            est_round_power = max_play_sc * max(1, round_max_plays)
            known_target = next_round_target(active_character_index, current_difficulty, last_round, last_target_score)
            next_est_target = known_target or int(round(max(300, last_target_score) * 1.45))
            owned_xmult_cnt = sum(1 for e in run_owned_informants if informant_order_priority(e)[0] >= 2)
            urgent_power_gap = (
                (last_round >= max(7, last_total_rounds // 2)
                 or (known_target is not None and last_round >= 3 and known_target >= 2 * last_target_score))
                and est_round_power > 0
                and est_round_power < int(next_est_target * 1.05)
                and (inf_used < inf_cap or owned_xmult_cnt < 2)
            )
            if shop_rerolled_round != last_round:
                shop_rerolled_round = last_round
                shop_rerolls_in_round = 0
                shop_swaps_in_round = 0

            # 商店内「以旧换新（卖低权重过渡卡 -> 买高权重核心卡）」：
            # 仅当商店确实刷出高权重知情者且满槽（或买 T0 神卡只差 1~3 线索）时，当场卖掉 1 张更弱可卖旧卡再重抓帧购入！
            if not one_shot and not ctx.dry_run and shop_swaps_in_round < 2:
                swap_cand = find_shop_swap_upgrade(offers, clues or 0, st)
                if swap_cand is not None:
                    best_off, best_sc = swap_cand
                    shop_swaps_in_round += 1
                    rem_infs, sold_ok = _try_swap_weak_informant_in_shop(
                        ctx,
                        st,
                        target_offer_name=best_off.name,
                        target_offer_score=best_sc,
                    )
                    if rem_infs is not None:
                        run_owned_informants = list(rem_infs)
                    if sold_ok:
                        inf_used = max(0, inf_used - 1)
                        last_slot_state = (inf_used, inf_cap, wax_used, wax_cap)
                        informant_order_dirty = True
                        actions_taken += 1
                        ctx.sleep(0.35)
                        continue

            srec = recommend_shop(
                offers,
                clues or 0,
                st,
                keep_interest=cfg.keep_interest,
                urgent_power_gap=urgent_power_gap,
            )
            for off in srec.buy_order:
                ctx.check_stop()
                if off.buy_center is not None:
                    _click_ref_point(ctx, frame, off.buy_center[0], off.buy_center[1], f"商店购买:{off.name}", cooldown_s=0.45)
                    actions_taken += 1
                    if off.kind == "drink":
                        drink_key = (last_round, off.slot_index, off.name)
                        if drink_key not in counted_shop_drinks:
                            counted_shop_drinks.add(drink_key)
                            ht, add_r, add_c = parse_drink_upgrade(off.name, off.text)
                            if ht is not None:
                                pr, pc, pl = run_drink_upgrades.get(ht, (0, 0.0, 0))
                                if add_r or add_c:
                                    run_drink_upgrades[ht] = (pr + add_r, pc + add_c, pl)
                                else:
                                    run_drink_upgrades[ht] = (pr, pc, pl + 1)
                    elif off.kind == "informant":
                        inf_key = (last_round, off.slot_index, off.name)
                        if inf_key not in counted_shop_informants:
                            counted_shop_informants.add(inf_key)
                            eff = parse_informant_effect(off.name, off.text)
                            run_owned_informants.append(eff)
                            informant_order_dirty = True

            # 刷新逻辑：常规期最多刷 1 次；中后期战力告急 (urgent_power_gap) 允许连刷最多 3 次死找乘算知情者！
            max_rerolls = 3 if urgent_power_gap else 1
            if (
                not one_shot
                and srec.should_reroll
                and shop_rerolls_in_round < max_rerolls
                and "reroll" in page_res.buttons
            ):
                shop_rerolls_in_round += 1
                log.info(
                    "[红藤] %s刷新商店 (%d/%d) 寻找乘算知情者（当前线索 %s，预估单回合战力 %d vs 下关预期 %d）",
                    "[危急破息] " if urgent_power_gap else "",
                    shop_rerolls_in_round,
                    max_rerolls,
                    clues,
                    est_round_power,
                    next_est_target,
                )
                ctx.click_match(page_res.buttons["reroll"], frame, cooldown_s=0.8)
                actions_taken += 1
                continue

            if "next_round" in page_res.buttons:
                ctx.click_match(page_res.buttons["next_round"], frame, cooldown_s=0.8)
            else:
                ctx.click_norm(0.64, 0.89, cooldown_s=0.8)
            if srec.buy_order:
                calibrator.decay_after_shop()
            # 商店结束后即使首帧回合和目标同时漏读，也不应沿用上一轮的斩杀线。
            last_target_score = 0
            last_my_score = score_retries = 0
            last_actions = pending_move = pending_score_check = None
            actions_taken += 1

            if one_shot:
                return f"[演练] 商店：{srec.reason}，并点击「下一回合」"
            continue

        if page == "result_claim":
            outcome = read_result_outcome(frame.image, ctx.ocr)
            has_claim_or_skip = ("claim" in page_res.buttons) or ("skip" in page_res.buttons)
            has_exit_or_retry = ("exit" in page_res.buttons) or ("retry" in page_res.buttons)

            # 阶段 1：处理领奖/跳过（兼容两屏分离：第 1 屏仅含「跳过 / 领取奖励」，第 2 屏仅含「退出 / 重新挑战」）
            if has_claim_or_skip:
                cur, cost = parse_result_tickets(frame.image, ctx.ocr)
                need_cost = cost if cost is not None else cfg.ticket_cost_fallback
                can_claim = cfg.claim_rewards and cur is not None and cur >= need_cost

                if can_claim and "claim" in page_res.buttons:
                    ctx.click_match(page_res.buttons["claim"], frame, cooldown_s=0.9)
                    claimed_runs += 1
                    result_tag = f"领取奖励（消耗 {need_cost}，余量 {cur}）"
                    if not one_shot:
                        ctx.sleep(1.0)
                        try:
                            after_f = ctx.grab()
                            after_p = detect_redvine_page(after_f.image, ctx.ocr)
                            if after_p.page == "round_banner":
                                ctx.click_norm(*SAFE_BLANK_BANNER_POINT, cooldown_s=0.7)
                        except BlackFrameError:
                            ctx.sleep(0.5)
                elif "skip" in page_res.buttons:
                    ctx.click_match(page_res.buttons["skip"], frame, cooldown_s=0.8)
                    skipped_runs += 1
                    result_tag = "票券不足或未识别余量，自动跳过领奖" if cfg.claim_rewards else "按配置跳过领奖"
                else:
                    skipped_runs += 1
                    result_tag = "票券不足或未识别余量，未领奖" if cfg.claim_rewards else "按配置跳过领奖"
                actions_taken += 1

                # 两屏分离的第一屏（仅有跳过/领取奖励，没有退出/重新挑战）：先暂存结果，等进入第二屏再退出或推进难度
                if not has_exit_or_retry:
                    pending_result_claim_done = True
                    if outcome is not None:
                        pending_result_victory = outcome
                    pending_result_tag = result_tag
                    if one_shot:
                        return f"[演练] 结算领奖页：{result_tag}，等待进入退出/重开页"
                    ctx.sleep(0.8)
                    continue
            else:
                # 两屏分离的第二屏（仅含退出/重新挑战）：沿用第一屏的胜负与领奖文案，不重复领奖
                if pending_result_claim_done and (outcome is None or pending_result_victory is False):
                    outcome = pending_result_victory
                result_tag = pending_result_tag or "已完成结算"

            pending_result_claim_done = False
            pending_result_victory = None
            pending_result_tag = ""

            if not result_counted:
                completed_runs += 1
                cleared_runs += int(outcome is True)
                result_counted = True
                records = outcomes.setdefault((active_character_index, current_difficulty), [])
                records.append(outcome)
                if not ctx.dry_run:
                    log.info("[红藤] 本次运行 角色 %02d 难度 %s，%s", active_character_index,
                             DIFFICULTY_ROMAN[max(1, min(8, current_difficulty)) - 1], _result_stats_text(records))
            # 领奖/退出保持原有流程。只根据明确的失败结果触发重试。
            victory = outcome is not False
            actions_taken += 1

            # 自动闯关模式：通关后退回选关页自动挑战下一难度（打通 VIII 后切下一已解锁角色）；
            # 失败时若开启「闯关失败后继续重试这一关」则原地重开当前难度，否则安全停止。
            if cfg.auto_advance:
                diff_lbl = DIFFICULTY_ROMAN[max(1, min(8, current_difficulty)) - 1]
                if not victory:
                    if cfg.retry_on_fail:
                        if "retry" in page_res.buttons:
                            log.info("[红藤] 自动闯关：难度 %s 挑战失败，点击「重新挑战」继续当前关卡", diff_lbl)
                            ctx.click_match(page_res.buttons["retry"], frame, cooldown_s=0.9)
                        elif "exit" in page_res.buttons:
                            log.info("[红藤] 自动闯关：难度 %s 挑战失败，返回选关页重开当前关卡", diff_lbl)
                            ctx.click_match(page_res.buttons["exit"], frame, cooldown_s=0.9)
                        _reset_run_state()
                        if one_shot:
                            return f"[演练] 自动闯关失败重试：{result_tag}，继续挑战难度 {diff_lbl}"
                        continue
                    if "exit" in page_res.buttons:
                        ctx.click_match(page_res.buttons["exit"], frame, cooldown_s=0.9)
                    return f"自动闯关在难度 {diff_lbl} 挑战失败，已安全停止（累计通关 {cleared_runs} 关，领奖 {claimed_runs}，跳过 {skipped_runs}；本次{result_tag}）"
                if "exit" in page_res.buttons:
                    ctx.click_match(page_res.buttons["exit"], frame, cooldown_s=0.9)
                current_difficulty += 1
                _reset_run_state()
                if one_shot:
                    next_desc = f"难度 {DIFFICULTY_ROMAN[current_difficulty - 1]}" if current_difficulty <= current_char_total else "切换下一角色"
                    return f"[演练] 自动闯关通关：{result_tag}，退出后准备推进至 {next_desc}"
                continue

            if completed_runs >= cfg.loops:
                if "exit" in page_res.buttons:
                    ctx.click_match(page_res.buttons["exit"], frame, cooldown_s=0.8)
                summary = _result_stats_text([x for group in outcomes.values() for x in group])
                return f"已完成 {completed_runs}/{cfg.loops} 局红藤秘弈（{summary}，领奖 {claimed_runs}，跳过 {skipped_runs}，本次{result_tag}）"

            if "retry" in page_res.buttons:
                ctx.click_match(page_res.buttons["retry"], frame, cooldown_s=0.9)
            _reset_run_state()
            if one_shot:
                return f"[演练] 结算页：{result_tag}，继续挑战（已完成 {completed_runs}/{cfg.loops}）"
            continue

        # 未知画面：单步演练模式立即退出；若设为「仅局内接管」却停在大世界/Esc菜单，立即明确提示不空转
        if one_shot:
            return f"[演练] 当前画面未识别（{page_res.reason}），未发送任何输入"
        if cfg.entry_mode == "table":
            from svhp.tasks.nav import detect_page

            nav_pg = detect_page(frame.image, ctx.ocr).page
            if nav_pg in ("hud", "menu") or _is_rv_world_hud(ctx, frame, detect_page):
                msg = "当前处于大世界/Esc菜单界面，而起步方式设为「仅牌桌内接管」；请切换为「大世界自动导航进本」或进入红藤秘弈后再启动"
                log.warning("[红藤] %s", msg)
                return msg
        ctx.sleep(0.6)

    raise StopRequested(f"红藤秘弈已达到单次最大步数上限 ({max_steps})，已安全停止（累计操作 {actions_taken} 步）")


def run_redvine_task(ctx: BotContext) -> str:
    """CLI 与注册表默认入口：自动加载 data/activities/redvine.json 配置后运行。"""
    cfg = load_redvine_config(DATA_DIR / "activities" / "redvine.json")
    return run_redvine(ctx, cfg)
