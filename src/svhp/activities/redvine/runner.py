"""「红藤秘弈」半自动纯只读参谋浮窗 + 全自动纯视觉状态机。

安全红线：
- 半自动参谋模式 100% 纯只读零输入、不抢焦点（WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST）；
- 全自动模式接入 BotContext（离线回放与单测统一 DryRunInput），全程支持 F8 秒停；
- 严禁点击右上角 '+' 号买票或充值；票券不足时自动跳过领奖或安全停止。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from svhp.activities.redvine.ai_advisor import (
    AI_REASONING_EFFORTS,
    AI_TABLE_MODES,
    AISettings,
    InformantEffectCache,
    OpenAICompatClient,
    decide_table_action_with_ai,
    enhance_informant_effect_with_ai,
    plan_shop_with_ai,
)
from svhp.activities.redvine.memory import (
    RunMemoryStore,
    build_run_memory_record,
)
from svhp.activities.redvine.rules import (
    SUIT_COLORS_HEX,
    SUIT_GLYPHS,
    SUITS,
    DeckTracker,
    HandCard,
    InformantEffect,
    ScoreCalibrator,
    ShopOffer,
    StrategyDirective,
    TableState,
    WaxInstruction,
    classify_hand,
    compile_informant_effect_local,
    effective_xmult_score,
    informant_order_priority,
    parse_drink_upgrade,
    parse_informant_effect,
    parse_wax_instruction,
    plan_informant_reorder_moves,
    rank_label,
    score_hand,
    score_owned_informant,
)
from svhp.activities.redvine.solver import (
    ADVISOR_DISPLAY_MODES,
    ActionRecommendation,
    ShopRecommendation,
    find_shop_swap_upgrade,
    plan_shop_deterministic,
    recommend_action,
    recommend_shop,
    should_sell_for_shop_upgrade,
    synthesize_strategy_directive,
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
    compute_informant_slot_points,
    compute_wax_slot_points,
    detect_card_slots,
    detect_hand_cards,
    detect_redvine_page,
    is_result_victory,
    max_difficulty_for_character,
    parse_char_index,
    parse_char_progress,
    parse_first_int,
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
from svhp.input import DryRunInput
from svhp.vision import MatchResult, OcrEngine, find_text, get_default_ocr_engine
from svhp.window import fast_window_state, find_game_windows, get_foreground_window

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
    # AI 战略大脑与战局记忆配置（默认关闭，开启后仅使用标准库请求 OpenAI 兼容接口）
    ai_enabled: bool = False
    ai_base_url: str = "https://api.deepseek.com/v1"
    ai_api_key: str = ""
    ai_model: str = "deepseek-chat"
    ai_timeout_s: float = 8.0
    ai_allow_auto_sell: bool = False  # 商店满槽自动卖卡换购（出售不可撤销，默认关闭）
    ai_memory_enabled: bool = True    # 自动保存最近 100 局战局记忆并在规划时检索 Top-3 相似局
    ai_parse_effects: bool = True     # 首次遇到复杂未知知情者词条时调用 AI 编译并本地永久缓存
    ai_table_rescue: bool = False     # 兼容旧字段：旧版 True 自动映射为 ai_table_mode="rescue"
    ai_table_mode: str = "off"        # "off"(仅本地) | "rescue"(仅生死局) | "always"(常规出牌全程 AI，除一击斩杀秒出)
    ai_reasoning_effort: str = "none"  # "none"(关闭思考·最省最快·推荐) | "low" | "minimal" | "default"(不限制)

    def ai_settings(self) -> AISettings:
        return AISettings(
            enabled=self.ai_enabled,
            base_url=self.ai_base_url,
            api_key=self.ai_api_key,
            model=self.ai_model,
            timeout_s=self.ai_timeout_s,
            allow_auto_sell=self.ai_allow_auto_sell,
            memory_enabled=self.ai_memory_enabled,
            parse_effects=self.ai_parse_effects,
            table_rescue=self.ai_table_rescue,
            table_mode=self.ai_table_mode,
            reasoning_effort=self.ai_reasoning_effort,
        ).normalized()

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
        ai = self.ai_settings()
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
            ai_enabled=ai.enabled,
            ai_base_url=ai.base_url,
            ai_api_key=ai.api_key,
            ai_model=ai.model,
            ai_timeout_s=ai.timeout_s,
            ai_allow_auto_sell=ai.allow_auto_sell,
            ai_memory_enabled=ai.memory_enabled,
            ai_parse_effects=ai.parse_effects,
            ai_table_rescue=ai.table_rescue,
            ai_table_mode=ai.table_mode,
            ai_reasoning_effort=ai.reasoning_effort,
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
        raw_table_mode = str(data.get("ai_table_mode") or "").strip().lower()
        raw_table_rescue = bool(data.get("ai_table_rescue", False))
        if raw_table_mode not in AI_TABLE_MODES:
            raw_table_mode = "rescue" if raw_table_rescue else "off"
        raw_effort = str(data.get("ai_reasoning_effort") or "none").strip().lower()
        if raw_effort not in AI_REASONING_EFFORTS:
            raw_effort = "none"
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
            ai_enabled=bool(data.get("ai_enabled", False)),
            ai_base_url=str(data.get("ai_base_url", "https://api.deepseek.com/v1")),
            ai_api_key=str(data.get("ai_api_key", "")),
            ai_model=str(data.get("ai_model", "deepseek-chat")),
            ai_timeout_s=float(data.get("ai_timeout_s", 8.0)),
            ai_allow_auto_sell=bool(data.get("ai_allow_auto_sell", False)),
            ai_memory_enabled=bool(data.get("ai_memory_enabled", True)),
            ai_parse_effects=bool(data.get("ai_parse_effects", True)),
            ai_table_rescue=(raw_table_mode != "off"),
            ai_table_mode=raw_table_mode,
            ai_reasoning_effort=raw_effort,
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
    """原子保存红藤秘弈独立配置文件（避免异常中断清空配置与 API Key）。"""
    norm = cfg.normalized()
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(asdict(norm), ensure_ascii=False, indent=2)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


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
                    head = f"推荐弃牌 · {rec.hand_name} (成牌率 {int(round(rec.discard_draw_prob * 100))}%)"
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


class RedvineAdvisorSession:
    """100% 纯只读后台算牌参谋会话（绝不调用任何键鼠输入接口）。"""

    def __init__(
        self,
        *,
        on_snapshot: Callable[[AdvisorSnapshot, tuple[int, int, int, int] | None], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        keep_interest: bool = False,
        display_mode: str = "both",
        character_index: int = 0,
        overlay_hwnd_getter: Callable[[], int] | None = None,
        poll_s: float = 0.65,
        ai_settings: AISettings | None = None,
        memory_store: RunMemoryStore | None = None,
        ai_client: OpenAICompatClient | None = None,
    ) -> None:
        self._on_snapshot = on_snapshot
        self._on_status = on_status
        self.keep_interest = bool(keep_interest)
        self.display_mode = display_mode if display_mode in ADVISOR_DISPLAY_MODES else "both"
        self._character_index = max(0, min(CHARACTER_COUNT, int(character_index)))
        self._overlay_hwnd_getter = overlay_hwnd_getter
        self.poll_s = max(0.25, float(poll_s))
        self.ai_settings: AISettings = (ai_settings or AISettings()).normalized()
        self._memory_store: RunMemoryStore = memory_store or RunMemoryStore()
        self._ai_client = ai_client
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._tracker = DeckTracker(character_index=self._character_index)
        self._last_round = 0
        self._last_slot_state: tuple[int, int, int, int] | None = None
        self._last_frame_sig: Any = None
        self._last_snap: AdvisorSnapshot | None = None
        self._last_snap_display: str = self.display_mode
        self._last_shop_ai_sig: Any = None
        self._last_shop_ai_rec: ShopRecommendation | None = None
        self._shop_ai_pending_sig: Any = None
        self._shop_ai_lock = threading.Lock()
        self._current_directive: StrategyDirective | None = None
        self._ocr = get_default_ocr_engine()

    def set_character_index(self, character_index: int) -> None:
        """同步用户当前选择的角色以匹配 03 劳伦 / 06 库拉蒂专属记牌库。"""
        cid = max(0, min(CHARACTER_COUNT, int(character_index)))
        if cid != self._character_index:
            self._character_index = cid
            self._tracker.reset_run(character_index=cid)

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

    def _is_game_or_overlay_foreground(self, is_game_fg: bool) -> bool:
        if is_game_fg:
            return True
        if self._overlay_hwnd_getter is not None:
            try:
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
                st = fast_window_state(current_hwnd) if current_hwnd else None
                if st is None:
                    wins = find_game_windows(include_minimized=False)
                    win = wins[0] if wins else None
                    if win is None or not win.is_visible or win.is_minimized:
                        if source is not None:
                            source.close()
                            source = None
                        current_hwnd = 0
                        self._emit_snapshot(AdvisorSnapshot(visible=False, status_text="未检测到游戏窗口"))
                        self._stop_evt.wait(1.0)
                        continue
                    current_hwnd = win.hwnd
                    is_fg, origin, csize = win.is_foreground, win.client_origin, win.client_size
                else:
                    is_fg, origin, csize = st

                if not self._is_game_or_overlay_foreground(is_fg):
                    # 切出游戏自动隐藏浮窗，不遮挡桌面或浏览器
                    self._emit_snapshot(AdvisorSnapshot(visible=False, status_text="游戏未在前台，浮窗已隐藏"))
                    self._stop_evt.wait(0.45)
                    continue

                if source is None:
                    try:
                        source = open_window_source(current_hwnd, prefer="wgc")
                    except Exception:
                        source = open_window_source(current_hwnd, prefer="mss")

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
                ox, oy = origin
                cw, ch = csize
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
            state = parse_table_hud(
                image,
                self._ocr,
                action_lines=page_res.action_lines,
                read_speed=False,
            )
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
            rec = recommend_action(cards, self._tracker, state, directive=self._current_directive)
            snap = AdvisorSnapshot(
                page="table",
                visible=True,
                status_text=rec.summary_text(self.display_mode),
                hand_cards=tuple(hand_cards),
                action_rec=rec,
                suit_counts=self._tracker.suit_counts(),
                deck_remaining=state.deck_remaining or self._tracker.remaining_count,
                clues=state.clues,
                round_text=f"R{state.round_index}/{state.total_rounds}",
                score_text=f"{state.my_score}/{state.target_score}",
            )
            self._last_frame_sig = sig
            self._last_snap = snap
            self._last_snap_display = self.display_mode
            return snap

        self._last_snap = None
        self._last_frame_sig = None

        if page_res.page == "shop":
            offers, clues = parse_shop_offers(image, self._ocr)
            live_slots = parse_shop_slots(image, self._ocr)
            inf_used, inf_cap, wax_used, wax_cap = live_slots or self._last_slot_state or (0, 5, 0, 2)
            st = TableState(
                round_index=max(1, self._last_round),
                clues=clues or 0,
                informants_used=inf_used,
                informants_cap=inf_cap,
                wax_used=wax_used,
                wax_cap=wax_cap,
            )
            if offers and not self.ai_settings.is_ready:
                det_adv = plan_shop_deterministic(
                    offers,
                    clues or 0,
                    st,
                    deck_suit_counts=self._tracker.suit_counts(),
                    keep_interest=self.keep_interest,
                    allow_auto_sell=True,
                )
                if det_adv.directive.is_active:
                    self._current_directive = det_adv.directive
                offer_map_adv = {int(o.slot_index): o for o in offers}
                srec = ShopRecommendation(
                    buy_order=tuple(offer_map_adv[s] for s in det_adv.buy_slots if s in offer_map_adv),
                    scored_offers=(),
                    keep_reserve=0,
                    expected_interest=0,
                    should_reroll=det_adv.should_reroll,
                    reason=f"算法·[{det_adv.directive.archetype}] {det_adv.reason}" if det_adv.directive.archetype else det_adv.reason,
                )
            else:
                srec = recommend_shop(offers, clues or 0, st, keep_interest=self.keep_interest)
            if self.ai_settings.is_ready and offers:
                shop_sig = (
                    self._last_round,
                    clues or 0,
                    inf_used,
                    wax_used,
                    self.ai_settings.model,
                    self.ai_settings.allow_auto_sell,
                    self.ai_settings.reasoning_effort,
                    tuple((o.slot_index, o.name, o.price, o.sold_out) for o in offers),
                )
                with self._shop_ai_lock:
                    cached_sig = self._last_shop_ai_sig
                    cached_rec = self._last_shop_ai_rec
                    pending_sig = self._shop_ai_pending_sig

                if shop_sig == cached_sig and cached_rec is not None:
                    srec = cached_rec
                else:
                    if shop_sig != pending_sig:
                        with self._shop_ai_lock:
                            self._shop_ai_pending_sig = shop_sig
                        ai_cfg_snap = self.ai_settings
                        offers_snap = list(offers)
                        clues_snap = clues or 0
                        suits_snap = self._tracker.suit_counts()
                        base_srec = srec

                        def _fetch_shop_ai() -> None:
                            plan = plan_shop_with_ai(
                                ai_cfg_snap,
                                offers=offers_snap,
                                clues=clues_snap,
                                state=st,
                                owned_informants=(),
                                deck_suit_counts=suits_snap,
                                memory_store=self._memory_store,
                                client=self._ai_client,
                            )
                            with self._shop_ai_lock:
                                if self._shop_ai_pending_sig == shop_sig:
                                    self._shop_ai_pending_sig = None
                                if self._stop_evt.is_set():
                                    return
                                if plan is not None:
                                    offer_map = {o.slot_index: o for o in offers_snap}
                                    ai_buys = tuple(offer_map[s] for s in plan.buy_slots if s in offer_map)
                                    arch_tag = f"[{plan.directive.archetype}] " if plan.directive.archetype else ""
                                    self._last_shop_ai_sig = shop_sig
                                    self._last_shop_ai_rec = ShopRecommendation(
                                        buy_order=ai_buys,
                                        scored_offers=base_srec.scored_offers,
                                        keep_reserve=base_srec.keep_reserve,
                                        expected_interest=base_srec.expected_interest,
                                        should_reroll=plan.should_reroll,
                                        reason=f"AI·{arch_tag}{plan.reason}",
                                    )
                                    if plan.directive.is_active:
                                        self._current_directive = plan.directive

                        threading.Thread(target=_fetch_shop_ai, name="redvine-advisor-shop-ai", daemon=True).start()
                    srec = ShopRecommendation(
                        buy_order=srec.buy_order,
                        scored_offers=srec.scored_offers,
                        keep_reserve=srec.keep_reserve,
                        expected_interest=srec.expected_interest,
                        should_reroll=srec.should_reroll,
                        reason=f"{srec.reason}（AI 战略规划中...）",
                    )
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


_RV_ACTIVITY_LEFT = (0.02, 0.15, 0.36, 0.90)


def _navigate_from_world(ctx: BotContext, cfg: RedvineConfig, *, teleport_timeout_s: float = 18.0) -> bool:
    """从室外/室内大世界 HUD、Esc 菜单、城中动向中途页或大地图侧栏「快速移动」页自动导航至「红藤秘弈」。"""
    from svhp.tasks.nav import click_menu_entry, detect_page, ensure_menu_page1, open_menu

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

    # 1.5) 中途页面衔接：若已停在「城中动向 / 万能事务」目录页，直接从左侧目录栏继续导航
    if nav_state.page != "menu" and not in_hud:
        if ctx.dry_run:
            return False
        rv_direct = ctx.find_text(["红藤秘弈"], frame=frame, roi=_RV_ACTIVITY_LEFT, min_confidence=0.70)
        affairs_direct = ctx.find_text(["万能事务"], frame=frame, roi=_RV_ACTIVITY_LEFT, min_confidence=0.70) or ctx.find_text(
            ["万能事务"], frame=frame, roi=REDVINE_ROIS["activity_list"], min_confidence=0.70
        )
        if rv_direct is None and affairs_direct is None:
            return False
        if rv_direct is not None:
            log.info("[红藤] 检测到已停在活动目录页，直接点击左侧「红藤秘弈」继续导航")
            ctx.click_match(rv_direct, frame, cooldown_s=0.8)
        else:
            log.info("[红藤] 检测到已停在「城中动向」页，直接点击「万能事务」继续导航")
            ctx.click_match(affairs_direct, frame, cooldown_s=0.8)
            _, rv_hit = ctx.wait_for(
                lambda f: ctx.find_text(["红藤秘弈"], frame=f, roi=_RV_ACTIVITY_LEFT, min_confidence=0.70)
                or ctx.find_text(["红藤秘弈"], frame=f, roi=REDVINE_ROIS["activity_list"], min_confidence=0.70),
                timeout_s=8.0,
                poll_s=0.35,
                desc="红藤秘弈目录入口",
            )
            ctx.click_match(rv_hit, cooldown_s=0.8)
        ctx.click_text("快速移动", roi=REDVINE_ROIS["map_teleport"], timeout_s=8.0)
        ctx.sleep(0.9)
        return _wait_enter_redvine_after_teleport(ctx, detect_page, timeout_s=teleport_timeout_s)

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

    if ctx.dry_run:
        for label in ("城中动向", "万能事务", "红藤秘弈", "快速移动"):
            log.info("[演练] 计划导航点击「%s」", label)
        ctx.press("f")
        return True

    # Esc 菜单第 1 页 -> 城中动向 -> 万能事务 -> 左侧目录「红藤秘弈」 -> 快速移动（均带防首击被吞补点）
    ensure_menu_page1(ctx)
    click_menu_entry(ctx, "城中动向")
    ctx.sleep(0.75)

    def _find_affairs(f):
        return ctx.find_text(["万能事务"], frame=f, roi=_RV_ACTIVITY_LEFT, min_confidence=0.68) or ctx.find_text(
            ["万能事务"], frame=f, roi=REDVINE_ROIS["activity_list"], min_confidence=0.68
        )

    try:
        aff_frame, aff_hit = ctx.wait_for(_find_affairs, timeout_s=5.0, poll_s=0.35, desc="万能事务页签")
    except TaskTimeoutError:
        if detect_page(ctx.grab().image, ctx.ocr).page == "menu":
            log.info("[红藤] 点击「城中动向」后仍停在 Esc 菜单，补点一次「城中动向」...")
            ensure_menu_page1(ctx)
            click_menu_entry(ctx, "城中动向")
        aff_frame, aff_hit = ctx.wait_for(_find_affairs, timeout_s=6.0, poll_s=0.35, desc="万能事务页签")
    ctx.click_match(aff_hit, aff_frame, cooldown_s=0.8)

    def _find_redvine_entry(f):
        return ctx.find_text(["红藤秘弈"], frame=f, roi=_RV_ACTIVITY_LEFT, min_confidence=0.68) or ctx.find_text(
            ["红藤秘弈"], frame=f, roi=REDVINE_ROIS["activity_list"], min_confidence=0.68
        )

    try:
        rv_frame, rv_hit = ctx.wait_for(_find_redvine_entry, timeout_s=5.0, poll_s=0.35, desc="红藤秘弈目录入口")
    except TaskTimeoutError:
        chk = ctx.grab()
        retry_aff = _find_affairs(chk)
        if retry_aff is not None:
            log.info("[红藤] 点击「万能事务」后未出现「红藤秘弈」，补点一次「万能事务」...")
            ctx.click_match(retry_aff, chk, cooldown_s=0.8)
        rv_frame, rv_hit = ctx.wait_for(_find_redvine_entry, timeout_s=6.0, poll_s=0.35, desc="红藤秘弈目录入口")
    ctx.click_match(rv_hit, rv_frame, cooldown_s=0.85)

    try:
        tp_frame, tp_hit = ctx.wait_for(
            lambda f: ctx.find_text(["快速移动"], frame=f, roi=REDVINE_ROIS["map_teleport"], min_confidence=0.68),
            timeout_s=5.0,
            poll_s=0.35,
            desc="地图「快速移动」按钮",
        )
    except TaskTimeoutError:
        chk2 = ctx.grab()
        retry_rv = _find_redvine_entry(chk2)
        if retry_rv is not None:
            log.info("[红藤] 点击「红藤秘弈」后仍停在目录页，补点一次「红藤秘弈」...")
            ctx.click_match(retry_rv, chk2, cooldown_s=0.85)
        tp_frame, tp_hit = ctx.wait_for(
            lambda f: ctx.find_text(["快速移动"], frame=f, roi=REDVINE_ROIS["map_teleport"], min_confidence=0.68),
            timeout_s=6.0,
            poll_s=0.35,
            desc="地图「快速移动」按钮",
        )
    ctx.click_match(tp_hit, tp_frame, cooldown_s=0.9)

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
    # 若分割槽位数与真实手牌张数不符（如 10 张叠瓦误切成 9 份），说明核验帧槽位已错位，
    # 严禁拿错位下标反选纠偏拆毁已选好的同花/葫芦，直接信任刚执行的点击！
    if (
        not slots
        or (expected_count is not None and len(slots) != expected_count)
        or (target_slots and max(target_slots) >= len(slots))
    ):
        return True
    actual_selected = {idx for idx, s in enumerate(slots) if s[3]}
    if actual_selected == target_slots:
        return True

    # 9+ 张高密度叠瓦防反手点错守卫：若所有目标牌均已确认弹起，仅多检出紧邻已选目标右侧的未点过牌，
    # 极大概率是左牌弹起白边/光晕侵入右牌导致的视觉误检——严禁对其执行「纠偏取消」把未弹起的牌反而点弹起！
    extra = actual_selected - target_slots
    missing = target_slots - actual_selected
    if (
        len(slots) >= 9
        and not missing
        and extra
        and all((e_idx - 1) in target_slots for e_idx in extra)
    ):
        log.debug(
            "[红藤] 叠瓦选牌核验：目标 %s 已全部弹起，忽略右侧紧邻槽位 %s 的疑似投影误检",
            sorted(target_slots),
            sorted(extra),
        )
        return True

    # 亮边浅上移误检防反选守卫（兼容 720p/1080p/2K/4K 任意 16:9 分辨率，按牌高比例判定）：
    # 若全部目标牌均已确认弹起（无漏选），且多检出的未点击槽位中心显著低于目标弹起牌 (>=11% 牌高)，
    # 说明它大概率根本未被选中，严禁点击「纠偏取消」反手把它点选中！
    tgt_heights = [slots[i][0][3] - slots[i][0][1] for i in target_slots if i < len(slots)]
    ref_card_h = (sum(tgt_heights) / len(tgt_heights)) if tgt_heights else 173.0
    low_glow_gap = max(16.0, ref_card_h * 0.11)
    if not missing and extra and target_slots:
        tgt_cys = [(slots[i][0][1] + slots[i][0][3]) * 0.5 for i in target_slots if i < len(slots)]
        if tgt_cys:
            tgt_avg_cy = sum(tgt_cys) / len(tgt_cys)
            if all(
                e_idx < len(slots) and ((slots[e_idx][0][1] + slots[e_idx][0][3]) * 0.5) >= tgt_avg_cy + low_glow_gap
                for e_idx in extra
            ):
                log.info(
                    "[红藤] 选牌核验：目标 %s 已全部弹起，忽略高度明显偏低的疑似亮边误检槽位 %s（防反手误选）",
                    sorted(target_slots),
                    sorted(extra),
                )
                return True

    # 精细纠偏 1 次：
    # - 仅多选 1 张时只点取消那 1 张，绝不暴力点击「重置」把已经选好的 4~5 张大牌全部放下！
    # - 仅在真正误选 >= 2 张非目标牌时才使用「重置」清盘重选；
    # - 发现漏选时直接补点漏掉的槽位。
    log.info("[红藤] 选牌核验发现偏差（期望槽位 %s，实际弹起 %s），执行精确纠偏", sorted(target_slots), sorted(actual_selected))
    deselected_prev_cy: dict[int, float] = {}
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
                deselected_prev_cy[s_idx] = (ry0 + ry1) * 0.5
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
            # 防反手误选撤销：若刚对某个槽位执行「纠偏取消」，结果该槽位反而明显上移 (>=18px)，
            # 说明刚才误把未选中牌点选中了——立刻再点一次落平，杜绝带错牌出牌/弃牌！
            if deselected_prev_cy and final_selected != target_slots:
                undone_any = False
                accidental_lift = max(14.0, ref_card_h * 0.10)
                for s_idx, prev_cy in deselected_prev_cy.items():
                    if s_idx in final_selected and s_idx < len(slots2):
                        r2 = slots2[s_idx][0]
                        cur_cy = (r2[1] + r2[3]) * 0.5
                        if cur_cy <= prev_cy - accidental_lift:
                            log.info("[红藤] 检测到纠偏取消槽位%d反而触发弹起（y %.0f->%.0f），立即补点落平撤销误选", s_idx + 1, prev_cy, cur_cy)
                            _click_ref_point(ctx, chk2, (r2[0] + r2[2]) / 2, cur_cy, f"纠偏撤销误选槽位{s_idx + 1}", cooldown_s=0.24)
                            undone_any = True
                if undone_any:
                    return (final_selected - set(deselected_prev_cy)) == target_slots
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
    directive: StrategyDirective | None = None,
) -> tuple[int, ...]:
    """根据火漆效果策略与 AI 流派指令挑选要施加印记/改造/摧毁的手牌下标。"""
    if need_cards <= 0 or len(hand_cards) < need_cards:
        return ()
    pref_set = set(preferred_indices)
    dir_suit = directive.target_suit if directive is not None else None
    dir_pref_ranks = set(directive.prefer_ranks) if directive is not None else set()
    dir_hold_ranks = set(directive.hold_ranks) if directive is not None else set()
    # 排除本身已是无面混沌牌的槽位（避免重复把混沌/改色/正面印记浪费在混沌牌上）
    regular_idxs = [i for i in range(len(hand_cards)) if not hand_cards[i].card.is_stone]
    idxs = regular_idxs if len(regular_idxs) >= need_cards else list(range(len(hand_cards)))

    if target_mode == "lowest":
        # 摧毁/混沌转化：避开即将打出的核心牌、AI 主攻花色与核心点数，专挑非主攻废牌精简牌库
        idxs.sort(
            key=lambda i: (
                i in pref_set,
                hand_cards[i].card.rank in dir_pref_ranks or hand_cards[i].card.rank in dir_hold_ranks,
                bool(dir_suit and hand_cards[i].card.suit == dir_suit),
                hand_cards[i].card.rank,
            )
        )
    elif target_mode == "hold_keep":
        # 留手触发印记（如蛰伏 ×1.5）：优先贴在 AI 指定的留手点数或非出牌核心的牌上
        idxs.sort(
            key=lambda i: (
                i in pref_set,
                hand_cards[i].card.rank not in dir_hold_ranks,
                hand_cards[i].card.rank,
            )
        )
    elif target_mode == "non_suit" and target_suit is not None:
        # 改花色凑同花：优先改造非目标花色且高点数的牌，让同花分更高
        idxs.sort(key=lambda i: (hand_cards[i].card.suit == target_suit, -hand_cards[i].card.rank))
    else:
        # 打出计分强化印记（愉悦/加传闻/加可信度）：优先贴在即将打出的核心牌或 AI 主攻花色/点数上
        idxs.sort(
            key=lambda i: (
                i in pref_set,
                hand_cards[i].card.rank in dir_pref_ranks,
                bool(dir_suit and hand_cards[i].card.suit == dir_suit),
                hand_cards[i].card.rank,
            ),
            reverse=True,
        )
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
    only_pre_decision: bool = False,
) -> WaxInstruction | None:
    """点击右侧已持有的火漆印章，读懂效果并择机触发「使用」；返回已触发的 WaxInstruction 供 wax_select 页面精准选牌。

    当 ``only_pre_decision=True`` 时，仅触发不依赖牌桌 AI 具体出牌决策的火漆（永久染色/线索翻倍），
    避免先耗 10~28s 调完牌桌 AI 再改花色导致决策作废重调。
    """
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
            if only_pre_decision and inst.effect_kind not in ("suit_convert", "clue_double"):
                ctx.click_norm(0.50, 0.25, cooldown_s=0.18)
                continue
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
    preferred_order: Sequence[str] = (),
) -> tuple[list[InformantEffect], int]:
    """按结算最优顺序自动拖动重排左侧知情者（常规按加算在前/乘算在后；存在位置联动卡时优先遵循 AI preferred_order）。

    自动按实际数量 ``len(effects)`` 生成动态叠瓦槽位坐标（完美兼容 5/6/7/8+ 任意槽位数）。
    返回 ``(重排后的效果列表, 实际执行拖动次数)``。
    """
    pts = list(slot_points) if slot_points is not None else compute_informant_slot_points(len(effects), in_shop=in_shop)
    n = min(len(effects), len(pts))
    if n < 2:
        return list(effects), 0
    cur = list(effects[:n])
    moves = plan_informant_reorder_moves(cur, preferred_order=preferred_order)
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
            "[红藤] 自动拖动排序知情者（%s）：将「%s」从槽位 %d 拖至槽位 %d（共 %d 槽，过冲 %.3f）",
            "AI位置联动" if preferred_order else "加算在前、乘算在后",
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


def _scan_and_prune_informants(
    ctx: BotContext,
    state: TableState,
    *,
    allow_sell: bool = True,
    reorder: bool = True,
    in_shop: bool = False,
    enhance_fn: Callable[[InformantEffect], InformantEffect] | None = None,
    preferred_order: Sequence[str] = (),
) -> tuple[list[InformantEffect], bool]:
    """扫描左侧已持有知情者实时弹窗效果供算牌使用；排序前先应用 AI 词条编译缓存，并按最优结算顺序拖动重排。"""
    count = max(0, min(12, int(state.informants_used)))
    if count <= 0:
        return [], False
    slot_points = compute_informant_slot_points(count, in_shop=in_shop)

    scanned: list[tuple[int, InformantEffect, str, float]] = []
    last_frame = ctx.last_frame
    prev_popup_sig: tuple[str, str] | None = None
    for slot_idx in range(count):
        ctx.check_stop()
        pt = slot_points[slot_idx]
        ctx.click_norm(*pt, cooldown_s=0.36)
        try:
            pop_frame = ctx.grab()
            last_frame = pop_frame
        except BlackFrameError:
            break
        name, rarity, desc, _sell_btn = parse_informant_popup(
            pop_frame.image,
            ctx.ocr,
            in_shop=in_shop,
            slot_y=pt[1] if in_shop else None,
        )
        # 防进桌发牌动画吞点击导致连续槽位读串上一张卡的旧浮层：若与上一槽完全相同，补等并重点击 1 次确认
        if slot_idx > 0 and (name or desc) and (name, desc) == prev_popup_sig:
            ctx.sleep(0.25)
            ctx.click_norm(*pt, cooldown_s=0.38)
            try:
                retry_frame = ctx.grab()
                last_frame = retry_frame
                r_name, r_rar, r_desc, _ = parse_informant_popup(
                    retry_frame.image,
                    ctx.ocr,
                    in_shop=in_shop,
                    slot_y=pt[1] if in_shop else None,
                )
                if r_name or r_desc:
                    name, rarity, desc = r_name, r_rar, r_desc
            except BlackFrameError:
                pass
        if not name and not desc:
            log.info("[红藤] 扫描知情者 %d/%d：弹窗未检出文字，跳过该槽", slot_idx + 1, count)
            continue
        prev_popup_sig = (name, desc)
        eff = parse_informant_effect(name, desc)
        if enhance_fn is not None:
            eff = enhance_fn(eff)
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
                _, _, _, sell_btn = parse_informant_popup(
                    sell_frame.image,
                    ctx.ocr,
                    in_shop=in_shop,
                    slot_y=slot_points[w_idx][1] if in_shop else None,
                )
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
    # 扫描完整（每张槽位均被成功读取）且 >=2 张知情者时，按当前最新槽位数动态算坐标并执行最少步数拖拽重排
    if reorder and len(effects) >= 2 and (len(effects) == count - (1 if sold else 0)):
        effects, drag_cnt = _reorder_informants_by_priority(
            ctx,
            last_frame,
            effects,
            in_shop=in_shop,
            preferred_order=preferred_order,
        )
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

    prev_shop_sig: tuple[str, str] | None = None
    for slot_idx in range(count):
        ctx.check_stop()
        ctx.click_norm(*slot_points[slot_idx], cooldown_s=0.36)
        try:
            pop_frame = ctx.grab()
        except BlackFrameError:
            break
        name, rarity, desc, sell_btn = parse_informant_popup(
            pop_frame.image,
            ctx.ocr,
            in_shop=True,
            slot_y=slot_points[slot_idx][1],
        )
        if slot_idx > 0 and (name or desc) and (name, desc) == prev_shop_sig:
            ctx.sleep(0.25)
            ctx.click_norm(*slot_points[slot_idx], cooldown_s=0.38)
            try:
                retry_frame = ctx.grab()
                r_name, r_rar, r_desc, r_sell = parse_informant_popup(
                    retry_frame.image,
                    ctx.ocr,
                    in_shop=True,
                    slot_y=slot_points[slot_idx][1],
                )
                if r_name or r_desc:
                    name, rarity, desc, sell_btn = r_name, r_rar, r_desc, r_sell
            except BlackFrameError:
                pass
        if not name and not desc:
            continue
        prev_shop_sig = (name, desc)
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
    _, _, _, sell_btn = parse_informant_popup(
        sell_frame.image,
        ctx.ocr,
        in_shop=True,
        slot_y=slot_points[w_idx][1],
    )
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


def _sell_owned_informants_in_shop(
    ctx: BotContext,
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    sell_slots: Sequence[int],
) -> tuple[list[InformantEffect], int]:
    """按 AI 指定的 0-based 槽位降序在商店内安全出售旧知情者（二次 OCR 校验非宿命且存在出售按钮）。"""
    cur_list = list(owned_informants)
    cur_count = max(0, min(12, int(state.informants_used)))
    if cur_count <= 0 or not sell_slots:
        return cur_list, 0

    sold_cnt = 0
    # 严格降序出售：先卖下方槽位，避免上方卡片移除导致下方槽位上移错位
    for slot_idx in sorted({int(i) for i in sell_slots if 0 <= int(i) < cur_count}, reverse=True):
        ctx.check_stop()
        pts = compute_informant_slot_points(cur_count, in_shop=True)
        if slot_idx >= len(pts):
            continue
        ctx.click_norm(*pts[slot_idx], cooldown_s=0.36)
        try:
            pop_frame = ctx.grab()
        except BlackFrameError:
            break
        name, rarity, desc, sell_btn = parse_informant_popup(
            pop_frame.image,
            ctx.ocr,
            in_shop=True,
            slot_y=pts[slot_idx][1],
        )
        # 若动态小框偶发未框到「出售」且未见宿命，补用完整 shop_informant_popup 复检一次（防槽位 1 漏判）
        if sell_btn is None and "宿命" not in desc and "无法卖出" not in desc:
            n2, r2, d2, sb2 = parse_informant_popup(
                pop_frame.image,
                ctx.ocr,
                in_shop=True,
                slot_y=None,
            )
            if sb2 is not None:
                sell_btn = sb2
                if not name:
                    name = n2
                if not rarity:
                    rarity = r2
                if not desc:
                    desc = d2

        known_eff = cur_list[slot_idx] if slot_idx < len(cur_list) else None
        known_fate = known_eff is not None and ("宿命" in known_eff.raw_text or "无法卖出" in known_eff.raw_text)
        display_name = name
        if (
            not display_name
            or display_name.startswith(("+", "＋", "×", "x", "X"))
            or len(display_name) <= 2
            and any(ch.isdigit() for ch in display_name)
        ):
            display_name = (known_eff.name if known_eff is not None and known_eff.name else "") or display_name or "未知"

        if sell_btn is None or known_fate or "宿命" in desc or "无法卖出" in desc:
            log.info("[红藤·AI] 安全跳过出售槽位 %d（%s）：无出售按钮或含宿命词条", slot_idx + 1, display_name)
            ctx.click_norm(0.50, 0.20, cooldown_s=0.22)
            continue
        log.info(
            "[红藤·AI] 商店卖卡换购：出售槽位 %d 的%s知情者「%s」",
            slot_idx + 1,
            rarity or "普通",
            display_name,
        )
        ctx.click_match(sell_btn, pop_frame, cooldown_s=1.00)
        sold_cnt += 1
        cur_count = max(0, cur_count - 1)
        if slot_idx < len(cur_list):
            cur_list.pop(slot_idx)
    return cur_list, sold_cnt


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
    memory_store: RunMemoryStore | None = None,
    effect_cache: InformantEffectCache | None = None,
    ai_client: OpenAICompatClient | None = None,
) -> str:
    """「红藤秘弈」全自动纯视觉任务入口（接入 BotContext、AI 战略大脑、战局记忆与 F8 急停）。"""
    cfg = (config or RedvineConfig()).normalized()
    ai_cfg = cfg.ai_settings()
    # 离线单测 / dry_run 且未显式注入 mock ai_client 时严禁发起真实网络请求
    ai_live_allowed = ai_cfg.is_ready and (not ctx.dry_run or ai_client is not None)
    mem_store = memory_store if memory_store is not None else RunMemoryStore()
    eff_cache = effect_cache if effect_cache is not None else InformantEffectCache()
    one_shot = bool(ctx.dry_run) if single_step is None else bool(single_step)
    if not one_shot:
        ai_tag = f" | AI大脑:{ai_cfg.model}" if ai_live_allowed else ""
        log.info(
            "[红藤] 全自动竞秘已启动（起步：%s%s），正在识别当前游戏画面...",
            "大世界自动导航 / 局内接管" if cfg.entry_mode == "world" else "仅局内接管",
            ai_tag,
        )
    ctx.wait_foreground(timeout_s=8.0)

    active_character_index = int(cfg.character_index)
    tracker = DeckTracker(character_index=active_character_index)
    calibrator = ScoreCalibrator()
    # 记录最近一次出牌用于下一帧实测得分闭环自校准：(round_index, hand_type, raw_pred_score, score_before)
    pending_score_check: tuple[int, str, int, int] | None = None
    # 记录本局商店购入的饮品牌型强化：hand_type -> (bonus_rumor, bonus_cred, levels)
    run_drink_upgrades: dict[str, tuple[int, float, int]] = {}
    counted_shop_drinks: set[tuple[int, int, str]] = set()
    # 记录本局已持有知情者词条（商店购入即记 + 满槽扫描同步），零额外耗时注入牌桌算牌与商店流派协同
    run_owned_informants: list[InformantEffect] = []
    counted_shop_informants: set[tuple[int, int, str]] = set()
    current_directive: StrategyDirective | None = None
    last_ai_reason = ""
    last_clues_seen = 0
    last_table_ai_sig: Any = None
    last_table_ai_override: Any = None
    shop_rerolled_round = -1
    shop_rerolls_in_round = 0
    shop_reroll_rollback_round = -1
    shop_last_reroll_sig: tuple[int, tuple[tuple[int, str], ...], int, int] | None = None
    shop_swaps_in_round = 0
    shop_exited_round = -1
    shop_empty_retries = 0
    shop_tracked_clues_round = -1
    shop_tracked_clues: int | None = None
    informant_synced_once = False
    informant_order_dirty = False
    last_sorted_informant_count = 0
    last_round = 0
    last_total_rounds = 8
    last_target_score = 300
    round_max_plays = 4
    last_slot_state: tuple[int, int, int, int] | None = None
    wax_attempts_round = -1
    wax_attempts_count = 0
    wax_pre_checked_round = -1
    wax_discard_checked_round = -1
    wax_select_stuck = 0
    pending_wax_inst: WaxInstruction | None = None
    pending_wax_pref_indices: tuple[int, ...] = ()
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
    force_switch_char_once = False
    char_id_miss_retries = 0
    char_scan_steps = 0
    char_locked_retries = 0
    completed_runs = 0
    cleared_runs = 0
    claimed_runs = 0
    skipped_runs = 0
    pending_result_claim_done = False
    pending_result_victory: bool | None = None
    pending_result_tag = ""
    actions_taken = 0

    def _enhance_effect_if_needed(eff: InformantEffect) -> InformantEffect:
        # 优先使用零 LLM 本地确定性词条编译（解锁零弃牌/末手/留手触发/成长卡实时当前值）
        eff = compile_informant_effect_local(eff)
        if not eff.conditional_uncertain and eff.is_recognized:
            return eff
        if not (ai_live_allowed and ai_cfg.parse_effects):
            return eff
        return enhance_informant_effect_with_ai(eff, ai_cfg, cache=eff_cache, client=ai_client)

    def _record_run_memory(victory: bool) -> None:
        if not cfg.ai_memory_enabled:
            return
        # 离线演练或使用 DryRunInput 的单测且未显式传入隔离 memory_store 时，绝不污染用户真实战局记忆
        if memory_store is None and (ctx.dry_run or isinstance(ctx.input, DryRunInput)):
            return
        reached_r = max(1, last_round)
        max_hand = calibrator.max_observed_play_score()
        inf_names = [e.name for e in run_owned_informants if e.name]
        # 过滤结算后过渡帧或未实际打出任何手牌导致的假 R1 失败局，避免污染战局记忆
        if not victory and reached_r <= 1 and max_hand <= 0 and not inf_names:
            log.info("[红藤] 跳过无效战局记忆：未打出有效手牌且无知情者（R%d/%d）", reached_r, max(1, last_total_rounds))
            return
        upg_summary: dict[str, int] = {}
        for ht, (br, bc, bl) in run_drink_upgrades.items():
            lvl_cnt = bl if bl > 0 else (1 if (br > 0 or bc > 0) else 0)
            if lvl_cnt > 0:
                upg_summary[ht] = lvl_cnt
        rec_mem = build_run_memory_record(
            character_index=active_character_index,
            difficulty=current_difficulty,
            victory=victory,
            reached_round=reached_r,
            total_rounds=max(1, last_total_rounds),
            max_single_hand=max_hand,
            final_clues=last_clues_seen,
            informant_names=inf_names,
            upgraded_hands=upg_summary,
            archetype=current_directive.archetype if current_directive is not None else "",
            takeaway=last_ai_reason if (victory and last_ai_reason) else "",
        )
        mem_store.append(rec_mem)
        log.info(
            "[红藤] 已记录战局记忆：角色0%d 难度%d %s（R%d/%d，流派=%s，知情者=%d）",
            rec_mem.character_index,
            rec_mem.difficulty,
            "通关" if victory else "失败",
            rec_mem.reached_round,
            rec_mem.total_rounds,
            rec_mem.archetype,
            len(rec_mem.informants),
        )

    def _reset_run_state() -> None:
        """统一清空单局所有跨回合追踪状态（含永久改牌库、得分自校准、知情者、AI 指令与饮品），根绝重开状态污染。"""
        nonlocal shop_rerolled_round, shop_rerolls_in_round, shop_reroll_rollback_round, shop_last_reroll_sig, shop_swaps_in_round, shop_exited_round, shop_empty_retries
        nonlocal shop_tracked_clues_round, shop_tracked_clues
        nonlocal informant_synced_once
        nonlocal informant_order_dirty, last_sorted_informant_count, current_directive, last_ai_reason, last_clues_seen
        nonlocal last_table_ai_sig, last_table_ai_override
        nonlocal last_round, last_total_rounds, last_target_score, round_max_plays, last_slot_state
        nonlocal wax_attempts_round, wax_attempts_count, wax_pre_checked_round, wax_discard_checked_round, wax_select_stuck, pending_wax_inst, pending_wax_pref_indices
        nonlocal informant_prune_last_round, select_verify_retries, speed_bumped, pending_score_check
        tracker.reset_run(character_index=active_character_index)
        calibrator.reset()
        pending_score_check = None
        run_drink_upgrades.clear()
        counted_shop_drinks.clear()
        run_owned_informants.clear()
        counted_shop_informants.clear()
        current_directive = None
        last_ai_reason = ""
        last_clues_seen = 0
        last_table_ai_sig = None
        last_table_ai_override = None
        round_protected_play_keys.clear()
        round_hold_keys.clear()
        pending_wax_inst = None
        pending_wax_pref_indices = ()
        shop_rerolled_round = -1
        shop_rerolls_in_round = 0
        shop_reroll_rollback_round = -1
        shop_last_reroll_sig = None
        shop_swaps_in_round = 0
        shop_exited_round = -1
        shop_empty_retries = 0
        shop_tracked_clues_round = -1
        shop_tracked_clues = None
        informant_synced_once = False
        informant_order_dirty = False
        last_sorted_informant_count = 0
        last_round = 0
        last_total_rounds = 8
        last_target_score = 300
        round_max_plays = 4
        last_slot_state = None
        wax_attempts_round = -1
        wax_attempts_count = 0
        wax_pre_checked_round = -1
        wax_discard_checked_round = -1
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
        if page == "table":
            shop_exited_round = -1
            shop_empty_retries = 0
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
            if cfg.character_index > 0 and not target_char_reached:
                if cur_char_id is None:
                    # 若刚从明确不符的角色选关页退回且角色编号漏读，直接按 E 切下一角色，严禁盲点「挑战」死循环
                    if force_switch_char_once:
                        force_switch_char_once = False
                        if char_scan_steps >= CHARACTER_COUNT:
                            return f"未能在角色列表切换到目标角色 0{cfg.character_index}，已安全停止"
                        char_scan_steps += 1
                        log.info(
                            "[红藤] 角色选择页未读出当前编号，按退回切换指令按 E 切换下一角色 (目标 0%d, %d/%d)",
                            cfg.character_index,
                            char_scan_steps,
                            CHARACTER_COUNT,
                        )
                        ctx.press("e", cooldown_s=0.65)
                        actions_taken += 1
                        if one_shot:
                            return f"[演练] 角色选择页未读出编号，计划按 E 切换下一角色（目标 0{cfg.character_index}）"
                        continue
                    char_id_miss_retries += 1
                    if one_shot:
                        return f"[演练] 角色选择页未能识别当前角色编号（目标 0{cfg.character_index}），未发送输入"
                    if char_id_miss_retries <= 3:
                        log.info(
                            "[红藤] 角色选择页暂未识别出角色编号，等待重读 (%d/3，目标 0%d)",
                            char_id_miss_retries,
                            cfg.character_index,
                        )
                        ctx.sleep(0.5)
                        continue
                    return f"角色选择页连续未能识别当前角色编号（目标 0{cfg.character_index}），已安全停止避免误进关卡"
                char_id_miss_retries = 0
                force_switch_char_once = False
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
                    force_switch_char_once = True
                    char_id_miss_retries = 0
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
            shop_exited_round = -1
            shop_empty_retries = 0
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
            shop_exited_round = -1
            shop_empty_retries = 0
            # 继承上一帧有效槽位与回合号作为兜底，防止偶发过渡动画遮挡漏识回合号或槽位时跌回 R1/0 误清整局追踪表
            base_hud = TableState(
                round_index=max(1, int(last_round)) if last_round > 0 else 1,
                total_rounds=max(1, int(last_total_rounds)),
                informants_used=last_slot_state[0] if last_slot_state is not None else 0,
                informants_cap=last_slot_state[1] if last_slot_state is not None else 5,
                wax_used=last_slot_state[2] if last_slot_state is not None else 0,
                wax_cap=last_slot_state[3] if last_slot_state is not None else 2,
            )
            state = parse_table_hud(
                frame.image,
                ctx.ocr,
                base_state=base_hud,
                action_lines=page_res.action_lines,
                read_speed=(cfg.auto_speed_up and not speed_bumped),
            )
            state.character_index = active_character_index
            # 跨局回退守卫：必须同时确认回退至 R1、当前 0 分且目标分为低分新局（<=600 且明显低于上局目标），
            # 彻底杜绝 R9->商店结算过渡帧漏读回合号误把整局知情者/饮品/校准全清零！
            if last_round > 1 and 1 <= state.round_index < last_round:
                is_genuine_new_run = (
                    state.round_index == 1
                    and state.my_score == 0
                    and 0 < state.target_score <= 600
                    and (last_target_score <= 0 or state.target_score < int(last_target_score * 0.6))
                )
                if is_genuine_new_run:
                    log.info(
                        "[红藤] 检测到新局从 R%d 回退至 R%d（目标 %d），自动重置单局知情者与饮品追踪状态",
                        last_round,
                        state.round_index,
                        state.target_score,
                    )
                    _reset_run_state()
                else:
                    # 过渡帧偶发误读小回合号时维持上一有效回合号，绝不破坏已追踪状态
                    state.round_index = last_round
                    state.total_rounds = max(state.total_rounds, last_total_rounds)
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

            for ht, (b_rumor, b_cred, b_lvl) in run_drink_upgrades.items():
                if b_rumor or b_cred:
                    state.apply_drink_upgrade(ht, add_rumor=b_rumor, add_cred=b_cred)
                elif b_lvl > 0:
                    state.apply_drink_upgrade(ht, levels=b_lvl)

            # 实机得分闭环自校准：对比上一手实际得分增量与理论原始估算，自动纠偏虚高或隐藏倍率
            if pending_score_check is not None:
                p_round, p_htype, p_raw_pred, p_before = pending_score_check
                if state.round_index == p_round and state.my_score > p_before:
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
                elif state.round_index != p_round:
                    pending_score_check = None

            calibrator.apply_to_state(state)

            last_slot_state = (
                state.informants_used,
                state.informants_cap,
                state.wax_used,
                state.wax_cap,
            )
            if state.round_index != last_round:
                tracker.reset_round()
                round_protected_play_keys.clear()
                round_hold_keys.clear()
                pending_wax_inst = None
                pending_score_check = None
                last_round = state.round_index
                round_max_plays = max(1, int(state.plays_left))
            else:
                round_max_plays = max(round_max_plays, int(state.plays_left))
            if state.total_rounds > 0:
                last_total_rounds = int(state.total_rounds)
            if state.target_score > 0:
                last_target_score = int(state.target_score)
            if state.clues >= 0:
                last_clues_seen = int(state.clues)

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
                pref_ord = current_directive.preferred_order if current_directive is not None else ()
                scanned_infs, _ = _scan_and_prune_informants(
                    ctx,
                    state,
                    allow_sell=False,
                    reorder=True,
                    in_shop=False,
                    enhance_fn=_enhance_effect_if_needed,
                    preferred_order=pref_ord,
                )
                if scanned_infs:
                    run_owned_informants = list(scanned_infs)
                    log.info(
                        "[红藤] 已同步并按结算最优顺序排列 %d 张知情者（乘算卡 %d 张）",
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
            # 选牌核验失败重试兜底：若上一轮有残留弹起牌，先点一次「重置」落平手牌再重认并决策，
            # 绝不拿半弹起残帧重算触发“改口推荐 -> 重置 -> 反复点击”循环！
            if (
                not one_shot
                and not ctx.dry_run
                and select_verify_retries > 0
                and "reset" in page_res.buttons
                and any(hc.selected for hc in hand_cards)
            ):
                log.info("[红藤] 选牌重试前检测到残留弹起牌，先点击「重置」落平全部手牌再重新识别")
                ctx.click_match(page_res.buttons["reset"], frame, cooldown_s=0.45)
                continue
            # 实机发牌动画缓冲保护：
            # 刚弃牌/出牌后新牌从牌库飞入需要 ~1.5~2.2s 落定；一旦缺少任意 1 张手牌（或漏读 N/M 且识别 <5 张）
            # 绝不急着拿半成品手牌（尤其是弃牌刚归 0 时）强行出牌，最多等待 4 帧让手牌完整落稳。
            incomplete_hand = (
                (expected_cnt is not None and expected_cnt >= 3 and len(hand_cards) < expected_cnt)
                or (expected_cnt is None and len(hand_cards) < 5 and state.deck_remaining > 0)
            )
            if not one_shot and not ctx.dry_run and incomplete_hand and low_hand_retries < 4:
                low_hand_retries += 1
                log.info(
                    "[红藤] 本帧手牌识别不完整 (%d/%s)，等待发牌动画落定后重试 (%d/4)",
                    len(hand_cards),
                    str(expected_cnt) if expected_cnt is not None else "?",
                    low_hand_retries,
                )
                # 第 2 次仍识别不完整且存在「重置」按钮时，轻点一次重置让残留弹起的牌全部落平再重认
                if low_hand_retries == 2 and "reset" in page_res.buttons and any(hc.selected for hc in hand_cards):
                    log.info("[红藤] 检测到部分牌处于弹起态且识别不完整，点击「重置」落平手牌后重新识别")
                    ctx.click_match(page_res.buttons["reset"], frame, cooldown_s=0.45)
                else:
                    ctx.sleep(0.55)
                continue
            if not one_shot and not ctx.dry_run and incomplete_hand:
                if not hand_cards:
                    raise RuntimeError(
                        "连续多次未能识别到红藤秘弈手牌（0 张）。"
                        "请检查：① 游戏窗口是否为标准 16:9 比例；② 是否开启了 HDR / 夜间护眼暖色滤镜；"
                        "③ 鼠标或其它弹窗是否遮挡了底部手牌区。"
                    )
                log.warning(
                    "[红藤] 手牌多次重试后仍识别为 %d/%s（可能受特殊牌面/滤镜/分辨率影响），"
                    "将基于已识别出的 %d 张手牌继续决策",
                    len(hand_cards),
                    str(expected_cnt) if expected_cnt is not None else "?",
                    len(hand_cards),
                )
            low_hand_retries = 0
            wax_select_stuck = 0

            cards = [hc.card for hc in hand_cards]
            tracker.observe_hand(cards)
            obs_avgs = calibrator.observed_hand_averages()
            if not ai_live_allowed:
                current_directive = synthesize_strategy_directive(
                    state,
                    run_owned_informants,
                    observed_hand_avgs=obs_avgs,
                    deck_suit_counts=tracker.suit_counts(),
                )
            rec = recommend_action(
                cards,
                tracker,
                state,
                informants=run_owned_informants or None,
                protected_discard_keys=round_protected_play_keys,
                hold_keys=round_hold_keys,
                directive=current_directive,
                observed_hand_avgs=obs_avgs,
            )

            # 实机前置火漆：不依赖 AI 出牌决策的火漆（永久染色/线索翻倍）在调用牌桌 AI 之前先行处理，
            # 避免先花 10~28s 调完 AI 再用染色改手牌导致刚才的 AI 决策作废重调
            if state.round_index != wax_attempts_round:
                wax_attempts_round = state.round_index
                wax_attempts_count = 0
                wax_discard_checked_round = -1
            if (
                not one_shot
                and not ctx.dry_run
                and ai_live_allowed
                and ai_cfg.table_mode == "always"
                and state.wax_used > 0
                and wax_pre_checked_round != state.round_index
                and wax_attempts_count < 3
                and hand_cards
                and not rec.win_now
            ):
                wax_pre_checked_round = state.round_index
                pre_inst = _try_use_wax_seals(
                    ctx,
                    state,
                    hand_cards=hand_cards,
                    rec=rec,
                    only_pre_decision=True,
                )
                if pre_inst is not None:
                    wax_attempts_count += 1
                    pending_wax_inst = pre_inst
                    pending_wax_pref_indices = rec.indices if (rec.action == "play" and rec.indices) else ()
                    actions_taken += 1
                    ctx.sleep(0.55)
                    continue

            # 牌桌 AI 决策（支持「常规出牌全程 AI」与「仅生死局复核」；可靠一击斩杀直接本地秒出，
            # 若斩杀仅靠高校准放大(>1.8x)勉强过线(<1.35倍差额)，或该牌型历史实测最高分远低于当前差额，
            # 仍交由 AI 结合实测均分复核彻底杜绝假斩杀！）
            rec_scale = float(state.score_scale_by_hand.get(rec.hand_type, state.global_score_scale)) if rec.hand_type else 1.0
            late_pair_edge_kill = (
                rec.hand_type == "one_pair"
                and state.round_index >= 8
                and rec.estimated_score < int(state.score_gap * 1.25)
            )
            obs_max_ht = calibrator.max_real_sample(rec.hand_type) if rec.hand_type else 0
            has_last_play_boost = (
                state.plays_left == 1
                and any(e.condition_tag == "last_play" and e.mult_cred > 1.0 for e in run_owned_informants)
            )
            unproven_vs_observed = (
                obs_max_ht > 0
                and not has_last_play_boost
                and int(round(obs_max_ht * 1.30)) < state.score_gap
            )
            reliable_win_now = bool(
                rec.win_now
                and not late_pair_edge_kill
                and not unproven_vs_observed
                and (rec_scale <= 1.8 or rec.estimated_score >= int(state.score_gap * 1.35))
            )
            want_table_ai = False
            if ai_live_allowed and cards and rec.action in ("play", "discard") and not reliable_win_now:
                if ai_cfg.table_mode == "always":
                    want_table_ai = state.plays_left > 0
                elif ai_cfg.table_mode == "rescue":
                    want_table_ai = (
                        state.plays_left == 1
                        and state.score_gap > 0
                        and (rec.estimated_score < state.score_gap or not reliable_win_now)
                    )

            if want_table_ai:
                table_ai_sig = (
                    state.round_index,
                    state.my_score,
                    state.target_score,
                    state.plays_left,
                    state.discards_left,
                    tuple(c.key for c in cards),
                    frozenset(round_hold_keys),
                )
                reused_table_ai = False
                if table_ai_sig == last_table_ai_sig and last_table_ai_override is not None:
                    ai_override = last_table_ai_override
                    reused_table_ai = True
                else:
                    top_play_payload = [
                        {
                            "indices": list(cand.indices),
                            "cards": [c.label for c in cand.cards],
                            "hand": cand.breakdown.hand_name,
                            "score": int(cand.effective_score),
                        }
                        for cand in rec.alternatives[:4]
                    ]
                    prot_idxs = [i for i, c in enumerate(cards) if c.key in round_protected_play_keys]
                    hold_idxs = [i for i, c in enumerate(cards) if c.key in round_hold_keys or c.hold_mult > 1.0]
                    ai_override = decide_table_action_with_ai(
                        ai_cfg,
                        hand=cards,
                        state=state,
                        owned_informants=run_owned_informants,
                        deck_suit_counts=tracker.suit_counts(),
                        deck_rank_counts=tracker.rank_counts(),
                        deck_remaining=tracker.remaining_count,
                        local_action=rec.action,
                        local_indices=rec.indices,
                        local_est_score=rec.estimated_score,
                        local_reason=rec.reason,
                        top_play_options=top_play_payload,
                        protected_play_indices=prot_idxs,
                        hold_indices=hold_idxs,
                        observed_hand_scores=calibrator.summary_text(),
                        directive=current_directive,
                        client=ai_client,
                    )
                    ctx.check_stop()
                    last_table_ai_sig = table_ai_sig
                    last_table_ai_override = ai_override
                if ai_override is not None:
                    ov_cards = tuple(cards[i] for i in ai_override.indices)
                    tag_prefix = "AI牌桌决策" if ai_cfg.table_mode == "always" else "AI生死复核"
                    if ai_override.action == "play":
                        ov_bd = score_hand(ov_cards, state, informants=run_owned_informants or None)
                        # 同步计算留手触发倍率（蛰伏印记 + AI 编译的留手知情者），防斩杀误判与自校准污染
                        ov_idx_set = set(ai_override.indices)
                        ov_hold_m = 1.0
                        hold_effs = [
                            e
                            for e in run_owned_informants
                            if not e.conditional_uncertain
                            and e.hold_trigger_mult > 1.0
                            and e.condition_tag in ("held_rank", "held_face")
                        ]
                        for j, cj in enumerate(cards):
                            if j in ov_idx_set:
                                continue
                            hm = cj.hold_mult if cj.hold_mult > 1.0 else (1.5 if cj.key in round_hold_keys else 1.0)
                            ov_hold_m *= hm
                            if not cj.is_stone:
                                for he in hold_effs:
                                    if he.condition_tag == "held_face" and cj.is_face:
                                        ov_hold_m *= he.hold_trigger_mult
                                    elif he.condition_tag == "held_rank" and cj.rank in he.hold_trigger_ranks:
                                        ov_hold_m *= he.hold_trigger_mult
                        ov_eff_score = int(round(ov_bd.total_score * ov_hold_m))
                        from svhp.activities.redvine.solver import PlayCandidate

                        ov_cand = PlayCandidate(
                            indices=ai_override.indices,
                            cards=ov_cards,
                            breakdown=ov_bd,
                            effective_score=ov_eff_score,
                            hold_mult=round(ov_hold_m, 4),
                        )
                        rec = ActionRecommendation(
                            action="play",
                            indices=ai_override.indices,
                            cards=ov_cards,
                            hand_type=ov_bd.hand_type,
                            hand_name=ov_bd.hand_name,
                            estimated_score=ov_eff_score,
                            reason=f"{tag_prefix}：{ai_override.reason}",
                            win_now=(state.score_gap > 0 and ov_eff_score >= state.score_gap),
                            alternatives=(ov_cand,) + tuple(rec.alternatives[:2]),
                        )
                    else:
                        ov_ev = classify_hand(ov_cards)
                        rec = ActionRecommendation(
                            action="discard",
                            indices=ai_override.indices,
                            cards=ov_cards,
                            hand_type=ov_ev.hand_type,
                            hand_name="AI策略弃牌",
                            estimated_score=rec.estimated_score,
                            reason=f"{tag_prefix}：{ai_override.reason}",
                            alternatives=rec.alternatives,
                        )
                    if not reused_table_ai:
                        diag_tag = f", {ai_override.diag}" if ai_override.diag else ""
                        log.info(
                            "[红藤·AI] %s (%.0fms%s) -> %s（%s）",
                            tag_prefix,
                            ai_override.elapsed_ms,
                            diag_tag,
                            rec.summary_text(cfg.advisor_display),
                            ai_override.reason,
                        )

            # 实机火漆择机使用：弃牌阶段最多检查 1 次（专供摧毁/复制类火漆，不消耗出牌期预算），
            # 确保真正出牌阶段(action=="play") 100% 享有 3 次火漆触发机会，「献礼/取悦」绝不再因前3次弃牌耗光预算而憋死！
            if not one_shot and not ctx.dry_run and state.wax_used > 0 and hand_cards:
                allow_wax_check = False
                if rec.action == "play":
                    allow_wax_check = wax_attempts_count < 3
                elif rec.action == "discard":
                    allow_wax_check = wax_discard_checked_round != state.round_index
                if allow_wax_check:
                    if rec.action == "play":
                        wax_attempts_count += 1
                    else:
                        wax_discard_checked_round = state.round_index
                    used_inst = _try_use_wax_seals(ctx, state, hand_cards=hand_cards, rec=rec)
                    if used_inst is not None:
                        pending_wax_inst = used_inst
                        pending_wax_pref_indices = rec.indices if (rec.action == "play" and rec.indices) else ()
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
                # 记录未校准前的理论原始得分，用于下一帧计算真实/理论自校准比值（计入留手倍率防污染校准器）
                raw_st = TableState(
                    plays_left=state.plays_left,
                    discards_left=state.discards_left,
                    hand_levels=dict(state.hand_levels),
                    hand_bonus_rumor=dict(state.hand_bonus_rumor),
                    hand_bonus_cred=dict(state.hand_bonus_cred),
                )
                raw_pred = score_hand(rec.cards, raw_st, informants=run_owned_informants or None).total_score
                hold_m = (
                    float(rec.alternatives[0].hold_mult)
                    if rec.alternatives and rec.alternatives[0].indices == rec.indices
                    else 1.0
                )
                raw_pred = max(1, int(round(raw_pred * max(1.0, hold_m))))
                pending_score_check = (state.round_index, rec.hand_type, raw_pred, state.my_score)
            else:
                pending_score_check = None
            if btn_key in page_res.buttons:
                ctx.click_match(page_res.buttons[btn_key], frame, cooldown_s=0.8)
            else:
                # 兜底点击中下出牌/弃牌按钮实机位置（避免点到下方手牌区）
                fallback_pt = (0.638, 0.640) if btn_key == "play" else (0.360, 0.641)
                ctx.click_norm(*fallback_pt, cooldown_s=0.8)
            if rec.cards:
                tracker.mark_consumed(rec.cards)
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
            # 若连续 2 次点确认仍滞留火漆选牌页（如特殊条件不满足），果断取消返回牌桌并结束本回合重复尝试
            if not one_shot and wax_select_stuck >= 2:
                wax_select_stuck = 0
                wax_attempts_count = 3
                pending_wax_inst = None
                pending_wax_pref_indices = ()
                if "cancel" in page_res.buttons:
                    log.warning("[红藤] 火漆选牌连续确认未生效，点击「取消」安全返回牌桌（本回合不再重复尝试）")
                    ctx.click_match(page_res.buttons["cancel"], frame, cooldown_s=0.6)
                    actions_taken += 1
                continue

            # 统一算本手最强出牌核心：优先沿用刚刚决定的出牌核心下标（确保留手火漆 100% 避开即将打出的牌），
            # 缺失时再结合真实在场知情者与饮品等级兜底计算，绝不用空壳 TableState 误判！
            pref_idxs: tuple[int, ...] = ()
            if hand_cards:
                if pending_wax_pref_indices and all(0 <= ix < len(hand_cards) for ix in pending_wax_pref_indices):
                    pref_idxs = pending_wax_pref_indices
                else:
                    try:
                        wax_eval_st = TableState(discards_left=0, informants=list(run_owned_informants))
                        for ht_w, (br_w, bc_w, bl_w) in run_drink_upgrades.items():
                            if br_w or bc_w:
                                wax_eval_st.apply_drink_upgrade(ht_w, add_rumor=br_w, add_cred=bc_w)
                            elif bl_w > 0:
                                wax_eval_st.apply_drink_upgrade(ht_w, levels=bl_w)
                        best_rec = recommend_action(
                            [hc.card for hc in hand_cards],
                            tracker,
                            wax_eval_st,
                            informants=run_owned_informants or None,
                            directive=current_directive,
                        )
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
                directive=current_directive,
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
                _select_and_verify_cards(
                    ctx,
                    frame,
                    hand_cards,
                    targets,
                    page_res.buttons,
                    hand_roi=REDVINE_ROIS["wax_hand_area"],
                    expected_count=expected_cnt,
                )
                if not ctx.dry_run:
                    ctx.sleep(0.2)
                ctx.click_match(page_res.buttons["confirm"], frame, cooldown_s=0.9)
                # 追踪刚强化的牌并同步记牌器永久改牌库（染色/摧毁/混沌转化实时刷新后续花色成牌概率）
                picked_cards = [hand_cards[i].card for i in targets]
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
                pending_wax_pref_indices = ()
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
                pending_wax_pref_indices = ()
                wax_select_stuck = 0
                actions_taken += 1
            if one_shot:
                return f"[演练] 火漆选牌：手牌不足（识别 {len(hand_cards)}/{need_cards}），计划点击「取消」"
            continue

        if page == "shop":
            # 退店防抖：同回合刚点击过「下一回合」且画面仍处于退店淡出/未点透态时，严禁再次调用 AI 规划或重复购卡！
            if not one_shot and not ctx.dry_run and shop_exited_round == last_round:
                if "next_round" in page_res.buttons:
                    log.info("[红藤] 商店退店过渡帧，补点「下一回合」并跳过重复商店规划")
                    ctx.click_match(page_res.buttons["next_round"], frame, cooldown_s=1.2)
                    actions_taken += 1
                else:
                    ctx.sleep(0.5)
                continue

            offers, clues = parse_shop_offers(frame.image, ctx.ocr)
            # 刷新/切页空商店过渡保护：刚点「更换」后新商品卡尚未渲染出来时，短等重抓，绝不拿兜底坐标盲点「下一回合」浪费刷新
            if (
                not one_shot
                and not ctx.dry_run
                and not offers
                and "next_round" not in page_res.buttons
                and shop_empty_retries < 3
            ):
                shop_empty_retries += 1
                log.info("[红藤] 商店商品加载过渡帧（未检出商品与按钮），等待刷新落定 (%d/3)", shop_empty_retries)
                ctx.sleep(0.55)
                continue
            shop_empty_retries = 0

            if shop_tracked_clues_round != last_round:
                shop_tracked_clues_round = last_round
                shop_tracked_clues = None
            if clues is not None:
                last_clues_seen = int(clues)
                shop_tracked_clues = int(clues)
            elif shop_tracked_clues is not None:
                clues = int(shop_tracked_clues)
                log.info("[红藤] 商店线索漏读，沿用同回合记账余额 %d 线索", clues)
            live_slots = parse_shop_slots(frame.image, ctx.ocr)
            inf_used, inf_cap, wax_used, wax_cap = live_slots or last_slot_state or (0, 5, 0, 2)
            st = TableState(
                round_index=max(1, last_round),
                total_rounds=max(1, last_total_rounds),
                clues=clues or 0,
                informants_used=inf_used,
                informants_cap=inf_cap,
                wax_used=wax_used,
                wax_cap=wax_cap,
                character_index=active_character_index,
                informants=list(run_owned_informants),
            )
            for ht, (b_rumor, b_cred, b_lvl) in run_drink_upgrades.items():
                if b_rumor or b_cred:
                    st.apply_drink_upgrade(ht, add_rumor=b_rumor, add_cred=b_cred)
                elif b_lvl > 0:
                    st.apply_drink_upgrade(ht, levels=b_lvl)
            # 战力缺口预测（中后期生死局检测）：
            # 使用最近实测稳态单手均分 × 单回合出牌数，对比下一关预期目标分；
            # 有效乘算数把仅末手/零弃牌触发的条件乘算折算为 0.5 张，且只要战力不足并存在空槽/缺乘算/可卖白板/高存款(>=25)，
            # 一律开启「危急破息连刷」找乘算核或主攻饮品，绝不揣着 41 线索死在 R10~R14！
            typical_play_sc = calibrator.typical_observed_play_score()
            max_play_sc = calibrator.max_observed_play_score()
            steady_play_sc = min(max_play_sc, typical_play_sc) if (max_play_sc > 0 and typical_play_sc > 0) else (typical_play_sc or max_play_sc)
            est_round_power = steady_play_sc * max(1, round_max_plays)
            next_est_target = int(round(max(300, last_target_score) * 1.45))
            owned_xmult_eff = effective_xmult_score(run_owned_informants)
            has_sellable_non_xmult = any(
                informant_order_priority(e)[0] < 2
                and "宿命" not in e.raw_text
                and "无法卖出" not in e.raw_text
                for e in run_owned_informants
            )
            urgent_power_gap = (
                last_round >= max(6, last_total_rounds // 2)
                and est_round_power > 0
                and est_round_power < int(next_est_target * 1.25)
                and (
                    inf_used < inf_cap
                    or owned_xmult_eff < 2.0
                    or has_sellable_non_xmult
                    or (clues or 0) >= 25
                )
            )
            if shop_rerolled_round != last_round:
                shop_rerolled_round = last_round
                shop_rerolls_in_round = 0
                shop_swaps_in_round = 0
                shop_last_reroll_sig = None
            elif (
                shop_last_reroll_sig is not None
                and shop_reroll_rollback_round != last_round
                and shop_last_reroll_sig[0] == last_round
                and offers
            ):
                # 核验上次「更换」是否被饮品升级动画吞掉：若剩余未售罄商品完全相同且余额未扣刷新费，回退本次刷新计数一次
                prev_r, prev_items, prev_clues_after_buys, prev_rcost = shop_last_reroll_sig
                cur_items = tuple(
                    (int(o.slot_index), o.name)
                    for o in offers
                    if not o.sold_out and o.name and "暂无" not in o.name
                )
                if (
                    prev_items
                    and cur_items == prev_items
                    and clues is not None
                    and int(clues) > prev_clues_after_buys - prev_rcost
                ):
                    shop_rerolls_in_round = max(0, shop_rerolls_in_round - 1)
                    shop_reroll_rollback_round = last_round
                    log.info(
                        "[红藤] 检测到上次刷新未生效（货架商品未变化且余额未扣刷费），回退刷新计数至 %d",
                        shop_rerolls_in_round,
                    )
                shop_last_reroll_sig = None

            # 中途续打或槽位追踪缺失时，先同步商店左侧在场知情者，防止 AI 误判空槽或卖错槽位
            if (
                not one_shot
                and not ctx.dry_run
                and inf_used > 0
                and len(run_owned_informants) != inf_used
            ):
                synced_shop_infs, _ = _scan_and_prune_informants(
                    ctx,
                    st,
                    allow_sell=False,
                    reorder=False,
                    in_shop=True,
                    enhance_fn=_enhance_effect_if_needed,
                )
                if synced_shop_infs:
                    run_owned_informants = list(synced_shop_infs)
                    st.informants = list(run_owned_informants)
                    informant_synced_once = True

            # 从「更换/刷新」按钮 OCR 动态解析实时刷新费（如 更换 5 / 更换 6），未识别时按递增估算兜底
            live_reroll_cost = 5 + shop_rerolls_in_round
            if "reroll" in page_res.buttons:
                parsed_rc = parse_first_int(page_res.buttons["reroll"].label)
                if parsed_rc is not None and 1 <= parsed_rc <= 50:
                    live_reroll_cost = parsed_rc

            late_lack_xmult = last_round >= max(7, int(round(last_total_rounds * 0.50))) and owned_xmult_eff < 2.0
            max_rerolls = 3 if (urgent_power_gap or late_lack_xmult) else 2

            if offers:
                offers_summary = ", ".join(
                    f"{int(o.slot_index) + 1}:{o.name}({o.kind}/{'售罄' if o.sold_out else ('免费' if o.price == 0 else f'{o.price}')})"
                    for o in offers
                )
                log.info(
                    "[红藤] 商店货架 R%d/%d 线索%d（知情者%d/%d 火漆%d/%d 刷费%d）[%s]",
                    max(1, last_round),
                    max(1, last_total_rounds),
                    clues or 0,
                    inf_used,
                    inf_cap,
                    wax_used,
                    wax_cap,
                    live_reroll_cost,
                    offers_summary,
                )

            # 优先尝试 AI 商店战略大脑（含战局记忆 Top-3 检索与本地合法性校验）；失败或未开启时无缝回退本地引擎
            ai_plan = None
            if ai_live_allowed and offers:
                ai_plan = plan_shop_with_ai(
                    ai_cfg,
                    offers=offers,
                    clues=clues or 0,
                    state=st,
                    owned_informants=run_owned_informants,
                    deck_suit_counts=tracker.suit_counts(),
                    difficulty=current_difficulty,
                    est_round_power=est_round_power,
                    next_est_target=next_est_target,
                    urgent_power_gap=urgent_power_gap,
                    observed_hand_scores=calibrator.summary_text(),
                    reroll_cost=live_reroll_cost,
                    rerolls_used=shop_rerolls_in_round,
                    max_rerolls=max_rerolls,
                    memory_store=mem_store,
                    client=ai_client,
                )
                ctx.check_stop()

            if ai_plan is not None:
                if ai_plan.directive.is_active:
                    prev_order = current_directive.preferred_order if current_directive is not None else ()
                    current_directive = ai_plan.directive
                    if ai_plan.directive.preferred_order and ai_plan.directive.preferred_order != prev_order:
                        informant_order_dirty = True
                if ai_plan.reason:
                    last_ai_reason = ai_plan.reason
                diag_tag = f", {ai_plan.diag}" if ai_plan.diag else ""
                log.info(
                    "[红藤·AI] 商店规划 (%.0fms, 参考%d局记忆%s) 流派=%s | 卖=%s 买=%s 刷=%s | %s",
                    ai_plan.elapsed_ms,
                    ai_plan.used_memories,
                    diag_tag,
                    ai_plan.directive.archetype or "默认",
                    [i + 1 for i in ai_plan.sell_owned_slots],
                    [i + 1 for i in ai_plan.buy_slots],
                    "是" if ai_plan.should_reroll else "否",
                    ai_plan.reason,
                )
                # 若 AI 建议卖旧卡换购且用户显式开启了「满槽自动卖卡换购」，先安全卖卡；
                # 卖卡成功后直接顺延执行本次 AI 已规划的 buy_order（不再重调 AI，根绝卖卡动画期误读线索放弃购买与多等 10s！）
                actual_sold_cnt = 0
                if (
                    not one_shot
                    and not ctx.dry_run
                    and ai_cfg.allow_auto_sell
                    and ai_plan.sell_owned_slots
                    and shop_swaps_in_round < 2
                ):
                    shop_swaps_in_round += 1
                    rem_infs, actual_sold_cnt = _sell_owned_informants_in_shop(
                        ctx,
                        st,
                        run_owned_informants,
                        ai_plan.sell_owned_slots,
                    )
                    if actual_sold_cnt > 0:
                        run_owned_informants = list(rem_infs)
                        inf_used = max(0, inf_used - actual_sold_cnt)
                        last_slot_state = (inf_used, inf_cap, wax_used, wax_cap)
                        if shop_tracked_clues is not None:
                            shop_tracked_clues = max(0, shop_tracked_clues + actual_sold_cnt * 2)
                        informant_order_dirty = True
                        actions_taken += actual_sold_cnt
                        ctx.sleep(0.55)
                        if not ai_plan.buy_slots:
                            continue
                offer_map = {int(o.slot_index): o for o in offers}
                # 卖卡后二次槽位/预算防线：若部分卖卡被现场宿命拦截或未成功，严禁盲目点击满槽买不进的知情者污染追踪表
                sim_inf = inf_used
                sim_wax = wax_used
                sim_clues = max(0, int(clues or 0)) + actual_sold_cnt * 2
                safe_buys: list[ShopOffer] = []
                for s in ai_plan.buy_slots:
                    off = offer_map.get(s)
                    if off is None or off.sold_out or off.price < 0 or off.price > sim_clues:
                        continue
                    if off.kind == "informant":
                        if sim_inf >= inf_cap:
                            log.info("[红藤·AI] 跳过购买「%s」：当前知情者仍满槽 (%d/%d)", off.name, sim_inf, inf_cap)
                            continue
                        sim_inf += 1
                    elif off.kind == "wax":
                        if sim_wax >= wax_cap:
                            continue
                        sim_wax += 1
                    sim_clues -= off.price
                    safe_buys.append(off)
                ai_buy_order = tuple(safe_buys)
                srec = ShopRecommendation(
                    buy_order=ai_buy_order,
                    scored_offers=(),
                    keep_reserve=0,
                    expected_interest=0,
                    should_reroll=ai_plan.should_reroll,
                    reason=f"[AI] {ai_plan.reason}",
                )
            else:
                # 零 LLM 本地确定性一体化商店大脑（融合 311 场历史胜局规律：卖卡腾位/凑钱 + 购卡 + 刷新 + 流派指令）
                if offers:
                    det_plan = plan_shop_deterministic(
                        offers,
                        clues or 0,
                        st,
                        owned_informants=run_owned_informants,
                        deck_suit_counts=tracker.suit_counts(),
                        est_round_power=est_round_power,
                        next_est_target=next_est_target,
                        urgent_power_gap=urgent_power_gap,
                        observed_hand_avgs=calibrator.observed_hand_averages(),
                        reroll_cost=live_reroll_cost,
                        rerolls_used=shop_rerolls_in_round,
                        max_rerolls=max_rerolls,
                        keep_interest=cfg.keep_interest,
                        allow_auto_sell=True,
                    )
                    if det_plan.directive.is_active:
                        current_directive = det_plan.directive
                    diag_tag = f", {det_plan.diag}" if det_plan.diag else ""
                    log.info(
                        "[红藤·算法] 商店规划 (%.1fms%s) 流派=%s | 卖=%s 买=%s 刷=%s | %s",
                        det_plan.elapsed_ms,
                        diag_tag,
                        det_plan.directive.archetype or "默认",
                        [i + 1 for i in det_plan.sell_owned_slots],
                        [i + 1 for i in det_plan.buy_slots],
                        "是" if det_plan.should_reroll else "否",
                        det_plan.reason,
                    )

                    actual_sold_cnt = 0
                    if (
                        not one_shot
                        and not ctx.dry_run
                        and det_plan.sell_owned_slots
                        and run_owned_informants
                        and shop_swaps_in_round < 2
                    ):
                        shop_swaps_in_round += 1
                        rem_infs, actual_sold_cnt = _sell_owned_informants_in_shop(
                            ctx,
                            st,
                            run_owned_informants,
                            det_plan.sell_owned_slots,
                        )
                        if actual_sold_cnt > 0:
                            run_owned_informants = list(rem_infs)
                            inf_used = max(0, inf_used - actual_sold_cnt)
                            last_slot_state = (inf_used, inf_cap, wax_used, wax_cap)
                            if shop_tracked_clues is not None:
                                shop_tracked_clues = max(0, shop_tracked_clues + actual_sold_cnt * 2)
                            informant_order_dirty = True
                            actions_taken += actual_sold_cnt
                            ctx.sleep(0.55)
                            if not det_plan.buy_slots:
                                continue
                    elif (
                        not one_shot
                        and not ctx.dry_run
                        and not run_owned_informants
                        and inf_used >= inf_cap
                        and shop_swaps_in_round < 2
                    ):
                        # 兜底：若牌桌尚未扫描出在场知情者清单但已满槽，沿用现场点槽扫描换购流程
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
                                ctx.sleep(0.55)
                                if best_off.buy_center is not None and inf_used < inf_cap:
                                    _click_ref_point(
                                        ctx,
                                        frame,
                                        best_off.buy_center[0],
                                        best_off.buy_center[1],
                                        f"商店购买:{best_off.name}",
                                        cooldown_s=0.45,
                                    )
                                    actions_taken += 1
                                    inf_key = (last_round, best_off.slot_index, best_off.name)
                                    if inf_key not in counted_shop_informants:
                                        counted_shop_informants.add(inf_key)
                                        eff = _enhance_effect_if_needed(parse_informant_effect(best_off.name, best_off.text))
                                        run_owned_informants.append(eff)
                                        inf_used = min(inf_cap, inf_used + 1)
                                    last_slot_state = (inf_used, inf_cap, wax_used, wax_cap)
                                    calibrator.decay_after_shop()
                                continue

                    offer_map = {int(o.slot_index): o for o in offers}
                    sim_inf = inf_used
                    sim_wax = wax_used
                    sim_clues = max(0, int(clues or 0)) + actual_sold_cnt * 2
                    safe_buys: list[ShopOffer] = []
                    for s in det_plan.buy_slots:
                        off = offer_map.get(s)
                        if off is None or off.sold_out or off.price < 0 or off.price > sim_clues:
                            continue
                        if off.kind == "informant":
                            if sim_inf >= inf_cap:
                                log.info("[红藤·算法] 跳过购买「%s」：当前知情者仍满槽 (%d/%d)", off.name, sim_inf, inf_cap)
                                continue
                            sim_inf += 1
                        elif off.kind == "wax":
                            if sim_wax >= wax_cap:
                                continue
                            sim_wax += 1
                        sim_clues -= off.price
                        safe_buys.append(off)
                    srec = ShopRecommendation(
                        buy_order=tuple(safe_buys),
                        scored_offers=(),
                        keep_reserve=0,
                        expected_interest=0,
                        should_reroll=det_plan.should_reroll,
                        reason=f"[算法] {det_plan.reason}",
                    )
                else:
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
                    # 购买饮品（拉格）会播放 ~1.5~1.8s 牌型升级横幅动画，留足 2.0s 防止吞掉紧随其后的连买/更换/下一回合点击
                    buy_cooldown = 2.00 if off.kind == "drink" else 0.55
                    _click_ref_point(
                        ctx,
                        frame,
                        off.buy_center[0],
                        off.buy_center[1],
                        f"商店购买:{off.name}",
                        cooldown_s=buy_cooldown,
                    )
                    actions_taken += 1
                    if shop_tracked_clues is not None and off.price > 0:
                        shop_tracked_clues = max(0, shop_tracked_clues - int(off.price))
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
                            eff = _enhance_effect_if_needed(parse_informant_effect(off.name, off.text))
                            run_owned_informants.append(eff)
                            informant_order_dirty = True
                            inf_used = min(inf_cap, inf_used + 1)
                    elif off.kind == "wax":
                        wax_used = min(wax_cap, wax_used + 1)
                    last_slot_state = (inf_used, inf_cap, wax_used, wax_cap)

            # 刷新逻辑：常规期最多刷 1 次（AI 启用时最多 2 次）；中后期战力告急允许连刷最多 3 次
            if (
                not one_shot
                and srec.should_reroll
                and shop_rerolls_in_round < max_rerolls
                and "reroll" in page_res.buttons
            ):
                bought_slots_this_step = {int(o.slot_index) for o in srec.buy_order}
                bought_cost_this_step = sum(max(0, int(o.price)) for o in srec.buy_order)
                rem_items_before_rr = tuple(
                    (int(o.slot_index), o.name)
                    for o in offers
                    if not o.sold_out
                    and o.name
                    and "暂无" not in o.name
                    and int(o.slot_index) not in bought_slots_this_step
                )
                shop_last_reroll_sig = (
                    last_round,
                    rem_items_before_rr,
                    max(0, int(clues or 0) - bought_cost_this_step),
                    int(live_reroll_cost),
                )
                shop_rerolls_in_round += 1
                if shop_tracked_clues is not None:
                    shop_tracked_clues = max(0, shop_tracked_clues - int(live_reroll_cost))
                log.info(
                    "[红藤] %s刷新商店 (%d/%d) 寻找乘算知情者（当前线索 %s，预估单回合战力 %d vs 下关预期 %d）",
                    "[危急破息] " if urgent_power_gap else "",
                    shop_rerolls_in_round,
                    max_rerolls,
                    clues,
                    est_round_power,
                    next_est_target,
                )
                ctx.click_match(page_res.buttons["reroll"], frame, cooldown_s=1.35)
                actions_taken += 1
                continue

            if "next_round" in page_res.buttons:
                ctx.click_match(page_res.buttons["next_round"], frame, cooldown_s=1.45)
            else:
                ctx.click_norm(0.64, 0.89, cooldown_s=1.45)
            shop_exited_round = last_round
            if srec.buy_order:
                calibrator.decay_after_shop()
            actions_taken += 1

            if one_shot:
                return f"[演练] 商店：{srec.reason}，并点击「下一回合」"
            continue

        if page == "result_claim":
            victory = is_result_victory(frame.image, ctx.ocr)
            has_claim_or_skip = ("claim" in page_res.buttons) or ("skip" in page_res.buttons)
            has_exit_or_retry = ("exit" in page_res.buttons) or ("retry" in page_res.buttons)

            # 阶段 1：处理领奖/跳过（兼容两屏分离：第 1 屏仅含「跳过 / 领取奖励」，第 2 屏仅含「退出 / 重新挑战」）
            clicked_skip_btn: MatchResult | None = None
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
                    clicked_skip_btn = page_res.buttons["skip"]
                    ctx.click_match(clicked_skip_btn, frame, cooldown_s=0.8)
                    skipped_runs += 1
                    result_tag = "票券不足或未识别余量，自动跳过领奖" if cfg.claim_rewards else "按配置跳过领奖"
                else:
                    skipped_runs += 1
                    result_tag = "票券不足或未识别余量，未领奖" if cfg.claim_rewards else "按配置跳过领奖"
                actions_taken += 1

                # 两屏分离的第一屏（仅有跳过/领取奖励，没有退出/重新挑战）：先暂存结果，等进入第二屏再退出或推进难度
                if not has_exit_or_retry:
                    pending_result_claim_done = True
                    pending_result_victory = victory
                    pending_result_tag = result_tag
                    if one_shot:
                        return f"[演练] 结算领奖页：{result_tag}，等待进入退出/重开页"
                    ctx.sleep(0.8)
                    continue
            else:
                # 两屏分离的第二屏（仅含退出/重新挑战）：沿用第一屏的胜负与领奖文案，不重复领奖
                if pending_result_claim_done and pending_result_victory is not None:
                    victory = pending_result_victory
                result_tag = pending_result_tag or "已完成结算"

            def _same_btn(a: MatchResult | None, b: MatchResult | None) -> bool:
                if a is None or b is None:
                    return False
                if a.label and b.label and a.label == b.label:
                    return True
                return abs(a.center[0] - b.center[0]) <= 25 and abs(a.center[1] - b.center[1]) <= 25

            def _click_exit_if_needed() -> None:
                if "exit" in page_res.buttons and not _same_btn(clicked_skip_btn, page_res.buttons["exit"]):
                    ctx.click_match(page_res.buttons["exit"], frame, cooldown_s=0.9)

            pending_result_claim_done = False
            pending_result_victory = None
            pending_result_tag = ""

            completed_runs += 1
            if victory:
                cleared_runs += 1
            actions_taken += 1
            _record_run_memory(victory)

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
                            _click_exit_if_needed()
                        _reset_run_state()
                        if one_shot:
                            return f"[演练] 自动闯关失败重试：{result_tag}，继续挑战难度 {diff_lbl}"
                        continue
                    _click_exit_if_needed()
                    return f"自动闯关在难度 {diff_lbl} 挑战失败，已安全停止（累计通关 {cleared_runs} 关，领奖 {claimed_runs}，跳过 {skipped_runs}；本次{result_tag}）"
                _click_exit_if_needed()
                current_difficulty += 1
                _reset_run_state()
                if one_shot:
                    next_desc = f"难度 {DIFFICULTY_ROMAN[current_difficulty - 1]}" if current_difficulty <= current_char_total else "切换下一角色"
                    return f"[演练] 自动闯关通关：{result_tag}，退出后准备推进至 {next_desc}"
                continue

            if completed_runs >= cfg.loops:
                _click_exit_if_needed()
                return f"已完成 {completed_runs}/{cfg.loops} 局红藤秘弈（领奖 {claimed_runs}，跳过 {skipped_runs}；本次{result_tag}）"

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
