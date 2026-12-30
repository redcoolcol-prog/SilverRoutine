"""咖啡工坊独立玩法配置模型与本地持久化工具。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

StartMode = Literal["in_game", "navigate"]
BusinessTab = Literal["日常营业", "峰值营业"]

VALID_START_MODES: tuple[str, ...] = ("in_game", "navigate")
VALID_TABS: tuple[str, ...] = ("日常营业", "峰值营业")

# 日常营业 7 个关卡（按游戏左栏自上而下顺序）
DAILY_STAGES: tuple[tuple[str, str], ...] = (
    ("入门指南", "第 1 关 · 入门指南"),
    ("小杯、中杯、大杯？", "第 2 关 · 小杯、中杯、大杯？"),
    ("奶与咖的交织", "第 3 关 · 奶与咖的交织"),
    ("苦中亦有甜", "第 4 关 · 苦中亦有甜"),
    ("大胆的新尝试", "第 5 关 · 大胆的新尝试"),
    ("一点小小的挑战", "第 6 关 · 一点小小的挑战"),
    ("理论与实践", "第 7 关 · 理论与实践"),
)
DEFAULT_FAST_CLEAR_CUPS: int = 5
MAX_CLEAR_ALL_ROUNDS: int = 99


@dataclass(frozen=True)
class CoffeeConfig:
    """咖啡工坊运行参数（持久化至 data/activities/coffee.json）。"""

    start_mode: str = "navigate"
    tab: str = "日常营业"
    stage_name: str = ""
    auto_advance_stage: bool = True
    fast_clear: bool = True
    fast_clear_cups: int = DEFAULT_FAST_CLEAR_CUPS
    skip_heat_qte: bool = True
    clear_all_tickets: bool = False
    claim_reward: bool = True
    max_rounds: int = 1
    min_match_score: float = 0.58
    click_interval_s: float = 0.20
    round_timeout_s: float = 240.0
    nav_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if self.start_mode not in VALID_START_MODES:
            raise ValueError(f"无效的起步方式 {self.start_mode!r}（可选: {', '.join(VALID_START_MODES)}）")
        if self.tab not in VALID_TABS:
            raise ValueError(f"无效的营业模式 {self.tab!r}（可选: {', '.join(VALID_TABS)}）")
        if int(self.max_rounds) < 1:
            raise ValueError("连刷轮数至少为 1")
        if not (1 <= int(self.fast_clear_cups) <= 15):
            raise ValueError("极速清票提前结算杯数须位于 [1, 15]")
        if not (0.1 <= float(self.min_match_score) <= 0.99):
            raise ValueError("匹配置信度阈值须位于 [0.1, 0.99]")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["stage_name"] = str(self.stage_name or "").strip()
        data["auto_advance_stage"] = bool(self.auto_advance_stage)
        data["fast_clear"] = bool(self.fast_clear)
        data["fast_clear_cups"] = max(1, min(15, int(self.fast_clear_cups)))
        data["skip_heat_qte"] = bool(self.skip_heat_qte)
        data["clear_all_tickets"] = bool(self.clear_all_tickets)
        data["max_rounds"] = max(1, int(self.max_rounds))
        data["claim_reward"] = bool(self.claim_reward)
        data["min_match_score"] = float(self.min_match_score)
        data["click_interval_s"] = max(0.06, float(self.click_interval_s))
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, object] | None) -> CoffeeConfig:
        if not isinstance(raw, dict):
            return cls()
        start_mode = str(raw.get("start_mode", "navigate"))
        if start_mode not in VALID_START_MODES:
            start_mode = "navigate"
        tab = str(raw.get("tab", "日常营业"))
        if tab not in VALID_TABS:
            tab = "日常营业"
        try:
            max_rounds = max(1, min(99, int(raw.get("max_rounds", 1))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            max_rounds = 1
        try:
            fast_cups = max(1, min(15, int(raw.get("fast_clear_cups", DEFAULT_FAST_CLEAR_CUPS))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            fast_cups = DEFAULT_FAST_CLEAR_CUPS
        try:
            min_score = max(0.1, min(0.99, float(raw.get("min_match_score", 0.58))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            min_score = 0.58
        try:
            click_interval = max(0.06, min(0.6, float(raw.get("click_interval_s", 0.20))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            click_interval = 0.20
        return cls(
            start_mode=start_mode,
            tab=tab,
            stage_name=str(raw.get("stage_name", "") or "").strip(),
            auto_advance_stage=bool(raw.get("auto_advance_stage", True)),
            fast_clear=bool(raw.get("fast_clear", True)),
            fast_clear_cups=fast_cups,
            skip_heat_qte=bool(raw.get("skip_heat_qte", True)),
            clear_all_tickets=bool(raw.get("clear_all_tickets", False)),
            claim_reward=bool(raw.get("claim_reward", True)),
            max_rounds=max_rounds,
            min_match_score=min_score,
            click_interval_s=click_interval,
        )


def load_coffee_config(path: Path) -> CoffeeConfig:
    """从独立 JSON 文件读取咖啡工坊配置；文件缺失或损坏时回退默认值。"""
    p = Path(path)
    if not p.exists():
        return CoffeeConfig()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return CoffeeConfig.from_dict(raw)
    except Exception:
        return CoffeeConfig()


def save_coffee_config(path: Path, cfg: CoffeeConfig) -> None:
    """将咖啡工坊配置原子写入独立 JSON 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
