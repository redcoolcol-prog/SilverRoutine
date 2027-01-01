"""希尔伯特旅馆独立玩法配置模型与本地持久化工具。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

StartMode = Literal["navigate", "in_game"]
PlayMode = Literal["full_run", "floor1_farm"]
DoorPreset = Literal["combat_steady", "combat_high", "supply_fast"]
CardStrategy = Literal["smart_damage", "smart", "smart_survival", "first"]
IncentiveMode = Literal["skip", "single", "double"]
CombatPreset = Literal["general", "cinderella", "heavy_loop"]

VALID_START_MODES: tuple[str, ...] = ("navigate", "in_game")
VALID_PLAY_MODES: tuple[str, ...] = ("full_run", "floor1_farm")
VALID_TIERS: tuple[str, ...] = ("辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级")
VALID_DOOR_PRESETS: tuple[str, ...] = ("combat_steady", "combat_high", "supply_fast")
VALID_CARD_STRATEGIES: tuple[str, ...] = ("smart_damage", "smart", "smart_survival", "first")
VALID_INCENTIVE_MODES: tuple[str, ...] = ("skip", "single", "double")
VALID_COMBAT_PRESETS: tuple[str, ...] = ("general", "cinderella", "heavy_loop")

COMBAT_PRESET_OPTIONS: tuple[tuple[str, str], ...] = (
    ("general", "通用主控（普攻 + E/Q 常规循环）"),
    ("cinderella", "灰姑娘（高覆盖平A+重击；开Q 22s 锁防提前退出，不乱按E）"),
    ("heavy_loop", "重击型主控（3A + 长按重击 + E/Q 循环）"),
)

PLAY_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("full_run", "完整爬塔通关（1/12 → 12/12 退房离店连刷）"),
    ("floor1_farm", "仅刷第 1 关速刷（打完 1/12 后 Esc 退本结算）"),
)

DOOR_PRESET_OPTIONS: tuple[tuple[str, str], ...] = (
    ("combat_steady", "战斗优先·稳健（战斗 > 困难 > 无尽 > 精英 > 补给 > 事件）"),
    ("combat_high", "战斗优先·高收益（精英 > 困难 > 无尽 > 战斗 > 补给 > 事件）"),
    ("supply_fast", "补给与事件优先（补给 > 随机事件 > 战斗 > 困难 > 精英）"),
)

DOOR_PRIORITY_TABLE: dict[str, tuple[str, ...]] = {
    "combat_steady": ("首领战斗", "战斗", "战斗·困难", "战斗·无尽", "精英战斗", "补给商店", "随机事件"),
    "combat_high": ("首领战斗", "精英战斗", "战斗·困难", "战斗·无尽", "战斗", "补给商店", "随机事件"),
    "supply_fast": ("首领战斗", "补给商店", "随机事件", "战斗", "战斗·困难", "战斗·无尽", "精英战斗"),
}

CARD_STRATEGY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("smart_damage", "输出优先（主控适配 + 伤害/暴击/攻击/易伤/破盾 + 高稀有度）"),
    ("smart", "均衡智能（默认，主控适配 + 综合输出/生存权重 + 高稀有度）"),
    ("smart_survival", "稳健生存（主控适配 + 护盾/生命/回复/减伤/化解 + 高稀有度）"),
    ("first", "极速固定选第 1 张"),
)

INCENTIVE_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("skip", "跳过不领（默认，绝不消耗日常精力）"),
    ("single", "精力充足时单倍领取（消耗 60 精力，不足自动放弃）"),
    ("double", "精力充足时双倍领取（消耗 120 精力，不足自动放弃）"),
)

DIFFICULTY_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "保持当前 / 自动最高已解锁（推荐）"),
    (1, "难度 I"),
    (2, "难度 II"),
    (3, "难度 III"),
    (4, "难度 IV"),
    (5, "难度 V"),
)


@dataclass(frozen=True)
class HilbertConfig:
    """希尔伯特旅馆运行参数（持久化至 data/activities/hilbert.json）。"""

    start_mode: str = "navigate"
    play_mode: str = "full_run"
    tier_name: str = "辉煌岁月层级"
    difficulty: int = 0
    max_rounds: int = 1
    door_preset: str = "combat_steady"
    card_strategy: str = "smart"
    supply_heal: bool = True
    supply_buy: bool = True
    incentive_mode: str = "skip"
    auto_claim_rewards: bool = True
    auto_defend: bool = True
    ensure_simplified_combat: bool = True
    combat_preset: str = "general"
    build_profile: str = "auto"
    helper_skill_interval_s: float = 3.0
    round_timeout_s: float = 900.0
    nav_timeout_s: float = 40.0

    def __post_init__(self) -> None:
        if self.start_mode not in VALID_START_MODES:
            raise ValueError(f"无效的起步方式 {self.start_mode!r}（可选: {', '.join(VALID_START_MODES)}）")
        if self.play_mode not in VALID_PLAY_MODES:
            raise ValueError(f"无效的运行模式 {self.play_mode!r}（可选: {', '.join(VALID_PLAY_MODES)}）")
        if self.tier_name not in VALID_TIERS:
            raise ValueError(f"无效的旅馆层级 {self.tier_name!r}（可选: {', '.join(VALID_TIERS)}）")
        if not (0 <= int(self.difficulty) <= 5):
            raise ValueError("难度设置须位于 [0, 5]")
        if int(self.max_rounds) < 1:
            raise ValueError("连刷轮数至少为 1")
        if self.door_preset not in VALID_DOOR_PRESETS:
            raise ValueError(f"无效的选门策略 {self.door_preset!r}")
        if self.card_strategy not in VALID_CARD_STRATEGIES:
            raise ValueError(f"无效的选卡策略 {self.card_strategy!r}")
        if self.incentive_mode not in VALID_INCENTIVE_MODES:
            raise ValueError(f"无效的住宿激励策略 {self.incentive_mode!r}")
        if self.combat_preset not in VALID_COMBAT_PRESETS:
            raise ValueError(f"无效的主控角色战斗预设 {self.combat_preset!r}")
        if not str(self.build_profile or "").strip():
            raise ValueError("构筑策略配置不能为空（可使用 'auto'）")

    @property
    def door_priority(self) -> tuple[str, ...]:
        """返回当前选门策略对应的门牌优先级序列。"""
        return DOOR_PRIORITY_TABLE.get(self.door_preset, DOOR_PRIORITY_TABLE["combat_steady"])

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["difficulty"] = max(0, min(5, int(self.difficulty)))
        data["max_rounds"] = max(1, min(50, int(self.max_rounds)))
        data["supply_heal"] = bool(self.supply_heal)
        data["supply_buy"] = bool(self.supply_buy)
        data["auto_claim_rewards"] = bool(self.auto_claim_rewards)
        data["auto_defend"] = bool(self.auto_defend)
        data["ensure_simplified_combat"] = bool(self.ensure_simplified_combat)
        data["helper_skill_interval_s"] = max(0.0, min(60.0, float(self.helper_skill_interval_s)))
        data["round_timeout_s"] = max(60.0, min(3600.0, float(self.round_timeout_s)))
        data["nav_timeout_s"] = max(10.0, min(180.0, float(self.nav_timeout_s)))
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, object] | None) -> HilbertConfig:
        if not isinstance(raw, dict):
            return cls()
        start_mode = str(raw.get("start_mode", "navigate"))
        if start_mode not in VALID_START_MODES:
            start_mode = "navigate"
        play_mode = str(raw.get("play_mode", "full_run"))
        if play_mode not in VALID_PLAY_MODES:
            play_mode = "full_run"
        tier_name = str(raw.get("tier_name", "辉煌岁月层级"))
        if tier_name not in VALID_TIERS:
            tier_name = "辉煌岁月层级"
        try:
            difficulty = max(0, min(5, int(raw.get("difficulty", 0))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            difficulty = 0
        try:
            max_rounds = max(1, min(50, int(raw.get("max_rounds", 1))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            max_rounds = 1
        door_preset = str(raw.get("door_preset", "combat_steady"))
        if door_preset not in VALID_DOOR_PRESETS:
            door_preset = "combat_steady"
        card_strategy = str(raw.get("card_strategy", "smart"))
        if card_strategy not in VALID_CARD_STRATEGIES:
            card_strategy = "smart"
        incentive_mode = str(raw.get("incentive_mode", "skip"))
        if incentive_mode not in VALID_INCENTIVE_MODES:
            incentive_mode = "skip"
        combat_preset = str(raw.get("combat_preset", "general"))
        if combat_preset not in VALID_COMBAT_PRESETS:
            combat_preset = "general"
        build_profile = str(raw.get("build_profile", "auto") or "auto").strip() or "auto"
        try:
            helper_interval = max(0.0, min(60.0, float(raw.get("helper_skill_interval_s", 3.0))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            helper_interval = 3.0
        try:
            round_timeout = max(60.0, min(3600.0, float(raw.get("round_timeout_s", 900.0))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            round_timeout = 900.0
        try:
            nav_timeout = max(10.0, min(180.0, float(raw.get("nav_timeout_s", 40.0))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            nav_timeout = 40.0

        return cls(
            start_mode=start_mode,
            play_mode=play_mode,
            tier_name=tier_name,
            difficulty=difficulty,
            max_rounds=max_rounds,
            door_preset=door_preset,
            card_strategy=card_strategy,
            supply_heal=bool(raw.get("supply_heal", True)),
            supply_buy=bool(raw.get("supply_buy", True)),
            incentive_mode=incentive_mode,
            auto_claim_rewards=bool(raw.get("auto_claim_rewards", True)),
            auto_defend=bool(raw.get("auto_defend", True)),
            ensure_simplified_combat=bool(raw.get("ensure_simplified_combat", True)),
            combat_preset=combat_preset,
            build_profile=build_profile,
            helper_skill_interval_s=helper_interval,
            round_timeout_s=round_timeout,
            nav_timeout_s=nav_timeout,
        )


def load_hilbert_config(path: Path) -> HilbertConfig:
    """从独立 JSON 文件读取希尔伯特旅馆配置；文件缺失或损坏时回退默认值。"""
    p = Path(path)
    if not p.exists():
        return HilbertConfig()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return HilbertConfig.from_dict(raw)
    except Exception:
        return HilbertConfig()


def save_hilbert_config(path: Path, cfg: HilbertConfig) -> None:
    """将希尔伯特旅馆配置原子写入独立 JSON 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
