"""「希尔伯特旅馆」独立玩法插件自动注册入口。"""

from __future__ import annotations

from svhp.activities import ActivitySpec, register_activity

from .config import HilbertConfig, load_hilbert_config, save_hilbert_config
from .profiles import (
    BUILTIN_BUILD_PROFILES,
    CharacterBuildProfile,
    DamageFormulaState,
    ShopItemEvaluation,
    evaluate_shop_item,
    list_build_profile_options,
    load_build_profiles,
    marginal_dps_gain,
    parse_stat_deltas_from_text,
    resolve_build_profile,
    score_text_for_profile,
)
from .runner import HilbertStats, run_hilbert, run_hilbert_task
from .vision import (
    DEFAULT_LAYOUT,
    DoorMarker,
    HilbertLayout,
    InteractPromptOption,
    NearPortal,
    PageStatus,
    ShopSlotItem,
    choose_best_card_index,
    choose_best_recommend_row,
    choose_best_unlocked_difficulty,
    detect_hilbert_page,
    detect_lobby_reward_red_dots,
    detect_near_golden_portal,
    find_claimable_points_slots,
    find_claimable_weekly_slots,
    find_door_labels,
    find_golden_door_blobs,
    find_interact_prompt,
    find_interact_prompt_options,
    has_refill_risk,
    is_difficulty_locked,
    is_hilbert_combat,
    parse_incentive_stamina,
    parse_room_progress,
    parse_run_currency,
    parse_shop_item_detail,
    parse_shop_items,
)


def _create_panel(host):
    from .panel import create_hilbert_panel

    return create_hilbert_panel(host)


register_activity(
    ActivitySpec(
        id="hilbert",
        name="希尔伯特旅馆",
        subtitle="肉鸽自动爬塔通关、第 1 关速刷与大厅红点奖励领取",
        mode="auto",
        order=40,
        run_task=run_hilbert_task,
        create_panel=_create_panel,
    )
)


def __getattr__(name: str):
    if name in ("HilbertPanel", "create_hilbert_panel"):
        from . import panel as _panel

        return getattr(_panel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_LAYOUT",
    "DoorMarker",
    "HilbertConfig",
    "HilbertLayout",
    "HilbertPanel",
    "HilbertStats",
    "InteractPromptOption",
    "NearPortal",
    "PageStatus",
    "ShopSlotItem",
    "choose_best_card_index",
    "choose_best_recommend_row",
    "choose_best_unlocked_difficulty",
    "create_hilbert_panel",
    "detect_hilbert_page",
    "detect_lobby_reward_red_dots",
    "detect_near_golden_portal",
    "find_claimable_points_slots",
    "find_claimable_weekly_slots",
    "find_door_labels",
    "find_golden_door_blobs",
    "find_interact_prompt",
    "find_interact_prompt_options",
    "has_refill_risk",
    "is_difficulty_locked",
    "is_hilbert_combat",
    "load_hilbert_config",
    "parse_incentive_stamina",
    "parse_room_progress",
    "parse_run_currency",
    "parse_shop_item_detail",
    "parse_shop_items",
    "BUILTIN_BUILD_PROFILES",
    "CharacterBuildProfile",
    "DamageFormulaState",
    "ShopItemEvaluation",
    "evaluate_shop_item",
    "list_build_profile_options",
    "load_build_profiles",
    "marginal_dps_gain",
    "parse_stat_deltas_from_text",
    "resolve_build_profile",
    "score_text_for_profile",
    "run_hilbert",
    "run_hilbert_task",
    "save_hilbert_config",
]
