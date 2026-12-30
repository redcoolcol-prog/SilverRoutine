"""「咖啡工坊」独立玩法插件自动注册入口。"""

from __future__ import annotations

from svhp.activities import ActivitySpec, register_activity

from .config import (
    DAILY_STAGES,
    DEFAULT_FAST_CLEAR_CUPS,
    CoffeeConfig,
    load_coffee_config,
    save_coffee_config,
)
from .runner import CoffeeStats, run_coffee, run_coffee_task
from .vision import (
    DEFAULT_LAYOUT,
    CoffeeLayout,
    ShelfLibrary,
    detect_coffee_page,
    extract_active_order_slots,
    is_slot_locked,
    match_order_slots,
    parse_claim_cost,
    parse_order,
    parse_revenue,
    parse_ticket_count,
)

def _create_panel(host):
    from .panel import create_coffee_panel

    return create_coffee_panel(host)


register_activity(
    ActivitySpec(
        id="coffee",
        name="咖啡工坊",
        subtitle="货架自校准图标匹配，两步极速冲星与自动连刷",
        mode="auto",
        order=30,
        run_task=run_coffee_task,
        create_panel=_create_panel,
    )
)


def __getattr__(name: str):
    if name in ("CoffeePanel", "create_coffee_panel"):
        from . import panel as _panel

        return getattr(_panel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CoffeeConfig",
    "CoffeeLayout",
    "CoffeePanel",
    "CoffeeStats",
    "DAILY_STAGES",
    "DEFAULT_FAST_CLEAR_CUPS",
    "DEFAULT_LAYOUT",
    "ShelfLibrary",
    "create_coffee_panel",
    "detect_coffee_page",
    "extract_active_order_slots",
    "is_slot_locked",
    "load_coffee_config",
    "match_order_slots",
    "parse_claim_cost",
    "parse_order",
    "parse_revenue",
    "parse_ticket_count",
    "run_coffee",
    "run_coffee_task",
    "save_coffee_config",
]
