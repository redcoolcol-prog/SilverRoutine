"""示例任务：标题页识别并点击进入游戏（默认演练模式）。"""

from __future__ import annotations

from svhp.engine import BotContext, register_task


@register_task("title_screen", "标题页进入", "识别标题页与开始按钮并计划/执行一次点击")
def run_title_screen(ctx: BotContext) -> str:
    frame = ctx.grab()
    title = ctx.find_text(["白银之城", "SILVER PALACE", "SILVERPALACE"], frame=frame, min_confidence=0.65)
    if title is None:
        raise RuntimeError("当前画面未识别到《白银之城》标题")

    start_btn = ctx.find_text(
        ["CLICK TO START", "CLICKTOSTART", "点击开始"],
        frame=frame,
        roi=(0.25, 0.58, 0.75, 0.85),
        min_confidence=0.70,
    )
    if start_btn is None:
        raise RuntimeError("已识别标题，但未在底部区域找到开始按钮")

    sx, sy = ctx.click_match(start_btn, frame)
    mode = "演练" if ctx.dry_run else "实机"
    return f"[{mode}] 命中标题({title.confidence:.2f}) 与开始按钮({start_btn.confidence:.2f}) -> ({sx}, {sy})"
