"""解谜与宝箱通用玩法速查表及轻量「解谜图鉴」弹窗（纯本地干净室编写，零外部素材/网络请求）。

设计原则：
- 仅提供通用机制说明与分步操作建议，绝不包含第三方抄录攻略或逐点剧透；
- 配合外部地图包原生 note（如部分保险箱密码线索）与玩家个人备注，实现「一眼看懂怎么解」；
- 按 item_id 精确查询（O(1) 静态字典），零运行时性能开销。
"""

from __future__ import annotations

from dataclasses import dataclass

from svhp.copilot.map_radar import MapMarker


@dataclass(frozen=True)
class PuzzleGuide:
    """某一类点位/机关的通用玩法指引。"""

    item_id: str
    title: str
    group: str  # "puzzle" | "combat" | "search" | "chest" | "other"
    badge: str  # 大地图完整徽章（<=6字）
    short_badge: str  # 小雷达极简徽章（<=2字）
    one_liner: str  # 一句话核心解法（用于小雷达预览区与 tooltip）
    steps: tuple[str, ...] = ()  # 大地图右侧分步指引
    tip: str = ""  # 避坑/速记建议


# 按 item_id 精确映射（全部为通用机制说明，干净室编写）
_GUIDES_BY_ITEM_ID: dict[str, PuzzleGuide] = {
    # ---------- 机关解谜类（explore） ----------
    "explore_doorlock": PuzzleGuide(
        item_id="explore_doorlock",
        title="打开误锁电门",
        group="puzzle",
        badge="机关解谜",
        short_badge="电门",
        one_liner="顺墙上线缆找配电箱/开关，恢复或接通电源即可开门",
        steps=(
            "观察电门两侧延伸的导线或发光指示灯，顺线寻找周边配电装置。",
            "交互配电箱/电源开关（部分需完成接通线路或同步拨动）。",
            "指示灯转绿/电门解锁后返回开门领取内部奖励。",
        ),
        tip="若门口有铁栅栏且周边无开关，注意查看楼上、转角或相邻房间。",
    ),
    "explore_grid": PuzzleGuide(
        item_id="explore_grid",
        title="关闭故障电网",
        group="puzzle",
        badge="机关解谜",
        short_badge="电网",
        one_liner="沿带电线缆找电源节点或闸刀，切断故障供电解除封锁",
        steps=(
            "保持安全距离，顺着电网延伸出的线缆追踪供电终端。",
            "逐个交互终端或切换节点，直到所有故障节点熄灭。",
            "电网消失后即可安全进入中心开启宝箱/拾取奖励。",
        ),
        tip="部分电网有多个联动闸口，站在高处更容易看清全部线缆走向。",
    ),
    "explore_wallgame": PuzzleGuide(
        item_id="explore_wallgame",
        title="墙壁上的游戏",
        group="puzzle",
        badge="机关解谜",
        short_badge="墙游",
        one_liner="滑轨推球小游戏：移动各色小球至指定发光终点（卡关可按 P 重置）",
        steps=(
            "靠近墙面滑轨板按 F 开始，目标是将小球沿着轨道移动到对应发光终点位置。",
            "先观察交汇滑轨与挡板/多球联动顺序，避免把后排小球堵死在角落。",
            "走错步随时按 P 键重置当前棋盘；完成后领取奖励并按 F10 手动标记。",
        ),
        tip="如果周围同时有屋顶上的点位，小雷达已优先显示眼前平层机关。",
    ),
    "explore_scene": PuzzleGuide(
        item_id="explore_scene",
        title="重现街景",
        group="puzzle",
        badge="机关解谜",
        short_badge="街景",
        one_liner="靠近街景残影/投影点交互，调整站位视角将画面拼合对齐",
        steps=(
            "站在标记点附近寻找发光取景框或漂浮残影。",
            "按提示交互或微调镜头/位置，让前景与背景轮廓重合。",
            "街景复原演出结束后即可领取奖励。",
        ),
        tip="注意观察地面脚印、栏杆缺口或路灯位置，通常就是最佳对齐点。",
    ),
    "explore_repair": PuzzleGuide(
        item_id="explore_repair",
        title="古迹修复",
        group="puzzle",
        badge="机关解谜",
        short_badge="修复",
        one_liner="在古迹周边收集或转动缺失构件，对准虚影轮廓完成复原",
        steps=(
            "检查古迹旁的残缺底座或虚影提示，确认需要修复的位置。",
            "按提示互动搬运、旋转或放置缺失碎片使其契合。",
            "古迹恢复完整后解锁宝箱/奖励。",
        ),
        tip="碎片一般散落在同一广场或台阶旁，留心高亮闪光点。",
    ),
    "explore_restart": PuzzleGuide(
        item_id="explore_restart",
        title="重启极锥",
        group="puzzle",
        badge="机关解谜",
        short_badge="极锥",
        one_liner="定位停机极锥装置并按顺序交互激活/充能以完成重启",
        steps=(
            "找到标记附近的休眠极锥柱体，观察周围连接光束。",
            "靠近交互启动（若提示缺能量，先完成附近节点充能或清怪）。",
            "极锥全部亮起并稳定运转后领取奖励。",
        ),
        tip="部分极锥位于高台或屋檐下，注意留意「高处/楼上」标签。",
    ),
    "explore_calibrate": PuzzleGuide(
        item_id="explore_calibrate",
        title="校准故障灯具",
        group="puzzle",
        badge="机关解谜",
        short_badge="灯具",
        one_liner="与故障灯具交互，按光束方向/颜色/频率与目标灯具对齐",
        steps=(
            "靠近闪烁或偏色的故障灯具按 F 进入校准。",
            "旋转或调节档位，使其亮度/朝向/状态与参照灯一致。",
            "全部灯具校准完成后故障解除并出现奖励。",
        ),
        tip="若灯具不止一盏，通常需要先扫视一圈找到常亮的那盏作为参照。",
    ),
    # ---------- 线索 / 追逐 / 搜寻类 ----------
    "explore_cat": PuzzleGuide(
        item_id="explore_cat",
        title="猫咪出逃",
        group="search",
        badge="线索/搜寻",
        short_badge="猫咪",
        one_liner="缓行靠近小猫避免惊跑，进入范围按 F 交互安抚抱回",
        steps=(
            "接近标记点时注意屋檐、树下、长椅或箱堆旁的小猫。",
            "不要疾跑惊吓它，切为缓行慢慢靠近（或跟随它停下）。",
            "出现交互提示后按 F 抱回/完成即可。",
        ),
        tip="如果猫咪跑到高处，留意旁边的楼梯、箱子或可攀爬平台。",
    ),
    "explore_cell": PuzzleGuide(
        item_id="explore_cell",
        title="捕捉失控电胞",
        group="search",
        badge="线索/搜寻",
        short_badge="电胞",
        one_liner="在范围框内追踪移动光团电胞，预判路线靠近按 F 捕捉",
        steps=(
            "选中该点位时大地图会画出范围框，电胞通常在框内徘徊移动。",
            "观察它的循环轨迹，提前绕到前方拦截或冲刺拉近。",
            "靠近出现提示后立刻按 F 捕捉完成。",
        ),
        tip="如果它飞到半空，可寻找附近楼梯/高台起跳接近。",
    ),
    "explore_suspect": PuzzleGuide(
        item_id="explore_suspect",
        title="调查可疑区域",
        group="search",
        badge="线索/搜寻",
        short_badge="可疑",
        one_liner="进入范围框扫描并调查发光线索点，集齐线索解锁结果",
        steps=(
            "在大地图范围框内留意高亮或可调查物体。",
            "依次靠近按 F 调查线索（部分点位会触发简短战斗或对话）。",
            "全部线索核验完毕后完成该探索点。",
        ),
        tip="多抬头看墙面、告示栏及角落堆物，容易遗漏最后一个线索。",
    ),
    "explore_LostPackage": PuzzleGuide(
        item_id="explore_LostPackage",
        title="迷失包裹",
        group="search",
        badge="线索/搜寻",
        short_badge="包裹",
        one_liner="靠近遗失包裹按 F 直接拾取（支持自动勾销）",
        steps=(
            "对照实景截图确认包裹是在地面、窗台还是箱堆后面。",
            "靠近按 F 拾取；提示消失后会自动勾销（误标可用 Ctrl+F10 撤销）。",
        ),
        tip="单步拾取类点位，顺路清图效率最高。",
    ),
    "explore_rumor": PuzzleGuide(
        item_id="explore_rumor",
        title="坊间流言",
        group="search",
        badge="线索/搜寻",
        short_badge="流言",
        one_liner="前往标记处偷听/对话 NPC 或查看告示获取流言情报",
        steps=(
            "前往标记点附近寻找头顶带提示或正在交谈的 NPC / 告示。",
            "按 F 交互听取/查看，完成即可收集该条流言。",
        ),
        tip="若现场无 NPC，可能与时间段或前置任务相关，可先「⏸ 暂跳过」。",
    ),
    "explore_pin": PuzzleGuide(
        item_id="explore_pin",
        title="思维图钉",
        group="search",
        badge="调查/标记",
        short_badge="图钉",
        one_liner="靠近发光调查点按 F 记录思维图钉（支持自动勾销）",
        steps=(
            "对照实景截图找到对应的建筑细节或互动点。",
            "靠近按 F 查看/收集图钉线索（≤40px 支持自动勾销）。",
        ),
    ),
    # ---------- 战斗解锁类 ----------
    "explore_boss": PuzzleGuide(
        item_id="explore_boss",
        title="对决强敌",
        group="combat",
        badge="战斗解锁",
        short_badge="强敌",
        one_liner="击败场地强敌后解锁奖励，建议提前整备阵容与补给",
        steps=(
            "先在周边观察敌人类型与地形，做好血量与阵容准备。",
            "进入战斗击败强敌（注意黄光化解/红光闪避提示）。",
            "战后领取奖励并按 F10 标记已完成。",
        ),
        tip="暂打不过可先点「⏸ 暂跳过」，练度起来后再统一回来清理。",
    ),
    "explore_danger": PuzzleGuide(
        item_id="explore_danger",
        title="清理危险区域",
        group="combat",
        badge="战斗解锁",
        short_badge="危险",
        one_liner="击败区域内所有敌群后解除警戒并解锁宝箱/奖励",
        steps=(
            "清理标记周边全部敌对单位（含可能刷新的增援波次）。",
            "区域安全后开启解锁的宝箱并按 F10 标记完成。",
        ),
    ),
    "explore_rescue": PuzzleGuide(
        item_id="explore_rescue",
        title="人质解救",
        group="combat",
        badge="战斗解锁",
        short_badge="解救",
        one_liner="击退看守敌人后靠近人质交互完成解救",
        steps=(
            "先清理围困人质的全部敌人。",
            "战斗结束后靠近人质按 F 对话解救领取奖励。",
        ),
    ),
    "explore_nightmare": PuzzleGuide(
        item_id="explore_nightmare",
        title="集群噩梦",
        group="combat",
        badge="战斗解锁",
        short_badge="噩梦",
        one_liner="击败噩梦波次敌群并留意地图包附带的触发说明",
        steps=(
            "查看上方原生备注（若有触发条件或时段要求）。",
            "击败出现的集群敌人并领取奖励后按 F10 标记完成。",
        ),
    ),
    "explore_crisis": PuzzleGuide(
        item_id="explore_crisis",
        title="危机平定",
        group="combat",
        badge="战斗解锁",
        short_badge="危机",
        one_liner="平定危机事件敌群或按提示解除危情后领奖",
        steps=(
            "留意上方原生备注中的具体触发位置或条件。",
            "清理目标敌人/危机源后领取奖励并按 F10 标记完成。",
        ),
    ),
    "explore_erosion": PuzzleGuide(
        item_id="explore_erosion",
        title="侵蚀之潮",
        group="combat",
        badge="战斗解锁",
        short_badge="侵蚀",
        one_liner="清理侵蚀之潮敌群并摧毁/净化源头解除区域污染",
        steps=(
            "优先清理场上的侵蚀敌人或波次。",
            "侵蚀消退后领取奖励并按 F10 标记完成。",
        ),
    ),
    # ---------- 宝箱类 ----------
    "chest_safe": PuzzleGuide(
        item_id="chest_safe",
        title="保险箱 / 觅闻锁箱",
        group="chest",
        badge="锁箱/密码",
        short_badge="锁箱",
        one_liner="需撬锁或输入密码开启；上方若高亮显示线索可直接照输",
        steps=(
            "先看情报卡「地图线索」：约 2/3 的锁箱已自带密码或撬锁说明。",
            "若无现成密码，环顾周边墙画数字、书柜侧边、柜子数量或便签线索。",
            "输入正确密码或完成撬锁小游戏即可开启（可把密码记在下方个人备注）。",
        ),
        tip="如果一时找不到线索，可先点「⏸ 暂跳过」，之后统一回查。",
    ),
    "chest_sky": PuzzleGuide(
        item_id="chest_sky",
        title="节庆宝箱（高空）",
        group="chest",
        badge="高空/节庆",
        short_badge="高空",
        one_liner="多位于屋顶、高台或悬空气球处，抬头观察并寻找上行路径",
        steps=(
            "抵达标记处后先抬头确认具体高度（屋顶/阳台/气球）。",
            "围绕建筑找楼梯、箱堆、雨棚或相邻高台跳上去。",
            "靠近按 F 开启，提示消失后自动勾销。",
        ),
    ),
    "MailBox": PuzzleGuide(
        item_id="MailBox",
        title="邮筒 / 信箱",
        group="chest",
        badge="邮筒/信箱",
        short_badge="邮筒",
        one_liner="位于街边路面（平层基准），靠近按 F 直接领取奖励",
        steps=(
            "沿人行道寻找红色邮筒，靠近按 F 开启/领取。",
            "开启后自动勾销（支持 Ctrl+F10 撤销）。",
        ),
    ),
    "chest_white": PuzzleGuide(
        item_id="chest_white",
        title="基础宝箱",
        group="chest",
        badge="宝箱探索",
        short_badge="宝箱",
        one_liner="靠近按 F 开启；留意墙角、台阶与高低差",
        steps=("对照实景截图确认箱子在平层还是楼上/屋檐下，靠近按 F 开启。",),
    ),
    "Chest_Medium": PuzzleGuide(
        item_id="Chest_Medium",
        title="精工宝箱",
        group="chest",
        badge="宝箱探索",
        short_badge="精工",
        one_liner="靠近按 F 开启；部分需先清怪或解开小机关",
        steps=("若宝箱带锁或护盾，先留意周边敌人或可交互开关，解锁后开启。",),
    ),
    "chest_gold": PuzzleGuide(
        item_id="chest_gold",
        title="珍藏宝箱",
        group="chest",
        badge="宝箱探索",
        short_badge="珍藏",
        one_liner="高价值宝箱，常藏在屋顶、密室或机关后，留意截图与线索",
        steps=("对照截图确认入口与高度；若需密码/钥匙，先查上方线索或附近解谜点。",),
    ),
}

_GROUP_LABELS: tuple[tuple[str, str], ...] = (
    ("all", "全部机制"),
    ("puzzle", "机关解谜"),
    ("chest", "特殊宝箱"),
    ("search", "线索/搜寻"),
    ("combat", "战斗解锁"),
)


def get_puzzle_guide(marker: MapMarker) -> PuzzleGuide | None:
    """按点位 item_id 查询通用玩法速查指引（O(1)），并对新版本未知子类/任务提供安全兜底。"""
    guide = _GUIDES_BY_ITEM_ID.get(marker.item_id)
    if guide is not None:
        return guide
    if marker.quest_info is not None:
        one = marker.quest_info.hint or marker.quest_info.first or "查看下方任务详情与前置条件"
        return PuzzleGuide(
            item_id=marker.item_id or marker.category,
            title=marker.item_name or ("轶闻任务" if marker.category == "anecdote" else "市民差事"),
            group="search",
            badge="任务指引",
            short_badge="任务",
            one_liner=one,
            steps=marker.quest_info.steps,
            tip=f"前置条件：{marker.quest_info.gate}" if marker.quest_info.gate else "",
        )
    if marker.category == "chest":
        return _GUIDES_BY_ITEM_ID["chest_white"]
    if marker.category == "collect":
        return PuzzleGuide(
            item_id=marker.item_id or "collect",
            title=marker.item_name or "收藏品",
            group="search",
            badge="收藏拾取",
            short_badge="收藏",
            one_liner="靠近闪光点或陈设按 F 交互即可收录（≤40px 支持自动勾销）",
            steps=("对照实景截图寻找桌面、书架或墙边的收藏物并按 F 拾取。",),
        )
    # 未来新版本新增未知探索/挑战子类时的通用兜底（确保不空白、不报错）
    if marker.objective or marker.item_name:
        one = marker.objective or f"{marker.item_name}（新版点位）：靠近并按游戏内提示交互完成"
        return PuzzleGuide(
            item_id=marker.item_id or marker.category,
            title=marker.item_name or marker.category,
            group="other",
            badge="探索指引",
            short_badge=(marker.item_name[:2] if marker.item_name else "点位"),
            one_liner=one,
            steps=("对照实景截图与原生线索完成交互，完成后可按 F10 手动标记。",),
        )
    return None


def get_puzzle_guide_by_item_id(item_id: str) -> PuzzleGuide | None:
    """按子类 item_id 直接查询玩法指引（用于分类树 tooltip 与图鉴）。"""
    return _GUIDES_BY_ITEM_ID.get(item_id)


def get_marker_radar_kind(marker: MapMarker) -> str:
    """返回小雷达绘制用的机制分类键：chest / puzzle / combat / search / gather / other。"""
    if marker.category == "chest":
        return "chest"
    if marker.category == "gather":
        return "gather"
    guide = _GUIDES_BY_ITEM_ID.get(marker.item_id)
    if guide is not None:
        if guide.group in ("puzzle", "combat", "search"):
            return guide.group
    if marker.category == "collect":
        return "search"
    # 对未来新版本未知 explore 子类按命名关键词智能归类
    iid_l = marker.item_id.lower()
    if any(k in iid_l for k in ("boss", "fight", "battle", "danger", "crisis", "enemy")):
        return "combat"
    if any(k in iid_l for k in ("puzzle", "lock", "grid", "repair", "switch", "door", "lamp")):
        return "puzzle"
    if any(k in iid_l for k in ("cat", "find", "search", "package", "rumor", "clue", "collect")):
        return "search"
    return "other"


def list_all_guides(group: str = "all") -> list[PuzzleGuide]:
    """按分组返回全部内置玩法速查卡（供「解谜图鉴」弹窗使用）。"""
    items = list(_GUIDES_BY_ITEM_ID.values())
    if group and group != "all":
        items = [g for g in items if g.group == group]
    order = {"puzzle": 0, "chest": 1, "search": 2, "combat": 3, "other": 4}
    items.sort(key=lambda g: (order.get(g.group, 9), g.title))
    return items


def create_guide_dialog(parent=None, *, initial_item_id: str = ""):
    """懒加载创建轻量「解谜图鉴」速查弹窗（纯 PySide6-Essentials，零网络/零外链）。"""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QComboBox,
        QDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )

    dlg = QDialog(parent)
    dlg.setWindowTitle("SVHP · 解谜与宝箱速查图鉴（纯本地通用指引）")
    dlg.resize(740, 620)
    dlg.setStyleSheet(
        "QDialog { background: #12151E; color: #EFE7D4; font-size: 12px; }"
        "QLineEdit, QComboBox { background: #0D1018; border: 1px solid #4A4030; border-radius: 4px; padding: 5px; color: #EFE7D4; }"
        "QScrollArea { border: none; background: transparent; }"
    )
    outer = QVBoxLayout(dlg)
    outer.setContentsMargins(12, 12, 12, 12)
    outer.setSpacing(8)

    intro = QLabel("说明：以下为纯本地整理的通用机制玩法速查；若具体保险箱/电门在外部地图包中自带密码或线索，会在 F9 右侧情报卡与小雷达预览区自动高亮置顶。")
    intro.setWordWrap(True)
    intro.setStyleSheet("color: #B8C0D2; font-size: 11px;")
    outer.addWidget(intro)

    bar = QHBoxLayout()
    bar.setSpacing(8)
    combo = QComboBox()
    for key, label in _GROUP_LABELS:
        combo.addItem(label, key)
    bar.addWidget(combo)
    edit = QLineEdit()
    edit.setPlaceholderText("搜索机关名 / 关键词（如：电门、电网、密码、猫咪）…")
    edit.setClearButtonEnabled(True)
    bar.addWidget(edit, 1)
    outer.addLayout(bar)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    cl = QVBoxLayout(content)
    cl.setContentsMargins(2, 2, 6, 2)
    cl.setSpacing(8)
    scroll.setWidget(content)
    outer.addWidget(scroll, 1)

    _group_colors = {
        "puzzle": "#5CE1FF",
        "chest": "#FFD048",
        "search": "#6EE8B2",
        "combat": "#FF7A7A",
    }

    def _rebuild() -> None:
        while cl.count():
            it = cl.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        grp = str(combo.currentData() or "all")
        q = edit.text().strip().lower()
        guides = list_all_guides(grp)
        shown = 0
        for g in guides:
            hay = " ".join((g.title, g.badge, g.short_badge, g.one_liner, " ".join(g.steps), g.tip)).lower()
            if q and q not in hay:
                continue
            card = QWidget()
            is_hi = bool(initial_item_id and g.item_id == initial_item_id)
            border = "#F4D47A" if is_hi else "#3E3526"
            card.setStyleSheet(f"QWidget {{ background: #191D28; border: 1px solid {border}; border-radius: 6px; }}")
            vl = QVBoxLayout(card)
            vl.setContentsMargins(12, 10, 12, 10)
            vl.setSpacing(4)
            col = _group_colors.get(g.group, "#EFE7D4")
            hdr = QLabel(f'<span style="color:{col};font-weight:bold;">[{g.badge} · {g.short_badge}]</span> &nbsp;<b>{g.title}</b>')
            hdr.setTextFormat(Qt.TextFormat.RichText)
            hdr.setStyleSheet("border: none; background: transparent; font-size: 13px; color: #F6E9C8;")
            vl.addWidget(hdr)
            ol = QLabel(g.one_liner)
            ol.setWordWrap(True)
            ol.setStyleSheet("border: none; background: transparent; color: #DCE6F6; font-size: 12px;")
            vl.addWidget(ol)
            if g.steps:
                st_txt = "\n".join(f"{i}. {s}" for i, s in enumerate(g.steps, start=1))
                st_lbl = QLabel(st_txt)
                st_lbl.setWordWrap(True)
                st_lbl.setStyleSheet("border: none; background: transparent; color: #C2CAD8; font-size: 11px;")
                vl.addWidget(st_lbl)
            if g.tip:
                tp = QLabel(f"💡 {g.tip}")
                tp.setWordWrap(True)
                tp.setStyleSheet("border: none; background: transparent; color: #EED596; font-size: 11px;")
                vl.addWidget(tp)
            cl.addWidget(card)
            shown += 1
        if shown == 0:
            empty = QLabel("未找到匹配的机制说明。")
            empty.setStyleSheet("color: #9DA6BA; padding: 20px;")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(empty)
        cl.addStretch(1)

    combo.currentIndexChanged.connect(_rebuild)
    edit.textChanged.connect(_rebuild)
    _rebuild()
    return dlg
