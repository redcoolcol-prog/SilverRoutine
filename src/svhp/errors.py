"""统一错误代码体系（SR-xxxx）与异常自动归类。

设计原则：
- 零侵入、纯标准库：无需重写全部已有 raise 语句，自动按异常类型、关键词与任务上下文归类；
- 面向玩家自助排障：每条错误码均绑定简体中文标题、一句话排查建议与文档锚点（docs/ERROR_CODES.md）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from svhp.config import ERROR_CODES_DOC_URL

_CODE_RE = re.compile(r"\b(SR-\d{4})\b")


@dataclass(frozen=True)
class ErrorSpec:
    """单条错误码定义。"""

    code: str
    category: str
    title: str
    hint: str
    is_user_stop: bool = False

    @property
    def doc_anchor(self) -> str:
        return self.code.lower()

    @property
    def doc_url(self) -> str:
        return f"{ERROR_CODES_DOC_URL}#{self.doc_anchor}"


_SPECS: tuple[ErrorSpec, ...] = (
    # SR-1xxx：环境、权限与游戏窗口
    ErrorSpec(
        "SR-1001",
        "环境与窗口",
        "未以管理员权限运行",
        "请关闭软件后右键主程序选择「以管理员身份运行」，避免模拟键鼠被 Windows UIPI 拦截。",
    ),
    ErrorSpec(
        "SR-1002",
        "环境与窗口",
        "未检测到可见游戏窗口",
        "请确认《白银之城》已启动且未最小化；如需自动拉起，请先在「设置」绑定官方 Launcher.exe。",
    ),
    ErrorSpec(
        "SR-1003",
        "环境与窗口",
        "游戏窗口比例或分辨率异常",
        "建议在游戏设置中切换为 16:9 窗口化或无边框（推荐 1920×1080 或 1600×900，不低于 1280×720）。",
    ),
    ErrorSpec(
        "SR-1004",
        "环境与窗口",
        "游戏窗口切至前台失败",
        "请勿在运行期间最小化或手动遮挡游戏窗口，并确认软件已以管理员权限运行。",
    ),
    # SR-2xxx：官方启动器与进大世界
    ErrorSpec(
        "SR-2001",
        "启动器与进游戏",
        "未找到官方启动器 Launcher.exe",
        "请前往左侧「设置」页点击「自动探查」或「手动选择」绑定《白银之城》官方 Launcher.exe。",
    ),
    ErrorSpec(
        "SR-2002",
        "启动器与进游戏",
        "遇到账号登录或验证码界面已安全停机",
        "软件绝不代填账号密码或验证码，请手动完成登录并进入游戏后重新点击出发。",
    ),
    ErrorSpec(
        "SR-2003",
        "启动器与进游戏",
        "启动器更新或资源校验超时",
        "游戏正在下载更新或校验资源完整性，请待更新完成后再启动自动化任务。",
    ),
    ErrorSpec(
        "SR-2004",
        "启动器与进游戏",
        "标题页进入大世界超时",
        "请检查网络连接、游戏公告弹窗或维护状态；手动进大世界后可继续使用。",
    ),
    ErrorSpec(
        "SR-2005",
        "启动器与进游戏",
        "无法安全返回大世界主界面",
        "请先手动按 ESC 关掉当前特殊弹窗、剧情对话或教学遮罩，回到大世界后再试。",
    ),
    # SR-3xxx：抓帧与视觉 OCR
    ErrorSpec(
        "SR-3001",
        "抓帧与视觉识别",
        "游戏画面抓取失败（WGC / MSS）",
        "请确认游戏未最小化且未处于独占全屏，关闭第三方强遮挡覆层后重试；Win10 旧版会自动回退兼容模式。",
    ),
    ErrorSpec(
        "SR-3002",
        "抓帧与视觉识别",
        "连续黑屏帧超时",
        "游戏可能卡在加载过场、窗口已最小化或开启了异常 HDR/独占全屏，请切回 16:9 窗口化或无边框。",
    ),
    ErrorSpec(
        "SR-3003",
        "抓帧与视觉识别",
        "视觉 OCR 引擎初始化或识别异常",
        "请检查 rapidocr / onnxruntime 环境是否完整，或被杀毒软件误拦截隔离。",
    ),
    ErrorSpec(
        "SR-3004",
        "抓帧与视觉识别",
        "等待界面元素超时",
        "请核对游戏语言为简体中文、画质与 16:9 比例正常，并附带脱敏快照反馈对应界面。",
    ),
    # SR-4xxx：日常一条龙任务
    ErrorSpec(
        "SR-4001",
        "日常一条龙",
        "Esc 菜单或界面导航未命中",
        "请先回到大世界主界面或 Esc 菜单页，确认无弹窗遮挡后再点击「断点续跑」。",
    ),
    ErrorSpec(
        "SR-4002",
        "日常一条龙",
        "历练清体力流程异常",
        "请检查精力余额、目标副本是否已解锁以及游戏内简化战斗设置，可在「今日行程」点断点续跑。",
    ),
    ErrorSpec(
        "SR-4003",
        "日常一条龙",
        "调整游戏时间至深夜 0:00 失败",
        "当前剧情或场景可能锁定了游戏时间；可在「设置」暂时关闭「清体力前自动调至深夜 0:00」。",
    ),
    ErrorSpec(
        "SR-4004",
        "日常一条龙",
        "城市地产收益步骤异常",
        "请确认「城市地产」功能已解锁且无引导弹窗遮挡，必要时手动收一次后重试。",
    ),
    ErrorSpec(
        "SR-4005",
        "日常一条龙",
        "侦探行令步骤异常",
        "请确认当期「侦探行令」已开放且页面无季末结算动画遮挡。",
    ),
    ErrorSpec(
        "SR-4006",
        "日常一条龙",
        "城中漫游（待办事项）步骤异常",
        "请确认待办事项页可正常打开且无弹窗遮挡后重试。",
    ),
    # SR-5xxx：城中玩法模块
    ErrorSpec(
        "SR-5001",
        "城中玩法",
        "咖啡工坊识别或运行超时",
        "请先停在咖啡工坊玩法内并保持 16:9 窗口清晰无遮挡，低帧率电脑请适当降低游戏画质。",
    ),
    ErrorSpec(
        "SR-5002",
        "城中玩法",
        "红藤秘弈识别或对弈异常",
        "请确认当前处于红藤秘弈棋盘界面且画面无弹窗遮挡后重新启动。",
    ),
    ErrorSpec(
        "SR-5003",
        "城中玩法",
        "外部离线地图包无效或加载失败",
        "请确认所选目录包含 assets/map.webp 与 data.js，并在地图包更新后检查软件是否为最新版。",
    ),
    ErrorSpec(
        "SR-5004",
        "城中玩法",
        "地图进度文件导入或导出失败",
        "请检查 JSON 文件编码（推荐 UTF-8）是否完整，以及目标保存目录是否具有写入权限。",
    ),
    ErrorSpec(
        "SR-5005",
        "城中玩法",
        "希尔伯特旅馆识别或运行异常",
        "请确认已进入希尔伯特旅馆或大世界主界面、画面为 16:9 无遮挡，并优先在游戏内开启官方简化模式。",
    ),
    # SR-9xxx：通用状态与未预期异常
    ErrorSpec(
        "SR-9001",
        "通用状态",
        "用户主动急停",
        "检测到急停热键（F8）或手动停止请求，任务已安全中止（非程序故障）。",
        is_user_stop=True,
    ),
    ErrorSpec(
        "SR-9999",
        "通用状态",
        "未预期程序异常",
        "请前往「行动卷宗」点击「复制诊断信息」，并附上最近脱敏快照提交 GitHub Issue。",
    ),
)

ERROR_CATALOG: dict[str, ErrorSpec] = {spec.code: spec for spec in _SPECS}


def list_error_specs() -> list[ErrorSpec]:
    """按编号顺序返回全部已定义错误码清单。"""
    return list(_SPECS)


def get_error_spec(code: str) -> ErrorSpec | None:
    """按错误码字符串查找定义（大小写不敏感）。"""
    key = str(code or "").strip().upper()
    return ERROR_CATALOG.get(key)


def extract_error_code(text: str) -> str | None:
    """从文本中提取首个 SR-xxxx 错误码。"""
    m = _CODE_RE.search(str(text or ""))
    return m.group(1) if m else None


def classify_error(
    exc: BaseException | str,
    *,
    task_id: str = "",
    step_id: str = "",
) -> ErrorSpec:
    """根据异常类型、错误文本与任务/步骤上下文自动归类为标准 ErrorSpec。"""
    from svhp.capture import BlackFrameError, CaptureError
    from svhp.engine import StopRequested, TaskTimeoutError

    raw_text = str(exc or "").strip()
    existing = extract_error_code(raw_text)
    if existing and existing in ERROR_CATALOG:
        return ERROR_CATALOG[existing]

    # 1. 强类型优先判断
    if isinstance(exc, StopRequested):
        if "前台" in raw_text:
            return ERROR_CATALOG["SR-1004"]
        return ERROR_CATALOG["SR-9001"]
    if isinstance(exc, BlackFrameError):
        return ERROR_CATALOG["SR-3002"]
    if isinstance(exc, CaptureError):
        if "窗口" in raw_text and ("未找到" in raw_text or "未检测到" in raw_text):
            return ERROR_CATALOG["SR-1002"]
        if "黑屏" in raw_text:
            return ERROR_CATALOG["SR-3002"]
        return ERROR_CATALOG["SR-3001"]

    low = raw_text.lower()
    task_low = str(task_id or "").strip().lower()
    if task_low.startswith("pipeline_"):
        task_low = task_low[len("pipeline_") :]
    step_low = str(step_id or "").strip().lower()
    if step_low.startswith("pipeline_"):
        step_low = step_low[len("pipeline_") :]

    # 2. 精确关键词优先归类（跨模块通用故障）
    if any(w in raw_text for w in ("急停", "主动取消", "已请求停止")):
        return ERROR_CATALOG["SR-9001"]
    if any(w in raw_text for w in ("验证码", "登录账号", "请输入密码", "扫码登录", "人机验证")):
        return ERROR_CATALOG["SR-2002"]
    if "launcher.exe" in low or "未找到官方启动器" in raw_text or "未探测到官方启动器" in raw_text:
        return ERROR_CATALOG["SR-2001"]
    if any(w in raw_text for w in ("更新中", "下载中", "校验中", "资源完整性")) and "超时" in raw_text:
        return ERROR_CATALOG["SR-2003"]
    if any(w in raw_text for w in ("标题", "进入大世界", "点击进入")) and ("未识别" in raw_text or "未在底部" in raw_text or "超时" in raw_text):
        return ERROR_CATALOG["SR-2004"]
    if "连续按 ESC" in raw_text or "仍未回到大世界" in raw_text:
        return ERROR_CATALOG["SR-2005"]
    if "持续黑屏" in raw_text or "全黑" in raw_text:
        return ERROR_CATALOG["SR-3002"]
    if "管理员" in raw_text and "权限" in raw_text:
        return ERROR_CATALOG["SR-1001"]
    if "切至前台" in raw_text or "切到前台" in raw_text or "不在前台" in raw_text:
        return ERROR_CATALOG["SR-1004"]
    if ("16:9" in raw_text or "分辨率" in raw_text) and ("非" in raw_text or "偏小" in raw_text or "比例" in raw_text):
        return ERROR_CATALOG["SR-1003"]
    if ("未找到" in raw_text or "未检测到" in raw_text) and "窗口" in raw_text:
        return ERROR_CATALOG["SR-1002"]
    if any(w in low for w in ("rapidocr", "onnxruntime", "ocr")):
        return ERROR_CATALOG["SR-3003"]
    if any(w in raw_text for w in ("抓帧", "wgc", "windows_capture", "printwindow", "截屏")):
        return ERROR_CATALOG["SR-3001"]

    # 3. 业务模块细化关键词（明确指向希尔伯特旅馆/独立城中玩法时优先于「精力/领奖」等通用词）
    if (
        task_low == "hilbert"
        or step_low == "hilbert"
        or any(w in raw_text for w in ("希尔伯特", "旅馆", "礼宾卡", "催化剂", "退房离店"))
    ):
        return ERROR_CATALOG["SR-5005"]
    if any(w in raw_text for w in ("0:00", "深夜", "时间流逝", "调整时间", "游戏时间")):
        return ERROR_CATALOG["SR-4003"]
    if any(w in raw_text for w in ("Esc 菜单", "大世界主界面或 Esc", "无法打开菜单", "导航")):
        return ERROR_CATALOG["SR-4001"]
    if any(w in raw_text for w in ("历练", "精力", "副本卡片", "沙漏", "日常筹备", "行装整顿", "手法积累", "潜质探索", "重案回顾", "领奖")):
        return ERROR_CATALOG["SR-4002"]
    if any(w in raw_text for w in ("城市地产", "地产", "沙龙", "协助报告")):
        return ERROR_CATALOG["SR-4004"]
    if any(w in raw_text for w in ("侦探行令", "行令纪事")):
        return ERROR_CATALOG["SR-4005"]
    if any(w in raw_text for w in ("城中漫游", "待办事项", "活跃度")):
        return ERROR_CATALOG["SR-4006"]
    if any(w in raw_text for w in ("咖啡", "工坊")):
        return ERROR_CATALOG["SR-5001"]
    if any(w in raw_text for w in ("红藤", "秘弈")):
        return ERROR_CATALOG["SR-5002"]
    if any(w in raw_text for w in ("map.webp", "地图包", "data.js", "外部地图")):
        return ERROR_CATALOG["SR-5003"]
    if any(w in raw_text for w in ("进度文件", "导入进度", "导出进度")):
        return ERROR_CATALOG["SR-5004"]

    # 4. 上下文兜底（step_id / task_id）
    ctx_key = step_low or task_low
    ctx_map = {
        "stamina": "SR-4002",
        "game_time": "SR-4003",
        "estate": "SR-4004",
        "battle_pass": "SR-4005",
        "todo": "SR-4006",
        "nav": "SR-4001",
        "title_screen": "SR-2004",
        "coffee": "SR-5001",
        "redvine": "SR-5002",
        "map_radar": "SR-5003",
        "hilbert": "SR-5005",
    }
    if ctx_key in ctx_map:
        return ERROR_CATALOG[ctx_map[ctx_key]]

    if isinstance(exc, TaskTimeoutError) or "超时" in raw_text:
        return ERROR_CATALOG["SR-3004"]
    return ERROR_CATALOG["SR-9999"]


def format_error_message(
    exc: BaseException | str,
    *,
    task_id: str = "",
    step_id: str = "",
    include_hint: bool = True,
) -> str:
    """将异常或报错文本格式化为带 `[SR-xxxx]` 编号与可选排查建议的用户可读文案。"""
    spec = classify_error(exc, task_id=task_id, step_id=step_id)
    text = str(exc or "").strip() or spec.title
    prefix = f"[{spec.code}] " if not text.startswith(f"[{spec.code}]") else ""
    if spec.is_user_stop or not include_hint:
        return f"{prefix}{text}"
    return f"{prefix}{text}（建议：{spec.hint}）"
