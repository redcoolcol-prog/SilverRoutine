# SilverRoutine v1.0.34 实施计划书：空间重构 · 东方机能新主题 · 强动效 · 低配无损优化 · 周常闭环

> **版本定位**：`v1.0.34`（亦可于发版评审时视视觉与体验焕新幅度定名为 `v1.1.0`）。本计划以 `v1.0.33` 及当前工作区 **QQ 群抢先测试版**（AUTO-MAS Phase 1 接入、热更/安装器稳健修复、切前台与历练/咖啡/红藤导航修复）为基线，面向全体公开玩家完成一次 **界面空间解放、多主题视觉焕新、高辨识度动效、低配电脑无损性能优化** 与 **周常条件编排 / 排障闭环** 的全面升级。  
> **架构与合规红线**：严格遵循 [AGENTS.md](../AGENTS.md) ——
> 1. **仅纯视觉像素识别 + 标准键鼠模拟**；严禁自动登录、代填账密、过验证码、多号切号、内存/封包修改及付费入口点击；全程保留 `F8` 秒停。
> 2. **零新增第三方重依赖**：所有新主题、切页动效、脱敏打包与低配调度均基于现有 `PySide6`（纯 `QPainter`）、Python 标准库与轻量 Win32 API 实现，保持便携轻量。
> 3. **低配优化铁律（零功能删减）**：所有针对低端电脑的优化仅作用于视觉渲染降耗、算力线程削峰与空闲内存回收，**严禁阉割、跳过或降低任何日常/城中玩法/防呆/识别核心功能**。
> 4. **离线测试安全**：所有新增单元测试统一使用 `DryRunInput` 与依赖注入，严禁发送真实键鼠输入、严禁触网、严禁修改真实系统计划任务。

---

## 0. 现状基线盘点（群测预览版已就绪，勿重复造轮子）

在动手前，以下能力已在仓库或当前工作区落地，本计划直接复用并增量扩展：

1. **AUTO-MAS Phase 1 接入**（当前工作区已实现，待验收提交）：
   - `data/logs/latest.log` 镜像日志 + 完整日期时间戳 `YYYY-MM-DD HH:MM:SS`（[src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py)）
   - 统一终结哨兵 `[SVHP:SUCCESS]` / `[SVHP:STOPPED]` / `[SVHP:ERROR]` 与 `--close-game-on-error`（[src/svhp/scheduler.py](file:///e:/SVHP/src/svhp/scheduler.py)、[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)）
   - 定时弹窗一键复制 AUTO-MAS 参数（[src/svhp/gui/schedule_dialog.py](file:///e:/SVHP/src/svhp/gui/schedule_dialog.py)）与接入指南 [docs/AUTO_MAS_GUIDE.md](file:///e:/SVHP/docs/AUTO_MAS_GUIDE.md)
2. **更新、安装器与玩法修复**（当前工作区已实现）：
   - `updater.py` 规范化 `uv.lock` 计算 `runtime_hash`、升级失败提示落盘与消费 `consume_last_update_error()`；`parse_version()` 已原生支持预发布后缀比较（`1.0.34-beta.1 < 1.0.34`）；
   - `build_installer.ps1` / `installer.iss` 已分离展示版本号与 4 段 `AppFileVersion`；
   - `window.py` 前台激活增强、`stamina.py` / `coffee/runner.py` / `redvine/runner.py` 导航与定位修复。
3. **既有基础设施（直接复用）**：
   - 系统托盘最小化常驻与精力倒计时、首次免责声明弹窗 `DisclaimerDialog`、`run_environment_check()` 一键环境体检、红藤 AI 主流模型预设、`AnimatedStackedWidget` 无闪白离屏抓图切页底座、`OcrEngine` 懒加载与 ROI 帧差缓存。

---

## 1. 模块一：群测收口与傻瓜式排障闭环（P0）

### 1.1 群测改动收口与升级链路验证
- **涉及文件**：[README.md](file:///e:/SVHP/README.md)、[src/svhp/updater.py](file:///e:/SVHP/src/svhp/updater.py)、[tests/test_updater.py](file:///e:/SVHP/tests/test_updater.py)
- **具体要求**：
  1. 在 [README.md](file:///e:/SVHP/README.md) 命令行小节补入指向 [docs/AUTO_MAS_GUIDE.md](file:///e:/SVHP/docs/AUTO_MAS_GUIDE.md) 的显眼链接。
  2. 补充 `test_updater.py` 专项回归用例：覆盖 **`1.0.34-beta.1` / `1.0.34a1` / `1.0.34rc1` → `1.0.34` 正式版** 的版本比较、热更补丁与安装包选择策略，确保装了 QQ 群抢先测试版的玩家在正式版发布后能准确弹出更新条并原地平滑升级回正式版。

### 1.2 增强环境体检（补齐 HDR 与多屏/带鱼屏检测）
- **涉及文件**：[src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py)、[tests/test_diagnostics.py](file:///e:/SVHP/tests/test_diagnostics.py)
- **具体要求**：
  1. 新增只读 Win32 检测助手 `detect_hdr_enabled() -> bool | None`（基于 `QueryDisplayConfig` / `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO`，异常安全降级为 `None`，支持单测依赖注入）。
  2. 在 `run_environment_check()` 新增检测项：
     - **HDR 显示状态**：开启 HDR 时返回 `warn`（说明 HDR 可能导致部分画面色偏或手牌识别下降，建议游戏窗口关闭 Auto HDR 或开启红藤自适应）。
     - **多屏/带鱼屏比例提示**：当检测到主/目标显示器非 16:9（如 21:9/32:9）或游戏窗口位于高缩放副屏时，返回 `warn` 并引导点击「一键规范 16:9 游戏窗口」。
     - **启动器路径与当前性能/捕获模式摘要**：写入体检报告方便排障。

### 1.3 一键导出「脱敏诊断包（`.zip`）」
- **涉及文件**：[src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py)、[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)、[tests/test_diagnostics.py](file:///e:/SVHP/tests/test_diagnostics.py)
- **具体要求**：
  1. 新增 `export_diagnostic_bundle(output_path: Path | None = None, *, ...) -> Path`（纯标准库 `zipfile`）：
     - 打包内容：
       - `env_check.txt`（最新环境体检报告 + 系统/性能档位/主题/捕获模式摘要）
       - `logs/latest.log` 与最近 1 份 `session_*.log`（全量经 `sanitize_text()` 二次兜底）
       - `snapshots/`（最近最多 3 份 `.tmp/diagnostics/` 下的脱敏 `frame.png` + `report.json`；写入前二次核验 `report.json` 已脱敏）
       - `configs/launcher_prefs_sanitized.json` 与 `configs/pipelines_sanitized.json`（脱敏摘要）
     - **强隐私白名单与敏感抹除（必须写单测断言）**：
       - **绝不打包** `data/notifier.json`（推送 Webhook/Token/Secret）；
       - **自动抹除** 红藤 AI 配置中的 `api_key`、`launcher_path` 中的 Windows 用户名目录段、任何形如 `UID` / `token=` / `key=` 的敏感串；
       - 默认输出到 `APP_ROOT / ".tmp" / f"SilverRoutine_Diag_{YYYYMMDD_HHMMSS}.zip"`（不污染 `data/`）。
  2. 在 GUI「行动卷宗」与异常停止提示区新增 **「一键导出诊断包」** 按钮，导出完成后弹出轻量提示并可选一键在资源管理器中选中该 `.zip`（`explorer /select,<path>`）。

---

## 2. 模块二：UI 空间重构与信息降噪（P0）

当前主窗口固定初始 `1140×820`（最小 `1040×740`），左侧边栏固定 `212px`，随着日常、排班、送礼、Pipeline、四大城中玩法、定时、AUTO-MAS、远程推送与手机看板不断叠加，单页信息密度已严重过载。本模块在**保留全部既有功能入口**的前提下重新规划空间：

### 2.1 自适应窗口尺寸记忆 + 可折叠侧边栏
- **涉及文件**：[src/svhp/gui/prefs.py](file:///e:/SVHP/src/svhp/gui/prefs.py)、[src/svhp/gui/widgets.py](file:///e:/SVHP/src/svhp/gui/widgets.py)、[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)
- **具体要求**：
  1. **屏幕自适应初始尺寸**：
     - 首次启动（无已保存窗口尺寸）根据当前屏幕可用工作区 `screen.availableGeometry()` 自动计算：
       - 常规 1080p 桌面：默认 **`1260×840`**；
       - 2K/4K 宽屏桌面（可用宽度 ≥ 1600）：默认 **`1360×900`**；
       - 小屏/高缩放笔记本：自动夹紧在 `availableGeometry * 0.92` 以内，避免窗口超出屏幕底部；最小尺寸调整为 **`1060×720`**。
     - `LauncherPrefs` 新增 `window_width: int = 0`、`window_height: int = 0`、`sidebar_collapsed: bool = False`，记忆用户手动调整后的尺寸与折叠状态（加载时自动校验边界，防止更换显示器后窗口越界）。
  2. **侧边栏一键折叠（`212px ↔ 68px`）**：
     - 在侧边栏顶部/底部增加精巧折叠按钮（支持快捷键 `Ctrl+B`）。
     - 折叠为 `68px` 图标窄轨时：隐藏副标题与中英文长标签，仅保留居中自定义绘制图标 + 选中高亮条 + 悬停 ToolTip，内容区立刻多出 **`144px`** 横向宽度；配合平滑宽度过渡（低配模式瞬切）。

### 2.2 「今日行程」双栏工作台 + 右侧滑出配置抽屉
- **涉及文件**：[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)、[src/svhp/gui/widgets.py](file:///e:/SVHP/src/svhp/gui/widgets.py)
- **具体要求**：
  1. **重构「今日行程」为左右双栏（约 `62% : 38%`）**：
     - **左栏（任务清单区）**：顶部展示紧凑的「本周周常进度小条（见模块六）」，下方为 5 张精炼日常行程卡（每卡保留：勾选框 + 图标 + 名称 + 一行状态/配置摘要胶囊 + 右侧「配置 ⚙」按钮）。
     - **右栏（固定行动控台）**：常驻「主出发 / F8 急停」行动卡、精力估算与回满倒计时卡、收尾动作快捷选择、以及简洁版实时动态日志（点「展开全量日志」可查看完整记录）。
  2. **右侧滑出配置抽屉（`SlideOverDrawer`）**：
     - 将原本直接摊在「今日行程」页面里占满屏幕的 **历练多本排班/预设/周历映射** 与 **每日送礼偏好/古董币补货配置** 移入可复用右侧抽屉组件（宽 `440~480px`，带主内容区微暗遮罩、点空白或 `Esc` 收起，所有已有控件与信号连接 100% 复用，不丢任何功能与测试对象名）。

### 2.3 「设置」页 5 分组顶部分栏标签（消除超长滚动条）
- **涉及文件**：[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)
- **具体要求**：
  - 将当前单页超长滚动的「设置」页重构为顶部 **5 个分段标签（横向滑动 `AnimatedStackedWidget`）**：
    1. **基础与窗口**：游戏启动器路径绑定、一键规范 16:9 窗口、画面捕获模式（WGC / mss）、简化战斗防呆核验、跨日刷新时刻、失败自动重试；
    2. **外观与动效**：主题皮肤选择（雾都鎏金 / 天青曜墨 / 月白素笺）、液态玻璃效果、页面切换动效风格与强度、运行期悬浮日志模式、最小化到系统托盘；
    3. **性能与低配**：三档性能预设（高质流畅 / 均衡默认 / 低配极速）+ 折叠式高级算力/渲染节流细项 + 轻量硬件感知推荐条；
    4. **定时与联动**：多定时计划管理、AUTO-MAS 接入参数与路径自检、远程战报推送、手机远程查看；
    5. **更新与诊断**：版本更新检查与镜像加速前缀、一键备份/还原 `data/`、一键导出脱敏诊断包、查看免责声明。

---

## 3. 模块三：多主题引擎 & 前卫东方机能新主题（P0）

### 3.1 Token 化多主题架构（零重启热切换）
- **涉及文件**：[src/svhp/gui/theme.py](file:///e:/SVHP/src/svhp/gui/theme.py)、[src/svhp/gui/prefs.py](file:///e:/SVHP/src/svhp/gui/prefs.py)、[src/svhp/gui/widgets.py](file:///e:/SVHP/src/svhp/gui/widgets.py)、[src/svhp/gui/log_overlay.py](file:///e:/SVHP/src/svhp/gui/log_overlay.py)、[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)
- **具体要求**：
  1. 在 `theme.py` 定义不可变 `@dataclass(frozen=True) class ThemeSpec`：
     - 完整语义色板：`ink`, `night`, `navy`, `royal`, `azure`, `silver`, `silver_lo`, `gold`, `gold_hi`, `gold_lo`, `ivory`, `mist`, `amber`, `crimson`, `jade`, `log_error`, `log_warn`, `log_section`, `log_live`, `log_dry`；
     - 视觉元属性：`id`, `name`, `subtitle`, `is_light: bool`, `frame_style: str`（`"ornate"` 复古雕花 / `"chamfer"` 45° 机能切角 / `"minimal"` 素笺细框）、`sweep_color: str`（切页流光主色）、`supports_liquid_glass: bool`。
  2. **100% 向下兼容既有颜色引用**：
     - 调用 `set_theme(theme_id)` 时，同步更新模块级语义属性（`T.INK`, `T.GOLD`, `T.IVORY` 等），使全仓库既有 `T.XXX` 绘制代码无需全部重写即可即时生效；
     - `_theme_icon_urls(theme_id)` 按 `theme_id` 隔离缓存子目录，防止切换主题时复用到旧色箭头/勾选图标；
     - [prefs.py](file:///e:/SVHP/src/svhp/gui/prefs.py) 的 `log_to_html()` 改读当前主题语义色（保证浅色主题下日志清晰高对比）；
     - 切换主题后立刻刷新主窗口 QSS、所有子控件重绘（`update()`）、以及已打开的悬浮日志窗与子弹窗样式，实现**运行期零重启热切换**。
  3. `LauncherPrefs` 新增 `theme_id: str = "victorian_gold"`（默认保留经典皮肤，老用户升级零突兀，新皮肤在外观页配可视化色块预览卡一键切换）。

### 3.2 三套主题视觉设计规格

| 主题 ID | 中文名与定位 | 核心色板（底色 / 面板 / 卡片 / 主强调 / 点睛 / 正文） | 几何与气质语言 |
| :--- | :--- | :--- | :--- |
| `victorian_gold` | **雾都鎏金（经典）** | `#080C18` / `#0E1528` / `#151E3A` / `#C9A961`（古铜金） / `#4F7BE0` / `#F2EDE0` | 保留现有维多利亚新艺术雕花线、菱形扣、怀表徽章与午夜液银质感 |
| `celadon_ink` | **天青曜墨 · 东方机能（前卫主打）** | `#0A0E11`（玄墨青黑） / `#10171C`（深釉青灰） / `#162026`（冷玉暗卡） / `#5CE1D3`（汝窑天青） / `#E24E42`（朱砂赤印） / `#ECF4F2`（凝霜玉白） | **墨底、天青骨、朱砂印**：45° 精密切角机能框（`chamfer`）、四角极细瞄准刻度、顶部微光能量线、呼吸状态点、无衬线粗标 + 等宽数字编号角标（`01 / STAMINA`），贴合国潮科幻与二游现代审美 |
| `moonlight_porcelain` | **月白素笺（轻盈日间浅色）** | `#F3F5F2`（宣纸月白） / `#E9EEEC`（素雾侧栏） / `#FFFFFF`（净瓷白卡） / `#255B63`（远山黛青） / `#C8463B`（朱砂印） / `#1A2428`（松墨深字） | 克制东方留白、极细青灰描边（`#CBD5D3`）、柔和微投影、朱砂点睛，专为白天偏好亮色清爽桌面的玩家设计（WCAG AA 对比度 ≥ 4.5:1） |

> **关键渲染细节**：在 `widgets.py` 的 `paint_ornate_frame()` 中按当前主题 `frame_style` 分流绘制：`"ornate"` 走原新艺术折线与菱形微钉；`"chamfer"` 绘制 45° 双切角外框 + 左上/右下微刻度线 + 激活态顶部 2px 天青流光细线；`"minimal"` 绘制干净圆角细线 + 顶部极淡黛青强调线。

---

## 4. 模块四：高辨识度窗口与页面切换动效（P1）

在现有 [widgets.py](file:///e:/SVHP/src/svhp/gui/widgets.py) 的 `AnimatedStackedWidget` / `_PageTransitionOverlay`（零闪白离屏 `QPixmap` 合成）基础上全面增强，告别“几乎看不出来”的微弱过渡：

### 4.1 三档页面切换风格（`transition_style`）
`LauncherPrefs` 新增 `transition_style: str = "parallax"`（可选 `parallax` / `sweep` / `none`）：

1. **`parallax`（视差景深滑移 · 推荐默认）**：
   - 时长 **`320ms`**，缓动曲线 **`QEasingCurve.Type.OutQuint`**；
   - **退场旧页**：沿反方向移动 `48px`，同时缩放 `1.00 → 0.95` 并淡出 `1.0 → 0.0`；
   - **进场新页**：从目标方向 `68px` 处滑入，同时缩放 `0.98 → 1.00` 并淡入 `0.0 → 1.0`；
   - 在视差交叠期间保持透明叠加，空间层次感与跟手度显著提升。
2. **`sweep`（流光幕布切页 · 前卫机能风高光）**：
   - 时长 **`340ms`**，在视差滑移的基础上叠加一道跟随当前主题 `sweep_color`（天青光束或鎏金细光）的斜向半透明渐变光带沿切页方向扫掠而过（宽 `120px`，仅 1 次 `QLinearGradient` 绘制，无 GPU 负担），极具二游客户端与战术终端质感。
3. **`none`（零动效瞬切）**：
   - `0ms` 直接 `super().setCurrentIndex(index)`，不抓图不建遮罩；**低配极速模式自动绑定此项**。

### 4.2 维度区分与微交互动效补齐
1. **纵横维度明确分离**：
   - 左侧主导航切换使用 **`vertical`（纵向）** 视差切页；
   - 「城中玩法」子页切换与「设置」5 大分组标签切换使用 **`horizontal`（横向）** 视差切页。
2. **侧边栏弹性追随指示条**：
   - 在 `Sidebar` 绘制一个独立的激活指示胶囊/竖条，点击导航项时用 `QVariantAnimation`（`260ms`, `OutBack` 轻微回弹）沿纵轴从旧按钮平滑滑移到新按钮（`none` 模式瞬移）。
3. **右侧抽屉 & 模态弹窗动效**：
   - `SlideOverDrawer` 打开/关闭使用 `260ms OutCubic` 水平滑入滑出 + 背景遮罩透明度渐变；
   - 通用自定义弹窗（如 [dialogs.py](file:///e:/SVHP/src/svhp/gui/dialogs.py) 弹窗基类）支持轻量淡入动效（低配模式自动关闭）。
4. **单元测试与不可见状态保护**：
   - 保持 `not self.isVisible()` 或 offscreen 环境下立即瞬切，不阻塞 `pytest` 快测试。

---

## 5. 模块五：低端性能电脑无损优化体系（P0 · 铁律：零功能删减）

> **核心承诺**：所有低配优化**绝不删除、不禁用、不阉割任何一项业务功能**（五步日常、周历、Pipeline、四大城中玩法、防呆、推送、看板全部完整可用），仅通过减少冗余重绘、限制与 UE5 游戏争核的后台算力、放宽非关键等待轮询以及空闲释放 OCR 内存来保护老旧设备与核显笔记本流畅运行。

### 5.1 配置模型与三档预设（[src/svhp/gui/prefs.py](file:///e:/SVHP/src/svhp/gui/prefs.py)）
新增不可变配置 `PerfConfig`（挂在 `LauncherPrefs.perf` 下，默认 `profile="balanced"`）：

| 字段 | `quality`（高质流畅） | `balanced`（均衡默认） | `low_spec`（低配极速） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `disable_animations` | `False` | `False` | `True` | 强制 `transition_style="none"`、关闭侧边栏/抽屉动效 |
| `disable_glass` | `False` | `False` | `True` | 自动关闭液态玻璃与窗口微透明（`WindowOpacity=1.0`） |
| `pause_ui_repaint_while_running` | `False` | `False` | `True` | 实机执行中暂停主窗口非必要动画/高频日志富文本重绘（可选自动最小化，任务完或点开立恢复，日志完整写盘） |
| `overlay_throttle_ms` | `0` | `120` | `400` | 悬浮日志窗合帧刷新节流间隔（减少透明叠加窗口重绘） |
| `below_normal_priority` | `False` | `False` | `True` | 实机任务执行期间通过 Win32 `SetPriorityClass` 将本进程临时调至 `BELOW_NORMAL_PRIORITY_CLASS`，结束后恢复 `NORMAL`，把 CPU 调度优先让给 UE5 游戏防掉帧 |
| `ocr_threads` | `2` | `2` | `1` | OpenCV 线程数 & ONNX Runtime `intra_op_num_threads` 上限 |
| `poll_interval_scale` | `1.0` (`0.25s`) | `1.0` (`0.25s`) | `1.7` (`~0.42s`) | 仅作用于常规画面等待轮询；**战斗 QTE / 希尔伯特子弹时间 / 红藤实时读牌显式豁免不降速** |
| `idle_unload_ocr_min` | `0`（不卸载） | `0` | `5`（分钟） | 任务空闲超 N 分钟自动卸载懒加载的 RapidOCR 实例并回收 ~200MB 内存，下次执行自动秒级懒重载 |
| `radar_fps_tier` | `smooth` (20) | `balanced` (16) | `ultra_power` (8) | 在 [config.py](file:///e:/SVHP/src/svhp/config.py) 的 `RADAR_FPS_TIERS` 新增 `ultra_power: ("超省电 (8 FPS)", 0.125)` |
| `remote_view_low_bandwidth` | `False` | `False` | `True` | 手机远程看板自动切 5 秒刷新 + 低质量紧凑 JPEG，减少老 CPU 编码开销 |

- **细粒度覆写支持**：切换三档预设一键填入对应推荐值；展开「高级性能微调」后用户可自由单独开关任意一项（档位标记切换为 `custom`）。

### 5.2 底层实施点（干净、零耦合）
1. **[src/svhp/vision.py](file:///e:/SVHP/src/svhp/vision.py)**：
   - `OcrEngine` 新增 `set_thread_limit(threads: int)`（同步调用 `cv2.setNumThreads(t)`；若参数变化且当前未在推理，标记下次重载生效）；
   - `OcrEngine` 新增 `unload() -> bool`（加锁释放 `self._engine = None` + `clear_cache()` + `gc.collect()`，安全回收 RAM，下次 `read()` 透明懒加载）；
   - 新增模块级工具函数 `apply_perf_to_ocr(ocr_threads: int)` 与 `unload_default_ocr()`。
2. **[src/svhp/engine.py](file:///e:/SVHP/src/svhp/engine.py)**：
   - `BotContext` 新增 `poll_interval_scale: float = 1.0`；`wait_until(..., realtime: bool = False)` 在 `not realtime` 时按 `poll_interval * poll_interval_scale` 计算常规等待节拍，关键实时环节传入 `realtime=True` 保持原速响应。
   - 新增轻量上下文管理器 `process_priority_guard(below_normal: bool)`（纯 `ctypes.windll.kernel32.SetPriorityClass`，非 Windows 为 no-op，异常吞掉不中断任务）。
3. **[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py) & [src/svhp/gui/log_overlay.py](file:///e:/SVHP/src/svhp/gui/log_overlay.py)**：
   - 维护一个空闲计时器 `QTimer`：无运行任务且开启 `idle_unload_ocr_min > 0` 时，超时后后台调用 `unload_default_ocr()` 并记一行低噪音日志；
   - `LogOverlay` 支持按 `overlay_throttle_ms` 合并短时间连续日志再刷 UI；
   - **轻量硬件感知建议条（纯只读、绝不强改）**：启动检测逻辑 CPU 核心数 `os.cpu_count() <= 4` 或物理内存 `<= 8 GB`（Win32 `GlobalMemoryStatusEx`）且当前非 `low_spec` 时，仅在「设置 → 性能与低配」顶部显示温和推荐条，由用户主动点击一键启用。

---

## 6. 模块六：周常条件编排 & 方案抄作业（P1）

### 6.1 轻量周常进度存储（`data/weekly_progress.json`）
- **涉及文件**：[src/svhp/config.py](file:///e:/SVHP/src/svhp/config.py)、[src/svhp/progress.py](file:///e:/SVHP/src/svhp/progress.py)、[tests/test_progress.py](file:///e:/SVHP/tests/test_progress.py)
- **具体要求**：
  1. 新增常量 `WEEKLY_PROGRESS_PATH = DATA_DIR / "weekly_progress.json"`。
  2. 新增纯函数 `logical_week_key(now: datetime | None = None, *, reset_hour: int = 4) -> str`：沿用现有 `logical_date_str(now, reset_hour=reset_hour)` 计算逻辑日对应的 ISO 周键（如 `"2027-W01"`，周一 `reset_hour` 准时跨周复位）。
  3. 新增 `WeeklyProgress` 与 `load_weekly_progress` / `mark_weekly_task_done` / `reset_weekly_progress`：在希尔伯特周报酬领满、行令周经验达标或咖啡周清票完成时写入周标记（同时支持用户在界面手动勾选/重置）。

### 6.2 Pipeline 节点条件执行（与 AUTO-MAS / 多定时计划无缝配合）
- **涉及文件**：[src/svhp/pipeline.py](file:///e:/SVHP/src/svhp/pipeline.py)、[src/svhp/gui/pipeline_widget.py](file:///e:/SVHP/src/svhp/gui/pipeline_widget.py)、[tests/test_pipeline.py](file:///e:/SVHP/tests/test_pipeline.py)
- **具体要求**：
  1. `PipelineItem` 新增可选配置 `run_condition`（缺省为 `{"mode": "always"}`，100% 向上兼容旧 `pipelines.json`）：
     - `mode="always"`：每次都执行；
     - `mode="weekdays"` + `weekdays: tuple[str, ...]`（如 `("MON", "SAT")`）：仅在指定逻辑星期执行，其余日子优雅跳过并记清晰日志；
     - `mode="until_weekly_done"` + `weekly_key: str`：若本周该周常尚未标记完成则执行，完成后本周其余日子自动跳过。
  2. 在「任务编排」节点卡片上展示紧凑的条件徽章（如 `仅周一/周六`、`本周未满执行`），并在「今日行程」左栏顶部展示一行紧凑的本周周常完成状态条。

### 6.3 方案脱敏抄作业 & AUTO-MAS 路径自检
- **涉及文件**：[src/svhp/pipeline.py](file:///e:/SVHP/src/svhp/pipeline.py)、[src/svhp/gui/pipeline_widget.py](file:///e:/SVHP/src/svhp/gui/pipeline_widget.py)、[src/svhp/gui/schedule_dialog.py](file:///e:/SVHP/src/svhp/gui/schedule_dialog.py)
- **具体要求**：
  1. **Pipeline 方案脱敏导入/导出**：支持将单套方案导出为紧凑 JSON（或带版本头的分享文本，剥离本地敏感信息），导入时执行严格 Schema 校验并弹窗预览包含节点数与名称，避免冲突覆写。
  2. **AUTO-MAS 路径轻量自检**：在 `ScheduleTaskDialog` 复制 AUTO-MAS 参数区域，检测当前 `APP_ROOT` 若含非 ASCII 字符或空格则展示一行温和提醒（建议纯英文目录），并提供 `latest.log` 绝对路径一键复制按钮。

---

## 7. 分阶段实施排期（供执行窗口逐阶段交付）

严格按依赖顺序分 **4 个阶段** 落地；**每完成一个阶段即跑通受影响离线测试并自查无回归，再进入下一阶段**：

| 阶段 | 范围 | 核心交付物 | 受影响测试重点 |
| :---: | :--- | :--- | :--- |
| **Stage 1** | 模块一（群测收口 + HDR/多屏体检 + 脱敏诊断包） | `diagnostics.py`、`updater.py` 回归测试、`README.md`、GUI 导出按钮 | `test_diagnostics.py`、`test_updater.py`、`test_scheduler.py` |
| **Stage 2** | 模块三 + 四 + 二（多主题引擎 + 天青曜墨/月白素笺 + 强动效 + 窗口空间/抽屉/设置5分组） | `theme.py`、`widgets.py`、`prefs.py`、`window.py`、`log_overlay.py`、`dialogs.py` | `test_gui.py`、`test_log_overlay.py` |
| **Stage 3** | 模块五（低配无损三档性能预设 + OCR 限线程/空闲卸载 + 优先级 + 节拍缩放） | `prefs.py`、`vision.py`、`engine.py`、`config.py`、`window.py`、`remote_view.py` | `test_vision.py`、`test_engine.py`、`test_gui.py`、`test_remote_view.py` |
| **Stage 4** | 模块六（周常进度 + Pipeline 条件执行 + 抄作业导入导出 + AUTO-MAS 路径自检）+ 全量验收 | `progress.py`、`pipeline.py`、`pipeline_widget.py`、`schedule_dialog.py` | `test_progress.py`、`test_pipeline.py`、`test_weekly_schedule.py` + 全量 `pytest` |

---

## 8. 发版前 Go / No-Go 验收清单

- [ ] **离线全量测试**：`uv run --extra gui --extra dev python -X utf8 -m pytest` 全部通过，快测试保持轻量，零真实输入与触网。
- [ ] **隐私与脱敏断言**：`export_diagnostic_bundle()` 产出的 `.zip` 经单测确认不含 `notifier.json`、不含明文 `api_key`/Webhook、不含 Windows 用户名路径、快照左下角 UID 区域全黑遮挡。
- [ ] **三套主题视觉实测**：分别切换 `雾都鎏金`、`天青曜墨`、`月白素笺`（含开关液态玻璃），逐页检查主窗、抽屉、设置 5 标签、弹窗与悬浮日志窗：无文字叠字、无浅底白字不可读、无控件裁切。
- [ ] **动效与折叠实测**：主导航纵向视差/流光切页、城中玩法与设置横向切页、侧边栏 `212px ↔ 68px` 折叠及窗口尺寸持久化重启恢复均丝滑无闪白。
- [ ] **低配模式实测（零功能删减）**：切换至「低配极速」后完整跑通 1 轮日常与 1 项城中玩法，确认动效瞬切、进程优先级自动切 `BELOW_NORMAL`、OCR 线程为 1、空闲超时后成功释放 OCR 内存且再次启动可无缝重载。
- [ ] **升级链路实测**：`v1.0.33 → v1.0.34` 与 `QQ 群抢先测试版 → v1.0.34` 均能正确检出新版并保留全部 `data/` 配置无损迁移。
- [ ] **合规红线复核**：`F8` 急停、登录/验证码/付费入口硬拦截在重构后的 UI 与低配模式下 100% 生效。
