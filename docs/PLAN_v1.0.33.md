# SilverRoutine v1.0.33 实施计划：无人值守全闭环升级

> **版本定位**：`v1.0.33`（在已完成 P0 `EXE 命令行启动参数 + 单任务 Windows 定时助手` 的基础上，补齐**远程战报推送**、**周历自动排班**与**多定时计划管理 + 一键试跑**，构成完整的「定时开跑 → 按星期自动选本 → 手机秒收战报 → 自动关游戏/熄屏/休眠」无人值守闭环）。  
> **架构红线**：遵循 [AGENTS.md](../AGENTS.md) —— 零新增第三方重依赖（网络仅用标准库 `urllib.request`，系统计划任务仅用标准 `schtasks.exe`）、零自建服务器（全部由用户本地直连第三方推送）、离线单测绝不触网/不改真实系统计划任务/不发真实键鼠输入。

---

## 0. 现状基线（已完成，直接在其上增量扩展）

- `src/svhp/scheduler.py`：已实现 `LaunchOptions`、`parse_gui_launch_args`、`ScheduleConfig`、Task Scheduler 1.2 XML（强制 `InteractiveToken` + `HighestAvailable`）与 `query/create/delete_windows_task`。
- `scripts/gui_entry.py` & `src/svhp/cli.py`：已支持 `SilverRoutine.exe` 与 `svhp gui` 全部启动参数（`--run` / `--pipeline` / `--resume` / `--no-launch` / `--after` / `--no-countdown` / `--exit-after` / `--minimized` / `--delay`）与规范退出码 `0/1/2/3`，并支持 `svhp run pipeline`。
- `src/svhp/gui/window.py` & `src/svhp/gui/schedule_dialog.py`：已接入无人值守自动启动链路及单任务定时弹窗。
- `tests/test_scheduler.py`：已覆盖现有调度器与 GUI 离线回归测试（41 passed）。

---

## 1. 模块一：远程战报推送（`src/svhp/notifier.py`）

### 1.1 架构与零服务器原则
- **零服务器、零运维、默认关闭**：软件不内置任何开发者服务器；未配置或未启用时**绝不发出任何网络请求**。
- **纯标准库实现**：仅使用 `urllib.request` / `hmac` / `hashlib` / `base64` / `json`，支持注入 `transport` 函数用于离线单元测试（风格对齐 `src/svhp/activities/redvine/ai_advisor.py`）。
- **无 Telegram**：按需求明确**不包含 Telegram**，聚焦国内玩家高可用直连渠道。

### 1.2 首批支持渠道（6 类主流渠道 + 通用 Webhook）
各渠道配置**独立保存**，支持**勾选多个渠道并发推送**：

| 渠道 ID | 名称 | 核心配置字段 | 说明 |
| :--- | :--- | :--- | :--- |
| `serverchan` | Server酱（Turbo / 3） | `sendkey` | 直推微信；自动识别 `sctp*`（Server酱³）与 `SCT*`（Turbo）端点 |
| `pushplus` | PushPlus | `token`, `topic`(可选) | 直推微信，支持群组 `topic` |
| `bark` | Bark（iOS） | `device_key`, `server_url`(默认 `https://api.day.app`) | 支持自定义自建 Bark URL；正常通知用 `level=active`，异常报警自动切 `level=timeSensitive` |
| `feishu` | 飞书自定义机器人 | `webhook_url`, `secret`(可选) | 填写 `secret` 时按官方文档自动生成 `timestamp` + HMAC-SHA256 `sign` |
| `dingtalk` | 钉钉自定义机器人 | `webhook_url`, `secret`(可选) | 填写 `secret` 时按官方文档自动拼接 `timestamp` & URL 编码 HMAC-SHA256 `sign` |
| `wecom` | 企业微信群机器人 | `webhook_url` | Markdown/文本战报推送 |
| `webhook` | 通用自定义 Webhook | `url`, `headers_json`(可选) | 标准 JSON POST，固定字段：`event`, `title`, `body`, `ok`, `level`, `is_test`, `is_dry_run`, `error_code`, `elapsed_s`, `timestamp`, `app_version` |

### 1.3 战报模板、触发时机与时序保障
- **数据模型**：
  - `NotifyMessage(title, body, event, ok=True, level="info", error_code="", elapsed_s=0.0, is_test=False, is_trial=False, image_path: Path | None = None)`
    - 预留 `image_path: Path | None = None` 字段方便后续版本扩展异常截图推送（本版仅保留字段，不上传图片）。
  - **手机通知栏优先标题规范**：
    - 成功：`【SilverRoutine】✅ 日常完成（耗时 4分12秒）`（若为试跑自动加前缀 `[试跑] `）
    - 失败：`【SilverRoutine】❌ 执行异常 [SR-3002]（耗时 1分05秒）`
    - 精力预警：`【SilverRoutine】⚡ 精力约 215/240（约 2h30m 后回满）`
    - 正文包含：执行目标/方案名、耗时、步骤摘要、当前预估精力、错误码与简明建议（仅脱敏文本，绝不含 UID/路径敏感段/密钥）。
- **触发开关与免打扰**：
  - `enabled: bool = False`（总开关）
  - `on_success: bool = True`（任务完成推送）
  - `on_failure: bool = True`（异常停止推送；默认排除 `SR-9001` F8 手动急停）
  - `on_stamina_warn: bool = True`（精力临满预警推送；配合状态去重键 + 冷却防刷屏）
  - `quiet_hours_enabled: bool = False`, `quiet_start: str = "23:00"`, `quiet_end: str = "07:00"`（夜间免打扰时段：支持跨午夜判断，免打扰期间静默精力预警与常规完成通知；可勾选 `quiet_allow_failure: bool = True` 保留异常报警）。
- **与「休眠 / 退出」的强时序衔接**：
  - 在 `LauncherWindow._on_finished` / `_on_auto_activity_done` 中：
    - 常规交互场景（不立即退出/休眠）：后台守护线程异步并发推送，不阻塞 UI。
    - 若即将执行 `close_game_and_app` / `sleep_pc` 或 `--exit-after` 退出：在收尾动作执行**之前**同步等待推送完成，单次请求超时 `3.5s`、失败最多自动短重试 `1` 次，总阻塞硬上限 **`≤ 8s`**；超时或网络失败仅记 `WARNING` 日志，**绝不阻塞收尾与退出**。
- **一键测试推送**：UI 提供「一键测试推送」按钮，向当前所有已勾选渠道发送一条 `[测试]` 战报并逐渠道返回成功/失败原因（自动脱敏）。

### 1.4 持久化与安全脱敏（必改 `backup.py`）
- 配置文件独立存放在 `data/notifier.json`（常量 `NOTIFIER_CONFIG_PATH` 加入 `src/svhp/config.py`）。
- **敏感密钥脱敏**：
  - UI 中所有 `sendkey` / `token` / `secret` / `webhook_url` / `device_key` 输入框默认采用 `QLineEdit.EchoMode.Password`，旁配显示/隐藏切换按钮。
  - 提供 `redact_secret(text)`，所有日志与异常消息严禁输出完整 Token/Key/URL Query。
- **备份安全隔离（`src/svhp/backup.py`）**：
  - `collect_backup_files()` 新增默认排除敏感文件集合 `_SENSITIVE_EXCLUDES = frozenset({"notifier.json"})`（可通过参数控制，默认跳过）；
  - 备份完成后在 `LauncherWindow.prompt_backup_data()` 的结果提示中明确注明：**「为保护隐私，备份默认不包含远程推送密钥（notifier.json）」**。

---

## 2. 模块二：周历自动排班（周一～周日自动映射历练排班预设）

### 2.1 数据模型与跨日分界点
- 在 `src/svhp/tasks/stamina_data.py` 与 `src/svhp/gui/prefs.py` 扩展配置字段（全部带安全默认值，100% 向下兼容旧 `launcher_prefs.json`）：
  - `weekly_schedule_enabled: bool = False`（按星期自动切换排班预设总开关）
  - `weekly_preset_map: dict[str, str]`（键为 `"MON"`..`"SUN"`，值为预设名称；空字符串表示「跟随当前手动排班」）
  - `daily_reset_hour: int = 4`（跨日刷新时刻，允许值 `0` / `4` / `5`，默认 `4` 点）
- 纯函数实现（放 `src/svhp/tasks/stamina_data.py`）：
  - `resolve_logical_weekday(now: datetime | None = None, *, reset_hour: int = 4) -> str`：当 `now.hour < reset_hour` 时按前一天计算星期代码（`"MON"`..`"SUN"`），避免凌晨 1~3 点刷体力误切到下一天。
  - `resolve_weekly_stamina_queue(prefs_or_map, presets, fallback_queue, *, now=None, reset_hour=4, manual_override=False)`：返回 `(effective_queue, applied_preset_name, weekday_code, source_tag)`；当映射预设被删或未配置时，平滑回退 `fallback_queue`，绝不报错。

### 2.2 预设维护与「临时手动覆盖」保护
- **预设改名 / 删除联动**：
  - 删除预设时自动清理 `weekly_preset_map` 中指向该名称的条目；
  - 若扩展或调用预设改名/覆写逻辑，同步更新 `weekly_preset_map` 中的引用，保持映射不失效。
- **「本次临时手动覆盖」机制**：
  - 当开启「按星期自动切换预设」时，窗口维护瞬态标记 `_weekly_manual_override: bool = False`（不写入硬盘）。
  - 若用户在当前会话中手动增删排班副本、修改轮数或手动在下拉框切换其他预设，将 `_weekly_manual_override` 置为 `True`，并在排班区状态条提示：**「今日周历（周X）：预设A · 当前已临时手动覆盖（点此恢复周历）」**；启动任务时尊重本次手动修改，**不被周历强行刷回**。
  - 定时/命令行新进程启动时默认 `_weekly_manual_override = False`，自动生效周历预设。
- **与 Pipeline 联动**：
  - Pipeline 中 `stamina` 节点参数为「跟随今日行程全局排班」时，自动消费周历解析后的排班队列；若该节点配置了独立副本/轮数覆写，则优先使用节点自身覆写。

### 2.3 与 `progress.py` 跨日逻辑的衔接检查
- 当前 `src/svhp/progress.py` 使用自然日 `_today_str() -> date.today().isoformat()`。
- **衔接策略（向后兼容且不错位）**：
  - 在 `progress.py` 新增纯函数 `logical_date_str(now: datetime | None = None, *, reset_hour: int = 0) -> str`；
  - `load_daily_progress` / `record_step_progress` / `reset_daily_progress` 增加可选参数 `reset_hour: int = 0`（默认 `0` 保持所有既有调用与单测 100% 兼容）；
  - `LauncherWindow` 与 `cli.py` 在读写今日进度时统一传入用户的 `daily_reset_hour`（如默认 `4` 点），确保凌晨 2 点断点续跑与周历排班处于同一逻辑日，杜绝跨日错位。

---

## 3. 模块三：多定时计划管理 + 一键试跑 + 单实例互斥

### 3.1 本地多计划持久化（`data/schedules.json`）
- 在 `src/svhp/scheduler.py` 新增多计划数据模型与存储：
  - `ScheduledPlan`（基于现有 `ScheduleConfig` 扩展）：
    - `id: str`（短 UUID，如 `plan_a1b2c3`）
    - `label: str`（人类可读名称，如“工作日极速清体力”、“周末日常+城中玩法”）
    - `task_name: str`（Windows 计划任务名，首个默认兼容 `SilverRoutine_Daily`，新增计划自动生成 `SilverRoutine_<short_id>`）
    - `enabled: bool = True`
    - 完整保留 `mode`, `pipeline_name`, `time_hm`, `frequency`, `weekdays`, `after`, `resume`, `no_launch`, `exit_after`, `no_countdown`, `minimized`, `delay_s`
  - `ScheduleStore`：`load_schedule_store(path)` / `save_schedule_store(store, path)`（路径常量 `SCHEDULES_PATH = DATA_DIR / "schedules.json"`）。
  - **平滑迁移**：首次加载且 `schedules.json` 不存在时，自动生成一个默认计划（`task_name="SilverRoutine_Daily"`），无缝接管旧版用户已写入系统的同名计划任务。
  - 新增 `run_windows_task_now(task_name, *, runner=None)` 封装 `schtasks /Run /TN <task_name>`。

### 3.2 单实例互斥保护（防多计划重叠双开打架）
- 在 `src/svhp/scheduler.py` 新增轻量 Windows 命名互斥锁封装 `SingleInstanceGuard`（标准 `ctypes.windll.kernel32.CreateMutexW` + `GetLastError() == ERROR_ALREADY_EXISTS`，非 Windows 自动降级为 no-op，零外部依赖）：
  - 锁名：`Local\SilverRoutine_AutoRun_Mutex`（或区分自动化运行锁与 GUI 实例锁，避免阻断用户手动查看界面，重点防止**两个命令行定时任务重叠并发抢占游戏窗口与 `data/`**）。
  - `launch_gui()` 在 `opts.is_auto_run` 为真时尝试获取该互斥锁：若检测到已有实例正在运行定时任务，写入日志 `data/logs/` 并直接退出返回新增退出码 `EXIT_ALREADY_RUNNING = 4`（不弹窗、不抢游戏窗口、不破坏正在执行的任务）。
  - 进程正常退出或 `closeEvent` 时自动释放互斥锁。

### 3.3 「多定时计划 & 命令行助手」弹窗升级（`src/svhp/gui/schedule_dialog.py`）
- **布局升级**（保留现有液银古铜 / 液态玻璃风格）：
  - **左侧 / 上部：定时计划列表**：显示全部计划卡片/条目（名称、时间/频率、目标、Windows 实时注册状态与下次运行时间），支持 **新建 / 复制 / 删除 / 一键全部同步至 Windows**。
  - **右侧 / 下部：当前选中计划编辑区 + 命令行实时预览**：自动回显配置并支持保存，展示完整命令行 / 程序路径 / 添加参数一键复制。
  - 保留并强化 **Windows 任务计划程序前提提醒**：未锁屏交互桌面、电源/电池策略与管理员最高权限说明。
- **双模式「一键试跑」**：
  1. **主按钮「立即试跑（当前窗口）」**：
     - 弹窗附轻量选项（默认勾选）：`试跑时忽略自动退出/熄屏/休眠（防误关电脑）`、`试跑通知带 [试跑] 标记（可选跳过远程推送）`；
     - 点击后自动保存计划、关闭弹窗，在当前主窗口内按完整的 `LaunchOptions` 调用 `schedule_cli_auto_run(trial_opts)`，用户可实时在主界面和悬浮窗里看到完整流程、预检、方案切换与战报推送。
  2. **辅助按钮「触发系统任务（schtasks /Run）」**：
     - 仅当当前计划已写入 Windows 任务计划程序时可用；点击前弹出确认提示“将由 Windows 任务计划程序独立拉起，如当前已有任务运行会被单实例锁拦截”，用于最终端到端验收系统计划任务触发链路。

---

## 4. UI 整合规划（克制清晰，不堆砌杂乱入口）

- **「设置」页（`src/svhp/gui/window.py`）**：
  1. **定时启动与命令行参数**卡片：展示已启用的本地计划数量与按钮「管理多定时计划 / 命令行」。
  2. **远程战报推送（Webhook / 手机提醒）**卡片：展示当前已启用渠道摘要（如“已启用：Server酱、飞书”或“未启用”）+「配置远程推送」与「一键测试推送」按钮，点击打开 `NotifierConfigDialog`（新建 `src/svhp/gui/notifier_dialog.py`）。
- **「今日行程」页（`src/svhp/gui/window.py`）**：
  - 在多本排班区域增加「按星期自动切换预设」开关、跨日刷新时刻（默认 `04:00`）与「配置周历映射」入口，并展示当前生效周历与临时手动覆盖状态条。

---

## 5. 分阶段实施顺序与验收清单

### 阶段一：远程战报推送模块与备份隔离
- [ ] 在 `src/svhp/config.py` 新增 `NOTIFIER_CONFIG_PATH`、`SCHEDULES_PATH`。
- [ ] 新建 `src/svhp/notifier.py`：数据模型、配置持久化、6 渠道 + 通用 Webhook 适配器、战报模板格式化、夜间免打扰与精力预警去重、并发推送与超时重试（≤8s）、密钥脱敏工具。
- [ ] 更新 `src/svhp/backup.py`：默认跳过 `notifier.json` 并在界面备份提示中说明。
- [ ] 新建 `src/svhp/gui/notifier_dialog.py` 并挂载至「设置」页；在 `window.py` 接入完成/失败/精力预警推送与收尾前同步等待。
- [ ] 编写 `tests/test_notifier.py`（100% mock `transport`，验证各渠道载荷/加签、脱敏、免打扰、超时重试、并发、备份排除）。

### 阶段二：周历自动排班与跨日衔接
- [ ] 在 `src/svhp/tasks/stamina_data.py` 与 `src/svhp/gui/prefs.py` 新增周历配置字段、逻辑日计算 `resolve_logical_weekday` 与回退解析。
- [ ] 在 `src/svhp/progress.py` 新增 `logical_date_str` 与可选 `reset_hour` 参数，并在 `window.py` / `cli.py` 保持与周历跨日口径一致。
- [ ] 在 `src/svhp/gui/window.py` 实现周历开关、7 天映射弹窗、预设删除/覆盖联动、临时手动覆盖提示条及 Pipeline 联动。
- [ ] 编写 `tests/test_weekly_schedule.py`（覆盖凌晨跨日边界 `03:59` vs `04:00`、缺失预设回退、临时覆盖不被刷回、`progress.py` 跨日衔接）。

### 阶段三：多定时计划、一键试跑与单实例互斥
- [ ] 扩展 `src/svhp/scheduler.py`：`ScheduledPlan` / `ScheduleStore` 持久化、`SilverRoutine_Daily` 平滑接管、`run_windows_task_now`、`SingleInstanceGuard`、`EXIT_ALREADY_RUNNING = 4`、`LaunchOptions` 试跑标记（`is_trial` / `skip_notify`）。
- [ ] 升级 `src/svhp/gui/schedule_dialog.py` 与 `src/svhp/gui/window.py`：多计划列表管理、一键同步、当前窗口一键试跑（默认防误休眠 + `[试跑]` 通知标记）及 `schtasks /Run` 触发入口。
- [ ] 扩充 `tests/test_scheduler.py`（多计划 CRUD 与迁移、单实例互斥 mock、试跑参数防误休眠/跳过推送、GUI 离线构造）。

### 阶段四：全量回归与 `v1.0.33` 发版文档准备
- [ ] 运行受影响测试集及全量快测试 `uv run --extra gui --extra dev python -X utf8 -m pytest`（全绿且保持快测试轻量）。
- [ ] 更新 `README.md` 对应能力说明，准备 `docs/RELEASE_v1.0.33.md` 草稿（版本号升级待人工实机验收后执行，或按用户指令一并提升至 `1.0.33`）。
