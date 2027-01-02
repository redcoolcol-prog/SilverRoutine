# SilverRoutine 接入 AUTO-MAS 实施计划书

> **计划定位**：面向后续**执行窗口**的首要实施蓝图。目标是将 SilverRoutine（代码包名 `svhp`）平稳接入多脚本聚合调度工具 [AUTO-MAS](https://github.com/AUTO-MAS-Project/AUTO-MAS)（`AUTO-MAS-Project/AUTO-MAS`），解决多二游玩家「一键排队清日常」的刚需。  
> **执行原则**：遵循 [AGENTS.md](../AGENTS.md) —— 保持轻量、零新增第三方重依赖、离线测试严禁发真输入与触网、坚守合规硬边界（仅纯视觉识图 + 标准键鼠模拟，**绝不**加入自动登录/代填账密/过验证码/自动切号能力）。

---

## 0. 总体分期策略

AUTO-MAS（5.10+ 插件化架构）支持两种外部脚本接入方式，本计划分两阶段推进：

| 阶段 | 接入方式 | 优先级 | 周期估计 | 核心目标 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1（本计划执行目标）** | **AUTO-MAS 通用脚本插件**（`auto-mas-plugin-script-general`） | **P0（首要立即执行）** | 0.5 ~ 1 天 | 补齐固定路径完整时间戳日志、稳定状态哨兵关键字、异常关闭游戏选项与一键接入文档，实现**零改 AUTO-MAS 源码即可排队联调** |
| **Phase 2（中期预留，暂不执行）** | **AUTO-MAS 独立专项插件**（`auto-mas-plugin-script-silverroutine`） | P2（待观察反馈） | 1 ~ 2 周 | 仅当 Phase 1 稳定运行且社区对“插件市场一键下载 + AUTO-MAS 内嵌配置面板”有明确强需求时启动 |

> **给执行窗口的明确指令**：本次仅落地 **Phase 1**，禁止在当前阶段提前引入 `auto-mas-core` 依赖或新建外部插件工程。

---

## 1. 现状基线盘点（已就绪能力，直接复用）

在动手前，以下能力已在仓库中实现且通过离线回归测试，**保持 100% 向下兼容**：

1. **CLI 无交互运行与退出码约定**（[src/svhp/scheduler.py](file:///e:/SVHP/src/svhp/scheduler.py) & [scripts/gui_entry.py](file:///e:/SVHP/scripts/gui_entry.py)）：
   - 已支持 `SilverRoutine.exe --run daily --after quit --no-countdown --exit-after` 与 `--pipeline "<方案名>"`。
   - 使用 `--run` / `--pipeline` 时默认自动跳过启动免责弹窗（`skip_disclaimer=True`）。
   - 标准退出码：`0=成功`、`1=运行异常`、`2=F8 手动急停`、`3=参数错误`、`4=已有定时任务运行中（单实例互斥拦截）`。
2. **单实例防双开互斥锁**（[src/svhp/scheduler.py](file:///e:/SVHP/src/svhp/scheduler.py) `SingleInstanceGuard`）：
   - `launch_gui()` 在自动运行模式下已做互斥保护，防止队列重复拉起打架。
3. **纯净便携配置目录**（[src/svhp/config.py](file:///e:/SVHP/src/svhp/config.py)）：
   - 所有配置均落在程序同级 `data/` 下（`launcher_prefs.json`、`pipelines.json` 等），无注册表依赖，天然兼容 AUTO-MAS 原生配置备份/还原。
4. **会话日志落盘基础**（[src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py) `SessionLogWriter`）：
   - 已支持脱敏写盘（自动隐藏 UID、Windows 用户名路径）与自动滚动清理旧日志。

---

## 2. Phase 1 核心缺口分析（为什么当前不能直接丝滑接入）

AUTO-MAS 的通用脚本插件核心依赖其 **`log_box` 日志监控管线**（固定或可预测的本地日志文件路径 + 含日期的时间戳格式 + 完成/异常关键字）与**进程/游戏窗口生命周期闭环**。对照当前代码，存在以下 3 个精准缺口：

1. **日志文件名带微秒随机戳，无法配置固定路径**：
   - 现状：`SessionLogWriter._init_file()` 每次启动新建 `data/logs/session_YYYYMMDD_HHMMSS_ffffff.log`（[src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py#L418-L424)）。
   - 问题：AUTO-MAS 的 `LogPath` 无法提前指向包含微秒的动态文件名。
2. **日志行缺少日期部分 + 终结哨兵不够统一**：
   - 现状：`LauncherWindow._append_log()` 仅在行首拼接 `HH:MM:SS`（[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py#L4582-L4584)）；且正常结束、运行异常、预检失败、互斥冲突四条路径的日志文案风格不统一。
   - 问题：AUTO-MAS 解析日志时间戳通常需要完整日期+时间（`%Y-%m-%d %H:%M:%S`），且需要无歧义的**完成关键字**与**异常关键字**来准确触发下一步队列或重试。
3. **异常退出时未关闭游戏窗口，可能阻塞队列中的下一个二游**：
   - 现状：`LauncherWindow._on_finished()` 中 `--after quit` 仅在 `ok=True` 时关闭《白银之城》窗口（[src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py#L4573-L4577)）。
   - 问题：若《白银之城》运行中途报错退出，残留的游戏客户端仍占着前台/显存，可能导致 AUTO-MAS 队列中下一个二游脚本识图失败。

---

## 3. Phase 1 详细实施规格（供执行窗口逐项落盘）

### 模块一：固定路径镜像日志 + 完整日期时间戳（核心必做）

**涉及文件**：
- [src/svhp/config.py](file:///e:/SVHP/src/svhp/config.py)
- [src/svhp/diagnostics.py](file:///e:/SVHP/src/svhp/diagnostics.py)
- [src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)
- [src/svhp/cli.py](file:///e:/SVHP/src/svhp/cli.py)（可选，保证源码 `svhp run` 同样可监控）

**具体要求**：
1. **常量定义**（`src/svhp/config.py`）：
   - 在 `LOGS_DIR = DATA_DIR / "logs"` 下方新增：`LATEST_LOG_PATH = LOGS_DIR / "latest.log"`。
2. **`SessionLogWriter` 镜像能力**（`src/svhp/diagnostics.py`）：
   - 保留现有 `session_YYYYMMDD_HHMMSS_ffffff.log` 历史归档与 `_prune()` 逻辑不变（不删 `latest.log`）。
   - `__init__` 新增可选参数 `mirror_latest: bool = False`（或 `latest_path: Path | None = None`；为兼容既有调用，需谨慎设定默认值或在主窗口显式开启 `mirror_latest=True`）：
     - 当启用镜像时，启动时以 `"w"` 模式（UTF-8）清空并创建 `logs_dir / "latest.log"`，保证每次新任务运行都是干净日志，**杜绝 AUTO-MAS 误读上一次运行的完成关键字**。
     - 每次 `write(line)` 同步写入归档日志与 `latest.log`，并立刻 `flush()`。
     - **关键防踩坑（必须遵守）**：在 `launch_gui()` 处理**单实例互斥拦截（`EXIT_ALREADY_RUNNING = 4`）**时，临时创建的 `SessionLogWriter` **严禁**开启 `mirror_latest`（即不得截断/覆盖正在运行的正式实例的 `latest.log`）！
3. **完整日期时间戳规范**（`SessionLogWriter.write`）：
   - 保持 GUI 界面文本框（`log_brief` / `log_full` / 悬浮窗）仍显示简洁的 `HH:MM:SS`，不增加界面视觉噪音。
   - 在写入磁盘文件（至少 `latest.log`，建议同步统一应用到 `session_*.log` 或封装格式化助手）时，确保每行行首均为标准格式 `YYYY-MM-DD HH:MM:SS `：
     - 若传入行已带 `YYYY-MM-DD HH:MM:SS`，直接保留；
     - 若传入行仅带 `HH:MM:SS `（如 GUI `_append_log` 传入的文本），在行首自动补全当日日期 `YYYY-MM-DD `；
     - 若完全无时间戳，自动补全 `datetime.now().strftime("%Y-%m-%d %H:%M:%S ")`。
   - 依然强制经过 `sanitize_text()` 脱敏（绝不泄露 UID、用户名、推送密钥）。
4. **固化无歧义的状态哨兵关键字**（`src/svhp/gui/window.py`）：
   - 在以下全部退出路径写入统一前缀的明确终结行（供 AUTO-MAS `log_box` 精确匹配，同时保留原有中文可读性）：
     - **正常完成**（`_on_finished`, `ok=True`）：保持并明确输出包含 `[SVHP:SUCCESS]`（或稳定中文哨兵，例如 `=== 行程完成 ... ===` + `[SVHP:DONE]`，建议中英双友好：`=== [SVHP:SUCCESS] 行程完成（用时 ...）：... ===`）。
     - **F8 手动急停**（`_on_finished`, `is_user_stop=True`）：`=== [SVHP:STOPPED] 已停止（用时 ...）：... ===`。
     - **运行异常**（`_on_finished`, `ok=False and not is_user_stop`）：`=== [SVHP:ERROR] 已停止（用时 ...）：... ===`。
     - **预检失败**（`_finish_cli_preflight_error`）：`=== [SVHP:ERROR] 命令行自动启动中止：... ===`。
   - **重要**：检查现有单元测试（如 `tests/test_gui.py` / `tests/test_scheduler.py`）是否断言了旧日志字符串（如 `"行程完成"`、`"已停止"`、`"命令行自动启动中止"`），上述格式保留了全部原有中文短语，确保零破坏既有测试。
5. **退出前确保文件句柄安全 flush 与 close**：
   - 在 `LauncherWindow.closeEvent` / `quit_application` 路径确认调用 `self._session_log.close()`，避免进程退出时最后一行哨兵日志留在缓冲区未落盘。

---

### 模块二：多游戏队列异常防卡前台（`--close-game-on-error`）

**涉及文件**：
- [src/svhp/scheduler.py](file:///e:/SVHP/src/svhp/scheduler.py)
- [src/svhp/gui/window.py](file:///e:/SVHP/src/svhp/gui/window.py)

**具体要求**：
1. **新增可选 CLI 参数**（`src/svhp/scheduler.py`）：
   - `LaunchOptions` 新增字段：`close_game_on_error: bool = False`。
   - `add_gui_launch_arguments()` 注册 `--close-game-on-error`（`action="store_true"`，help 说明：“仅命令行自动运行生效：若任务异常失败（非 F8 手动急停），自动关闭《白银之城》游戏窗口以交还桌面，适合 AUTO-MAS 等多游戏队列调度”）。
   - 同步更新 `CLI_HELP_SUMMARY` 与 `launch_options_from_namespace()`、`build_launch_args()`（若需要）。
2. **异常收尾执行逻辑**（`src/svhp/gui/window.py`）：
   - 在 `schedule_cli_auto_run()` 记录 `self._cli_close_game_on_error = bool(opts.close_game_on_error)`。
   - 在 `_on_finished(ok, msg)` 中：
     - 仅当 `not ok and not is_user_stop and cli_active and cli_close_game_on_error` 时：
       - 先完成脱敏诊断快照与异常战报同步推送（确保排障信息完整）；
       - 再调用现有安全关闭《白银之城》窗口的逻辑（与 `close_game` / `close_game_and_app` 复用同一关闭游戏函数，绝不触发休眠/熄屏！），并写入日志说明“已按 `--close-game-on-error` 关闭游戏窗口以释放前台”；
       - 随后按 `cli_exit_after` 正常退出并返回 `EXIT_ERROR (1)`。
     - **F8 手动急停（`is_user_stop=True`）绝不自动关游戏**，方便用户保留现场接管操作。

---

### 模块三：AUTO-MAS 接入指南与一键复制参数（低侵入、零冗余）

**涉及文件**：
- 新建 `docs/AUTO_MAS_GUIDE.md`
- 更新 [README.md](file:///e:/SVHP/README.md)（在「命令行启动」小节增加一行指向 `docs/AUTO_MAS_GUIDE.md` 的链接，保持简洁）
- 可选增强：[src/svhp/gui/schedule_dialog.py](file:///e:/SVHP/src/svhp/gui/schedule_dialog.py)（仅在命令行预览区增加一个紧凑按钮或下拉预设「AUTO-MAS 通用脚本推荐参数」，不新开独立弹窗）

**`docs/AUTO_MAS_GUIDE.md` 必含内容**：
1. **适用范围与前置前提**：
   - 适用版本：AUTO-MAS 5.x（已安装通用脚本插件 `auto-mas-plugin-script-general`）。
   - 路径要求：SilverRoutine 安装/解压目录建议使用**纯英文路径**（如 `D:\SilverRoutine`）。
   - 权限要求：因《白银之城》客户端带 UAC 管理员权限，**必须以管理员身份运行 AUTO-MAS**（否则拉起 `SilverRoutine.exe` 会弹出 UAC 确认框卡住无人值守）。
   - 合规边界说明：当前仅支持单账号串联日常，不提供自动登录/账号切换/过验证码。
2. **开箱即用配置对照表**（用户照填即可跑通）：

| AUTO-MAS 通用脚本配置项 | 推荐填写值 | 说明 |
| :--- | :--- | :--- |
| **脚本程序路径（ExePath）** | `D:\SilverRoutine\SilverRoutine.exe` | 按实际安装路径填写，避免中文路径 |
| **启动参数（日常一条龙）** | `--run daily --after quit --no-countdown --exit-after --close-game-on-error --delay 0` | 跑完自动关游戏并退出；异常时也关游戏不挡队列 |
| **启动参数（指定编排方案）** | `--pipeline "日常 + 城中玩法" --after quit --no-countdown --exit-after --close-game-on-error --delay 0` | 可替换为软件内自定义方案名 |
| **工作目录** | `D:\SilverRoutine` | 与 `SilverRoutine.exe` 同级目录 |
| **日志文件路径（LogPath）** | `D:\SilverRoutine\data\logs\latest.log` | 每次启动自动重置，固定路径 |
| **日志时间格式** | `%Y-%m-%d %H:%M:%S` | 与 `latest.log` 行首时间戳严格一致 |
| **成功/完成关键字** | `[SVHP:SUCCESS]` | 任务全部完成后由主程序写入并 flush |
| **异常/失败关键字** | `[SVHP:ERROR]`、`[SVHP:STOPPED]` | 捕获运行异常、预检中止或手动 F8 急停 |
| **原生配置路径（可选）** | `D:\SilverRoutine\data\launcher_prefs.json` | 如需多套排班预设切换可托管 `data\`（注意勿同步敏感 `notifier.json`） |
| **游戏进程名（可选托管）** | `SilverPalaceClient-Win64-Shipping.exe` | 可选配用于兜底结束进程 |

3. **常见排障速查**：
   - 弹出 UAC 权限确认框 → AUTO-MAS 未以管理员启动。
   - 日志未更新 / 判定超时 → 检查路径是否指向 `data\logs\latest.log` 而非旧 `session_*.log`，或退出码 `4` 表示前一个 SilverRoutine 任务仍在运行。
   - 锁屏/熄屏后识图失败 → 纯视觉自动化依赖已登录且未锁屏的交互式桌面会话。

---

### 模块四：离线单元测试与验收标准

**测试文件扩展**（全部保持离线、无真输入、无网络、总耗时 `< 2s`）：
1. [tests/test_diagnostics.py](file:///e:/SVHP/tests/test_diagnostics.py)：
   - `SessionLogWriter(..., mirror_latest=True)`：
     - 验证创建 `session_*.log` 的同时创建 `latest.log`；
     - 验证再次实例化时 `latest.log` 被清空重建（无旧日志残留），且旧 `session_*.log` 仍按 `keep_last` 保留不被误删；
     - 验证写入的每行均以 `YYYY-MM-DD HH:MM:SS ` 开头（覆盖输入已有日期、仅含 `HH:MM:SS`、无时间戳三种情况），且 UID 与 Windows 用户名路径均被脱敏；
     - 验证 `mirror_latest=False` 时**完全不触碰**已有 `latest.log` 内容（模拟互斥拦截保护）。
2. [tests/test_scheduler.py](file:///e:/SVHP/tests/test_scheduler.py)：
   - 验证 `--close-game-on-error` 在 `parse_gui_launch_args` 与 `svhp gui` 子命令中的解析、默认值 `False` 及与 `--run`/`--pipeline` 组合。
3. [tests/test_gui.py](file:///e:/SVHP/tests/test_gui.py)：
   - 验证 `_on_finished(True, ...)` 写入 `[SVHP:SUCCESS]`；
   - 验证 `_on_finished(False, ...)`（普通异常）写入 `[SVHP:ERROR]`，且在 `cli_close_game_on_error=True` 时触发关游戏回调（mock），而在 `is_user_stop=True` 时写入 `[SVHP:STOPPED]` 且**不**触发关游戏；
   - 验证 `_finish_cli_preflight_error(...)` 写入 `[SVHP:ERROR]` 并设置正确退出码。

**执行窗口必跑验收命令**：
```powershell
uv run --extra gui --extra dev python -X utf8 -m pytest tests/test_diagnostics.py tests/test_scheduler.py tests/test_gui.py
uv run --extra gui --extra dev python -X utf8 -m pytest
```

**人工实机联调验收清单（开发完成后在安装有 AUTO-MAS 的机器上验证）**：
- [ ] 以管理员运行 AUTO-MAS，按 `docs/AUTO_MAS_GUIDE.md` 新建通用脚本任务。
- [ ] 启动队列：AUTO-MAS 正常拉起 `SilverRoutine.exe`（无 UAC 弹窗、无免责弹窗），实时读取 `data\logs\latest.log`。
- [ ] 正常完成场景：SilverRoutine 跑完日常 → 写入 `[SVHP:SUCCESS]` → 关闭《白银之城》→ 自身以退出码 `0` 退出 → AUTO-MAS 正确识别完成并自动切换队列中下一个二游。
- [ ] 模拟异常场景（如故意未配启动器路径或断网报错）：SilverRoutine 写入 `[SVHP:ERROR]` → 按 `--close-game-on-error` 关闭游戏窗口 → 以退出码 `1` 退出 → AUTO-MAS 正确捕获异常关键字并按策略重试或跳过。
- [ ] 模拟重复触发场景：手动打开一个自动运行实例时再触发一次 → 第二实例以退出码 `4` 退出，且正在运行实例的 `latest.log` 未被清空或破坏。

---

## 4. Phase 2 中期预留：AUTO-MAS 独立专项插件（供后续规划，本次不实施）

当满足以下前置条件时，可启动第二阶段：
1. Phase 1 经群友在 AUTO-MAS 中连续实机稳定运行 ≥ 2 周，无明显调度/权限/日志兼容性问题；
2. 明确收到社区对「在 AUTO-MAS 插件市场一键安装/更新 SilverRoutine」或「在 AUTO-MAS 前端内配置周历/编排方案」的持续诉求。

**Phase 2 技术轮廓（参考 AUTO-MAS 5.10+ 插件规范）**：
- 新建独立插件仓库（例如 `auto-mas-plugin-script-silverroutine`），不侵入 `AUTO-MAS-Project/AUTO-MAS` 主仓库。
- 声明兼容 `auto-mas-core` 版本范围，继承 `ScriptAdapterPlugin`，实现：
  - `plugin.py`（插件元数据与生命周期注册）；
  - `config.py`（映射 SilverRoutine `data/launcher_prefs.json` / `pipelines.json` 核心字段）；
  - `manager.py` / `account_run.py`（复用 Phase 1 确定的 CLI 参数、`latest.log` 与 `[SVHP:*]` 哨兵协议）；
  - 可选对接 SilverRoutine 现有 GitHub Release / `update-manifest.json` 校验更新机制。
- **不变红线**：即便做成专项插件，仍严格不实现自动填账号密码、切号登录或验证码绕过。

---

## 5. 执行窗口分步任务清单（Checklist）

> 执行窗口按以下 5 步依次推进，每步完成后跑受影响的单测，全部绿灯后再进入下一步：

- [ ] **Step 1**：在 `src/svhp/config.py` 增加 `LATEST_LOG_PATH`，在 `src/svhp/diagnostics.py` 为 `SessionLogWriter` 实现 `mirror_latest` 与统一 `YYYY-MM-DD HH:MM:SS` 时间戳格式化（含脱敏与互斥不覆盖保护），补充 `tests/test_diagnostics.py` 并通过测试。
- [ ] **Step 2**：在 `src/svhp/scheduler.py` 新增 `--close-game-on-error` 参数与 `LaunchOptions.close_game_on_error`，同步更新帮助文案与 `tests/test_scheduler.py` 并通过测试。
- [ ] **Step 3**：在 `src/svhp/gui/window.py` 接入 `mirror_latest=True`（主窗口）与 `mirror_latest=False`（互斥拦截）、固化 `[SVHP:SUCCESS]` / `[SVHP:ERROR]` / `[SVHP:STOPPED]` 哨兵日志、实现异常关闭游戏逻辑与退出前 `flush/close`，补充 `tests/test_gui.py` 并通过测试。
- [ ] **Step 4**：编写 `docs/AUTO_MAS_GUIDE.md`（配置对照表 + 排障说明），在 `README.md` 增加极简引导链接（并视情况在 `schedule_dialog.py` 补一键复制 AUTO-MAS 参数按钮）。
- [ ] **Step 5**：运行全量离线快测试 `uv run --extra gui --extra dev python -X utf8 -m pytest` 确认全绿，整理改动摘要交付人工在真实 AUTO-MAS 环境中完成实机联调验收。
