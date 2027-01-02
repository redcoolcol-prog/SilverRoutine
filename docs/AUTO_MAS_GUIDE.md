# SilverRoutine 接入 AUTO-MAS 通用脚本配置指南

本指南帮助多二游玩家通过 [AUTO-MAS](https://github.com/AUTO-MAS-Project/AUTO-MAS) 的 **通用脚本插件**（`auto-mas-plugin-script-general`）将 **SilverRoutine（《白银之城》日常助手）** 纳入统一排队调度，实现“多款游戏一键顺序清日常”，**无需修改 AUTO-MAS 源码**。

---

## 1. 适用范围与前置前提

1. **适用版本**：AUTO-MAS 5.x（已安装通用脚本插件 `auto-mas-plugin-script-general`）+ SilverRoutine（含 `latest.log` 固定日志与 `--close-game-on-error` 支持的版本）。
2. **安装路径建议**：SilverRoutine 安装或解压目录请尽量使用**纯英文路径**（例如 `D:\SilverRoutine`），避免空格或特殊字符引起的外部调度传参问题。
3. **管理员权限（必须）**：由于《白银之城》客户端与官方启动器均需要 UAC 管理员权限，**请务必以管理员身份运行 AUTO-MAS**；否则由 AUTO-MAS 拉起 `SilverRoutine.exe` 时会弹出 UAC 提权确认框，导致无人值守卡住。
4. **桌面环境要求**：SilverRoutine 为纯视觉识别与标准键鼠模拟框架，队列运行期间 Windows 需处于**已登录且未锁屏**的交互式桌面会话，游戏建议保持 **16:9 窗口化或无边框（推荐 `1920×1080`）**。
5. **合规边界说明**：本方案仅支持单账号串联日常与任务编排，**不提供**自动登录、代填账号密码、账号切换、过图形/短信验证码或任何内存/封包注入能力；实机全程保留 **`F8` 急停**。

---

## 2. 开箱即用配置对照表

在 AUTO-MAS 中新建一条「通用脚本」任务，按以下对照表逐项填写（可将示例路径 `D:\SilverRoutine` 替换为你的实际目录）：

| AUTO-MAS 通用脚本配置项 | 推荐填写值 | 说明 |
| :--- | :--- | :--- |
| **脚本程序路径（ExePath）** | `D:\SilverRoutine\SilverRoutine.exe` | 按实际安装/解压路径填写，建议使用纯英文路径 |
| **启动参数（日常一条龙）** | `--run daily --after quit --no-countdown --exit-after --close-game-on-error --delay 0` | 跑完自动关游戏并退出；异常时也自动关游戏交还桌面，不挡下一款游戏 |
| **启动参数（指定编排方案）** | `--pipeline "日常 + 城中玩法" --after quit --no-countdown --exit-after --close-game-on-error --delay 0` | 将 `"日常 + 城中玩法"` 替换为你在软件「任务编排」中自定义的方案名称 |
| **工作目录** | `D:\SilverRoutine` | 与 `SilverRoutine.exe` 同级目录 |
| **日志文件路径（LogPath）** | `D:\SilverRoutine\data\logs\latest.log` | 每次主程序启动自动清空重建，路径固定；历史归档仍保留在 `session_*.log` |
| **日志文件名格式（LogPathFormat）** | **清空留空** | 务必删掉默认的 `%Y-%m-%d` 留空，否则 AUTO-MAS 会按日期拼文件名导致找不到 `latest.log` |
| **日志时间戳格式（LogTimeFormat）** | `%Y-%m-%d %H:%M:%S` | 与 `latest.log` 每行行首时间戳严格一致 |
| **日志时间戳起止位置** | 起始 `1`，结束 `19` | 对应 `YYYY-MM-DD HH:MM:SS`（共 19 字符）；也可点「可视化选择模式」框选行首时间戳 |
| **任务成功日志（关键字模式）** | `[SVHP:SUCCESS]` | 任务全部完成后由主程序写入并立刻落盘（`flush`） |
| **任务失败日志（关键字模式）** | `[SVHP:ERROR]|[SVHP:STOPPED]` | 用英文竖线 `|` 分隔，捕获运行异常、预检中止（`[SVHP:ERROR]`）或手动 `F8` 急停（`[SVHP:STOPPED]`） |
| **配置文件路径 / 更新时机** | `D:\SilverRoutine\data\launcher_prefs.json` · 单文件 · `从不` | 账号配置来源建议选「原生配置（`native`）」，直接使用软件内配置（勿外传含推送密钥的 `data\notifier.json`） |
| **游戏进程名（可选托管）** | `SilverPalaceClient-Win64-Shipping.exe` | 可选配用于异常兜底结束残留游戏进程 |

> **快捷提示**：你也可以在 SilverRoutine 软件内打开 **「设置 → 定时启动与命令行参数」**，在底部的「启动命令预览」卡片直接点击 **「复制 AUTO-MAS 参数」**，自动按当前选中的目标（日常或指定编排方案）生成上述推荐参数。

### 附加参数与退出码速查
- **常用可选参数**：
  - `--resume`：仅针对 `--run daily`，跳过今天已完成的日常步骤（适合重试续跑）。
  - `--no-launch`：不拉起官方启动器，仅接管已打开的游戏窗口。
  - `--minimized`：启动时最小化 SilverRoutine 主窗口。
- **标准退出码约定**：
  - `0`：任务全部成功完成
  - `1`：运行异常或预检失败
  - `2`：`F8` 手动急停（**不会**触发 `--close-game-on-error` 关游戏，方便你保留现场接管）
  - `3`：命令行参数或编排方案名错误
  - `4`：已有另一个 SilverRoutine 自动任务实例运行中（单实例互斥拦截；**不会**清空或覆盖正在运行实例的 `latest.log`）

---

## 3. 常见排障速查

| 现象 | 常见原因 | 处理方式 |
| :--- | :--- | :--- |
| 拉起时弹出 UAC「是否允许此应用对设备进行更改」 | AUTO-MAS 未以管理员身份启动 | 退出 AUTO-MAS，右键以管理员身份运行（或在快捷方式属性中勾选「以管理员身份运行此程序」） |
| AUTO-MAS 提示日志未更新或超时 | `LogPath` 误填成旧的 `session_*.log`，或程序返回退出码 `4` | 确认 `LogPath` 指向 `data\logs\latest.log`；若后台已有未退出的 SilverRoutine 自动任务，请先等待其结束或关闭残留进程 |
| 报错后游戏窗口仍占前台，挡住队列里下一款游戏 | 启动参数未添加 `--close-game-on-error` | 在启动参数中补上 `--close-game-on-error`，并可在 AUTO-MAS 侧可选填游戏进程名 `SilverPalaceClient-Win64-Shipping.exe` 兜底 |
| 锁屏、熄屏或远程桌面断开后识图失败/超时 | 纯视觉抓屏依赖活动的交互式桌面会话 | 关闭自动锁屏/熄屏，保持桌面处于已登录可见状态；队列收尾前请勿对前面的任务勾选熄屏或休眠 |
| 首次启动弹免责声明或收尾卡倒计时 | 启动参数缺少 `--run` / `--pipeline` 或 `--no-countdown` | 使用 `--run daily` 或 `--pipeline "<方案名>"` 会自动跳过启动免责弹窗；收尾请务必附加 `--no-countdown` |
| 想排查具体卡在哪个画面 | 运行异常自动保留脱敏快照 | 前往 `SilverRoutine\.tmp\diagnostics\` 查看最新目录内的 `report.json` 与脱敏 `frame.png`（已自动遮挡左下角 UID），并对照 [错误代码速查手册](ERROR_CODES.md) 排查 |
