# SilverRoutine（白银之城 · 纯视觉日常与城中玩法助手）

[![CI](https://github.com/redcoolcol-prog/SilverRoutine/actions/workflows/ci.yml/badge.svg)](https://github.com/redcoolcol-prog/SilverRoutine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/redcoolcol-prog/SilverRoutine?label=Release)](https://github.com/redcoolcol-prog/SilverRoutine/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **开源免费 · 纯视觉识别与标准键鼠模拟 · 全程 `F8` 秒停 · MIT 协议**  
> **官方网站（中文介绍与直链下载）**：<https://silverroutine.pages.dev>

SilverRoutine（代码包名 `svhp`）是一款面向《白银之城》的轻量级纯视觉桌面辅助工具，基于 Python 3.12 + PySide6 构建。软件仅读取游戏窗口客户区画面并模拟常规键鼠输入，不读写内存、不注入进程、不修改网络封包、不绕过反作弊机制。

### 界面预览

| 今日行程 · 日常一条龙 | 城中玩法 · 独立副驾与脚本 |
| :---: | :---: |
| ![今日行程](docs/screenshots/preview-itinerary.png) | ![城中玩法](docs/screenshots/preview-activities.png) |
| **红藤秘弈 · 侦探参谋台** | **咖啡工坊 · 自动刷星与连刷** |
| ![红藤秘弈](docs/screenshots/preview-crimson-gambit.png) | ![咖啡工坊](docs/screenshots/preview-coffee-workshop.png) |

---

## 核心能力

### 1. 四步日常一条龙（今日行程）与自由任务编排（Pipeline）
- **历练清体力**：覆盖全部 5 大分类 25 副本，支持单目标连刷、多副本排班配额、**多套命名排班预设**与**外部副本表热覆盖**（`data/stamina_targets.json`）；支持深夜 `0:00` 自动调时、通用按阶选关与多种战斗策略。
- **城市地产收益**：自动巡检并领取地产产出、一键续派协助及沙龙巡检。
- **侦探行令**：自动领取行令纪事经验并补领升级奖励。
- **城中漫游**：自动完成待办事项奖励领取与活跃度礼盒收尾。
- **全新「任务编排（Pipeline）」**：支持自由组合、拖拽排序、重复添加并一键串联「日常事务 + 城中玩法」多套工作流方案。
- **省心与观测体验**：支持**未开游戏自动拉起官方启动器**、**一键规范 16:9 游戏窗口**、**异常断点续跑与单步安全重试**、**防截屏透明悬浮日志窗（对截屏/OCR 隐身且真鼠标穿透）**、**完成后可选关闭游戏 / 退出软件 / 熄屏 / 休眠（含 30 秒防误触倒计时）**、**精力溢出提醒与 7 天行动柱状图**、**一键备份/还原 `data/`** 以及**脱敏异常诊断快照**（自动遮挡左下角 UID）。

### 2. 「城中玩法」独立插槽
- **希尔伯特旅馆**：新增肉鸽自动爬塔（1/12→12/12 完整通关）与第 1 关退本速刷，涵盖房间战斗、三选一催化剂选卡与重塑、商店选购、随机事件抉择、金色传送门导航及大厅「每周报酬 / 积分兑换」红点领奖（默认跳过耗精力激励宝箱，绝不点击会员特权）。
- **地图雷达探索**：纯只读桌面悬浮小雷达与交互式全城大地图，支持实时定位、宝箱/点位追踪、**连贯清图自动锁定下一点**、**悬浮窗跟随游戏窗口吸附**、**`Alt+PgUp/PgDn` 室内快捷键切层**、批量标记与整批撤销（需用户自行下载外部离线地图包绑定目录）。
- **红藤秘弈**：独立自动对弈与纯只读算牌浮窗，与日常任务共享互斥调度、窗口唤醒与 `F8` 急停保护。
- **咖啡工坊**：纯像素识别与 QTE 闭环控条辅助，支持自动经营、日常推星与峰值连刷。

### 3. 克制的 0 元更新提醒与一键校验更新
- 启动后后台延迟只读查询 GitHub 最新 Release（仅发送标准 `User-Agent`，不上传任何设备或用户信息），优先走 GitHub Releases API 并在限流时自动回退至网页跳转与静态只读镜像解析。
- 发现新版本时仅在窗口顶部展示温和的提示条，**绝不弹窗打扰、绝不静默下载或后台替换**；用户主动点击 **「立即更新」** 后可在软件内查看更新说明、支持多源加速切源与 `HTTP Range` 断点续传、强制核对官方 `SHA256SUMS.txt`（并支持可选 Ed25519 公钥离线验签）及自动备份 `data\` 配置：
  - 底层运行时未变时，自动优先走 **< 1 MB 纯代码轻量补丁包**实现秒级热更重启（损坏自动回滚内置代码）；
  - 运行时变更时，自动回退按当前形态（安装版静默覆盖 / 便携版原子替换与失败自动回滚）原地升级重启；也可在「侦探守则 → 版本更新」填写自定义 HTTPS 加速前缀或随时跳转 GitHub Release 手动下载。

---

## 下载与使用

前往官网或 GitHub 官方发布页下载最新版本：
- **官方网站**：<https://silverroutine.pages.dev>
- **GitHub Releases**：<https://github.com/redcoolcol-prog/SilverRoutine/releases>

### 发行包选择
| 产物文件 | 适用场景 | 数据存储位置 |
|---|---|---|
| `SilverRoutine-Setup-<版本>.exe` | **Windows 安装向导（推荐）**：一键安装（默认 `D:\SilverRoutine`），自动创建桌面与开始菜单快捷方式，自带卸载程序 | 安装目录同级 `data\` |
| `SilverRoutine-Portable-<版本>.zip` | **绿色免安装便携包**：解压到任意非系统受保护目录后双击 `SilverRoutine.exe` 即用（升级时请保留原有 `data\` 目录） | 解压目录同级 `data\` |
| `SHA256SUMS.txt` | 官方校验文件：可在 PowerShell 中运行 `Get-FileHash <文件名> -Algorithm SHA256` 核对完整性 | — |

### 首次运行须知
1. **Windows SmartScreen 提示**：开源版 EXE 未购买商业代码签名证书，首次双击可能弹出「Windows 已保护你的电脑」提示，点击 **「更多信息」 → 「仍要运行」** 即可放行（建议下载后先核对 `SHA256SUMS.txt`）。
2. **管理员权限**：《白银之城》官方启动器与客户端以管理员权限运行，本程序与安装向导均已配置自动 UAC 提权，避免模拟输入被 Windows UIPI 拦截。
3. **分辨率建议**：推荐游戏客户端保持 **16:9 比例**（最佳为 **`1920×1080` 窗口化或无边框**），自动运行期间请勿手动最小化游戏窗口。
4. **随时急停**：运行中任意时刻按下 **`F8`** 即可立即中止所有键鼠模拟操作。

---

## 离线地图包分离指引（第三方独立声明）

为了保持仓库纯粹与严格尊重原作者权益，**本仓库与所有发行包均不包含、不打包、不分发任何第三方地图底图、点位坐标或游戏截图素材**。地图雷达仅作为通用的本机离线目录只读查看器运行。

- **独立性声明**：社区开源离线地图项目（如 <https://github.com/Mercynuonuo/gucia-library-map>）为完全独立的第三方作品，**与 SilverRoutine 不存在任何合作、隶属、官方适配或额外数据授权关系**。
- 如需使用「城中玩法 → 地图雷达探索」，请在严格遵守原项目代码与地图数据各自许可范围的前提下，由用户自行准备本机离线目录，并在软件内 **「城中玩法 → 地图雷达探索」** 绑定本地路径。

---

## 源码运行与测试

开发环境要求 **Python 3.12** 与 [uv](https://docs.astral.sh/uv/)：

```powershell
# 1. 同步依赖（含 GUI 与开发测试组件）
uv sync --extra gui --extra wgc --extra dev

# 2. 环境自检与列出任务
uv run python -X utf8 -m svhp doctor
uv run python -X utf8 -m svhp list

# 3. 启动图形界面（建议以管理员身份运行的终端中执行）
uv run --extra gui python -X utf8 -m svhp gui

# 4. 命令行直接执行日常一条龙
uv run python -X utf8 -m svhp run daily

# 5. 运行全量离线快测试（严禁发真输入、不访问真实网络）
uv run --extra gui --extra dev python -X utf8 -m pytest
```

---

## 问题反馈与版本规划

- **遇到识别异常或报错？** 可先在软件 **「行动卷宗 → 一键环境体检」** 自检，并对照 [错误代码速查手册（`SR-xxxx`）](docs/ERROR_CODES.md) 快速排查；若仍需协助，请点击 **「行动卷宗 → 复制诊断信息」** 并前往 [GitHub Issues](https://github.com/redcoolcol-prog/SilverRoutine/issues/new/choose) 提交反馈。运行异常时软件会自动在 `.tmp/diagnostics/` 生成**已遮挡左下角 UID 的脱敏快照**（`frame.png` + `report.json`），附带上传可极大加快排查。
- **后续演进方向**：
  - `v1.0.x`：自动化 CI 测试与云端构建发版、收集真实机型/分辨率反馈与快速热修复。
  - `v1.1.0`：跨屏幕比例（16:10 / 21:9）与不同画质/缩放环境适配加固、版本更新副本配置解耦、日常完成通知与省心收尾选项。
  - `v1.2+`：紧跟游戏新版本高频重复玩法按需扩展 `activities/` 独立插槽。

---

## 合规红线与 MIT 开源免责声明

1. **严格技术边界**：仅读取屏幕像素并执行标准 Win32 键鼠模拟；禁止且不包含任何内存读写、DLL 注入、封包篡改、反作弊绕过能力。
2. **资金与账号保护**：遇到账号登录、短信/图形验证码界面自动停止，绝不代填；硬拦截「购买 / 充值 / 解锁 / 晶体 / 稳定剂」及买票 `+` 号等任何潜在消费入口。
3. **F8 全局急停**：实机执行期间全程监听 `F8` 硬件热键，一按即停。
4. **开源免费 · 风险自担**：本项目基于 [MIT License](LICENSE) 开源发布，与《白银之城》游戏官方无任何隶属、合作或授权关系，严禁任何形式的倒卖、付费打包或有偿代挂。游戏官方公平运营协议通常禁止第三方自动化工具，本项目按「现状（AS-IS）」提供，不承诺账号安全，因使用本软件产生的一切风险与后果均由使用者自行承担。
