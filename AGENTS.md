# AGENTS.md — SVHP 协作者极简指南

## 项目定位
《白银之城》轻量纯视觉自动化（一条龙）框架，基于 Python 3.12。旧版重型工作台已归档至分支 `archive/legacy-v0-workbench`（tag `legacy-v0`）。

## 硬边界
1. **仅读取屏幕像素 + 标准键鼠模拟**。禁止：内存读写、DLL 注入、封包修改、反作弊绕过、自动登录/验证码/充值支付。
2. **离线回放与单元测试严禁发真输入**（`--image` 及 `pytest` 统一使用 `DryRunInput`）；实机运行全程支持 `F8` 急停，不承诺账号安全。
3. **不复制 GPL / 无许可证项目代码或游戏素材**；不提交含 UID/昵称的真实游戏截图。
4. 所有用户可见文本与注释使用简体中文。

## 工程原则（保持轻量）
- **不要过度工程化**：新增日常任务只需在 `src/svhp/tasks/` 编写简洁的 Python 模块并注册，不要堆砌冗长流程文档或 ADR。
- 识别一律基于 `1920×1080` 标准客户区画布（`svhp.coords`），禁止在业务代码里硬编码带标题栏的窗口分辨率。
- 快测试默认 < 2 秒（`pytest` 默认跳过 `@pytest.mark.slow`）；重依赖（RapidOCR、WGC）保持懒加载。
- 改完代码只跑受影响的测试；不要为了小改动反复重写文档或强制派发多轮复核。

## 常用命令
```powershell
uv run python -X utf8 -m svhp doctor
uv run python -X utf8 -m svhp list
uv run python -X utf8 -m svhp gui                        # 图形启动器（管理员运行可自动拉起游戏）
uv run python -X utf8 -m svhp run daily                  # 直接执行日常一条龙（自动拉起启动器）
uv run python -X utf8 -m pytest                          # 快测试
```
