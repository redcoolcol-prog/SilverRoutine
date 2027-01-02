; SilverRoutine Windows 安装向导脚本（Inno Setup 6，UTF-8 with BOM）
; 内置全部 Python 3.12 运行时与依赖，用户无需单独安装 Python；
; 默认优先安装至 D:\SilverRoutine（无 D 盘时自动回退 E 盘或 Program Files）；
; 提供可选「离线地图包 GitHub 下载」向导页与完成页入口，不内置第三方地图资源。

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef AppFileVersion
  #define AppFileVersion AppVersion + ".0"
#endif

#define AppName "SilverRoutine"
#define AppDisplayName "SilverRoutine · 白银之城日常行令"
#define AppPublisher "SilverRoutine Open Source"
#define AppExeName "SilverRoutine.exe"
#define OfflineMapUrl "https://github.com/Mercynuonuo/gucia-library-map"

[Setup]
AppId={{8D6B4F1C-5E7A-4A2E-9F1B-3C8E2D7A1001}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#OfflineMapUrl}
DefaultDirName={code:GetDefaultInstallDir}
DefaultGroupName={#AppName}
AllowNoIcons=yes
DisableProgramGroupPage=yes
PrivilegesRequired=admin
OutputDir=..\dist
OutputBaseFilename=SilverRoutine-Setup-{#AppVersion}
SetupIconFile=..\assets\icon\silver_routine.ico
WizardImageFile=..\assets\icon\installer_wizard.bmp
WizardSmallImageFile=..\assets\icon\installer_small.bmp
WizardImageStretch=yes
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppDisplayName} {#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern dark polar includetitlebar
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
VersionInfoVersion={#AppFileVersion}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppFileVersion}
VersionInfoDescription=SilverRoutine 安装程序（内置 Python 运行时，免配置开箱即用）

[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupWindowTitle=安装 - %1
ExitSetupTitle=退出安装
ExitSetupMessage=安装尚未完成。如果现在退出，程序将不会被安装。%n%n您可以稍后再次运行安装程序以完成安装。%n%n确定要退出安装向导吗？
AboutSetupMenuItem=关于安装程序(&A)...
AboutSetupTitle=关于安装程序
ClickNext=点击「下一步」继续，或点击「取消」退出安装。
WelcomeLabel1=欢迎使用 [name] 安装向导
WelcomeLabel2=本程序将在您的电脑上安装 [name/ver]。%n%n• 已内置全部 Python 运行时与视觉识别组件，无需您额外下载或安装 Python。%n• 纯视觉辅助、开源免费、全程支持 F8 全局急停。%n• 点击「下一步」继续，或点击「取消」退出安装。
WizardSelectDir=选择安装位置
SelectDirDesc=您希望将 [name] 安装在何处？
SelectDirLabel3=安装程序将把 [name] 安装到以下文件夹中（配置文件与日志将保存在同级 data 文件夹内）。
SelectDirBrowseLabel=点击「下一步」继续；如需更换磁盘或文件夹，请点击「浏览」。
DiskSpaceGBLabel=至少需要 [gb] GB 可用磁盘空间。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁盘空间。
InvalidPath=请输入包含盘符的完整路径，例如：%n%nD:\SilverRoutine
InvalidDrive=您选择的驱动器或网络路径不存在或无法访问，请选择其他路径。
DiskSpaceWarningTitle=磁盘空间不足
DiskSpaceWarning=安装至少需要 %1 KB 可用空间，但所选磁盘当前仅剩余 %2 KB。%n%n仍要继续安装吗？
DirNameTooLong=文件夹名称或路径过长。
InvalidDirName=文件夹名称无效。
BadDirName32=文件夹名称不能包含以下字符：%n%n%1
DirExistsTitle=文件夹已存在
DirExists=文件夹：%n%n%1%n%n已经存在。是否仍要安装到此文件夹中（现有用户配置将被保留）？
DirDoesntExistTitle=文件夹不存在
DirDoesntExist=文件夹：%n%n%1%n%n不存在。是否立即创建该文件夹？
BrowseDialogTitle=选择安装文件夹
BrowseDialogLabel=请在下方列表中选择一个文件夹，然后点击「确定」。
NewFolderName=新建文件夹
WizardSelectTasks=选择附加任务
SelectTasksDesc=您希望安装程序执行哪些附加任务？
SelectTasksLabel2=选择安装 [name] 时要执行的附加任务，然后点击「下一步」。
WizardReady=准备安装
ReadyLabel1=安装程序现已准备就绪，即将开始安装 [name]。
ReadyLabel2a=点击「安装」开始部署文件，或点击「上一步」修改配置。
ReadyLabel2b=点击「安装」开始部署文件。
ReadyMemoDir=目标安装位置：
ReadyMemoTasks=附加任务：
WizardPreparing=准备安装
PreparingDesc=正在准备将 [name] 安装到您的电脑...
ApplicationsFound=检测到以下程序正在占用需要更新的文件，建议允许安装程序自动关闭它们。
ApplicationsFound2=检测到以下程序正在占用需要更新的文件，建议允许安装程序自动关闭它们并在安装后重新启动。
CloseApplications=自动关闭相关程序(&A)
DontCloseApplications=不关闭相关程序(&D)
WizardInstalling=正在安装
InstallingLabel=正在解压并部署 [name] 与内置运行时，请稍候...
StatusClosingApplications=正在关闭占用中的程序...
StatusCreateDirs=正在创建安装目录...
StatusExtractFiles=正在解压程序与内置 Python 运行时...
StatusCreateIcons=正在创建快捷方式...
StatusCreateRegistryEntries=正在写入注册表信息...
StatusSavingUninstall=正在保存卸载信息...
StatusRunProgram=正在完成最后步骤...
StatusRestartingApplications=正在重新启动程序...
StatusRollback=正在回滚更改...
FinishedHeadingLabel=[name] 安装完成
FinishedLabelNoIcons=安装程序已在您的电脑上完成 [name] 的安装。
FinishedLabel=安装程序已在您的电脑上完成 [name] 的安装。您可以直接勾选下方选项立即启动程序，或按需打开离线地图包 GitHub 页面。
ClickFinish=点击「完成」退出安装向导。
ButtonNext=下一步(&N) >
ButtonBack=< 上一步(&B)
ButtonCancel=取消
ButtonInstall=安装(&I)
ButtonFinish=完成(&F)
ButtonOK=确定
ButtonYes=是(&Y)
ButtonYesToAll=全部为是(&A)
ButtonNo=否(&N)
ButtonNoToAll=全部为否(&O)
ButtonBrowse=浏览(&R)...
ButtonWizardBrowse=浏览(&R)...
ButtonNewFolder=新建文件夹(&M)
WizardUninstalling=正在卸载
UninstallStatusLabel=正在从您的电脑中移除 %1，请稍候...
StatusUninstalling=正在卸载 %1...
ConfirmUninstall=确定要彻底卸载 %1 及其内置运行组件吗？
OnlyAdminCanUninstall=需要管理员权限才能卸载此程序。
UninstalledAll=%1 已成功从您的电脑中移除。
UninstalledMost=%1 卸载完成。%n%n部分用户配置（data 文件夹）已被保留，如不再需要可手动删除。
RunEntryExec=运行 %1
RunEntryShellExec=打开 %1

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式（推荐）"; GroupDescription: "快捷方式："

[Dirs]
Name: "{app}\data"; Permissions: users-modify

[Files]
; 显式仅打包纯净可执行文件与 _internal 运行时，硬排除任何运行期 data / .tmp / 调试截图
Source: "..\dist\SilverRoutine\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\SilverRoutine\_internal\*"; DestDir: "{app}\_internal"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "data\*,*.tmp,*.png,*.jpg,*.jpeg"

[Icons]
Name: "{autoprograms}\{#AppName}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autoprograms}\{#AppName}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
; SilverRoutine.exe 内嵌 UAC requireAdministrator，使用 shellexec 拉起确保兼容
Filename: "{app}\{#AppExeName}"; Description: "立即启动 {#AppName}"; Flags: nowait postinstall skipifsilent shellexec
; 软件内静默覆盖更新（携带 /SVHPAUTOUPDATE 参数）完成后自动拉起新版主程序
Filename: "{app}\{#AppExeName}"; Flags: nowait postinstall shellexec; Check: ShouldAutoRestartAfterSilentUpdate
Filename: "{#OfflineMapUrl}"; Description: "前往 GitHub 下载离线地图包（如前面尚未下载）"; Flags: nowait postinstall skipifsilent unchecked shellexec

[Code]
var
  MapPage: TWizardPage;
  MapStatusLabel: TNewStaticText;

function GetDefaultInstallDir(Param: String): String;
begin
  if DirExists('D:\') then
    Result := 'D:\{#AppName}'
  else if DirExists('E:\') then
    Result := 'E:\{#AppName}'
  else
    Result := ExpandConstant('{autopf}\{#AppName}');
end;

function ShouldAutoRestartAfterSilentUpdate(): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    if CompareText(ParamStr(I), '/SVHPAUTOUPDATE') = 0 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

procedure OpenOfflineMapGitHub(Sender: TObject);
var
  ErrCode: Integer;
begin
  if ShellExec('open', '{#OfflineMapUrl}', '', '', SW_SHOWNORMAL, ewNoWait, ErrCode) then
  begin
    MapStatusLabel.Caption := '已为您在默认浏览器打开 GitHub 离线地图页面。下载解压后，在软件「地图雷达」中选择该目录即可；现在可直接点击「下一步」继续安装。';
    MapStatusLabel.Font.Color := $009AC25E;
  end
  else
  begin
    MapStatusLabel.Caption := '未能自动调起浏览器，请手动复制访问：{#OfflineMapUrl}';
    MapStatusLabel.Font.Color := $006A7AF0;
  end;
end;

procedure InitializeWizard();
var
  IntroLabel: TNewStaticText;
  BtnOpenGitHub: TNewButton;
  UrlLabel: TNewStaticText;
  TipLabel: TNewStaticText;
begin
  MapPage := CreateCustomPage(
    wpSelectTasks,
    '可选：外部离线地图包（用于地图雷达探索）',
    'SilverRoutine 不内置第三方地图资源，如需使用「地图雷达」可在此前往 GitHub 自行下载。'
  );

  IntroLabel := TNewStaticText.Create(MapPage);
  IntroLabel.Parent := MapPage.Surface;
  IntroLabel.Left := 0;
  IntroLabel.Top := ScaleY(4);
  IntroLabel.Width := MapPage.SurfaceWidth;
  IntroLabel.AutoSize := False;
  IntroLabel.Height := ScaleY(68);
  IntroLabel.WordWrap := True;
  IntroLabel.Caption :=
    '「地图雷达探索」为可选纯只读辅助功能。如需在游戏内开启悬浮雷达与全城宝箱大地图，' +
    '请点击下方按钮前往开源仓库自行下载离线地图包并解压至任意目录，安装完成后在软件内点击「选择地图目录」绑定即可。';

  BtnOpenGitHub := TNewButton.Create(MapPage);
  BtnOpenGitHub.Parent := MapPage.Surface;
  BtnOpenGitHub.Left := 0;
  BtnOpenGitHub.Top := IntroLabel.Top + IntroLabel.Height + ScaleY(8);
  BtnOpenGitHub.Width := ScaleX(260);
  BtnOpenGitHub.Height := ScaleY(34);
  BtnOpenGitHub.Caption := '前往 GitHub 下载离线地图包';
  BtnOpenGitHub.OnClick := @OpenOfflineMapGitHub;

  UrlLabel := TNewStaticText.Create(MapPage);
  UrlLabel.Parent := MapPage.Surface;
  UrlLabel.Left := 0;
  UrlLabel.Top := BtnOpenGitHub.Top + BtnOpenGitHub.Height + ScaleY(10);
  UrlLabel.Width := MapPage.SurfaceWidth;
  UrlLabel.Cursor := crHand;
  UrlLabel.Font.Style := [fsUnderline];
  UrlLabel.Font.Color := $00A2DCF0;
  UrlLabel.Caption := '仓库地址：{#OfflineMapUrl}';
  UrlLabel.OnClick := @OpenOfflineMapGitHub;

  MapStatusLabel := TNewStaticText.Create(MapPage);
  MapStatusLabel.Parent := MapPage.Surface;
  MapStatusLabel.Left := 0;
  MapStatusLabel.Top := UrlLabel.Top + ScaleY(24);
  MapStatusLabel.Width := MapPage.SurfaceWidth;
  MapStatusLabel.AutoSize := False;
  MapStatusLabel.Height := ScaleY(46);
  MapStatusLabel.WordWrap := True;
  MapStatusLabel.Caption := '';

  TipLabel := TNewStaticText.Create(MapPage);
  TipLabel.Parent := MapPage.Surface;
  TipLabel.Left := 0;
  TipLabel.Top := MapStatusLabel.Top + MapStatusLabel.Height + ScaleY(6);
  TipLabel.Width := MapPage.SurfaceWidth;
  TipLabel.AutoSize := False;
  TipLabel.Height := ScaleY(42);
  TipLabel.WordWrap := True;
  TipLabel.Caption :=
    '提示：若您暂不需要离线地图，直接点击「下一步」跳过即可；' +
    '安装完成后也可随时在软件「城中玩法 → 地图雷达」或「侦探守则」页中打开此下载链接。';
end;
