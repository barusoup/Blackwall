; Blackwall per-user installer (Inno Setup).
; Build via packaging/build-installer.ps1, which passes /DVersion=X.Y.Z
; and stages blackwall.exe next to this script's StageDir.

#ifndef Version
  #define Version "0.1.0"
#endif
#ifndef StageDir
  #define StageDir "."
#endif

#define AppName "Blackwall"
#define AppExe "blackwall.exe"

[Setup]
; Stable identity: upgrades and uninstall key off this GUID. Do not change.
AppId={{84D5766F-0E05-49C8-948B-42266680C779}
AppName={#AppName}
AppVersion={#Version}
AppPublisher=barusoup
AppPublisherURL=https://github.com/barusoup/Blackwall
AppSupportURL=https://github.com/barusoup/Blackwall/issues
DefaultDirName={localappdata}\Programs\Blackwall
; Per-user install: no admin rights required.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DisableProgramGroupPage=yes
DisableDirPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
OutputDir=..\target\release-installer
OutputBaseFilename=Blackwall-{#Version}-Setup
SetupIconFile=..\assets\app\blackwall.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName=Blackwall
CloseApplications=force
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "{#StageDir}\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Blackwall\Blackwall"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{autodesktop}\Blackwall"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
