; Inno Setup 6 script for 7鬼523 (Windows Desktop Installer)
;
; Build via PowerShell script:
;     .\packaging\windows\build.ps1
; Or directly with Inno Setup Compiler:
;     iscc /DAppVersion=0.1.1 packaging\windows\installer.iss

#ifndef AppVersion
  #define AppVersion "0.1.1"
#endif

#define AppName "7鬼523"
#define AppExeName "7g523.exe"
#define AppIdName "7g523"
#define AppPublisher "amas127"
#define AppURL "https://github.com/amas127/7g523-vibed"

[Setup]
; Stable GUID so upgrades install over previous versions cleanly.
AppId={{8F6E2B41-7523-4C9A-9D1E-5237A9C0E101}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
DefaultDirName={autopf}\{#AppIdName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Default to per-user install (no UAC prompt required); user may choose all-users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist\installer
OutputBaseFilename=7g523-Setup-{#AppVersion}
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\dist\7g523\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function HasWebView2Runtime(): Boolean;
var
  Ver: String;
begin
  Result :=
    RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) or
    RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) or
    RegQueryStringValue(HKEY_CURRENT_USER,  'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver);
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if not HasWebView2Runtime() then
  begin
    MsgBox(
      'Microsoft Edge WebView2 Runtime was not detected on this PC.' + #13#10 + #13#10 +
      'Windows 10/11 normally includes it automatically. If the game window does not open, ' +
      'please install "Microsoft Edge WebView2 Runtime" (Evergreen) from Microsoft, ' +
      'or launch 7g523.exe --browser.',
      mbInformation,
      MB_OK
    );
  end;
end;
