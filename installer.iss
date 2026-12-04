; Inno Setup script. Build with:  iscc installer.iss     (needs dist\PhantomVoices from PyInstaller)
#define AppName "Phantom Voices"
#define AppVersion "1.1.0"
#define AppExe "PhantomVoices.exe"

[Setup]
AppId={{8C1B6B5A-6D0F-4C0E-9E33-5F0A8E7A1D42}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Phantom Voices
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=installer-out
OutputBaseFilename=PhantomVoices-Setup
Compression=lzma2/max
SolidCompression=yes
DiskSpanning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\assets\icon.ico
InfoAfterFile=windows\AFTER_INSTALL.txt

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "dist\PhantomVoices\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "assets\icon.ico"; DestDir: "{app}\assets"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; your saved voices and downloaded models live in %APPDATA%\VoiceCloneStudio and are kept on uninstall
Type: filesandordirs; Name: "{app}"
