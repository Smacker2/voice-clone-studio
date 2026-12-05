; Inno Setup script. Build with:  iscc installer.iss     (needs dist\PhantomVoices from PyInstaller)
#define AppName "Phantom Voices"
#define AppVersion "1.4.6"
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

[Code]
// Clean Uninstall (1.4.3). The app writes {app}\uninstall_mode.json, e.g.
// {"version": 1, "mode": "remove_all", "remove_data": true, "data_dir": "C:\\Users\\me\\AppData\\Roaming\\VoiceCloneStudio", ...}
// then starts unins000.exe. Program files are removed by [UninstallDelete]. The data folder is deleted only when
// remove_data is true, and only if it is inside {app} or is the app's known data folder (%APPDATA%\VoiceCloneStudio).
// No marker (uninstall from Windows Settings): ask, default = keep data. Silent without marker: keep data.
var
  PVRemoveData: Boolean;
  PVDataDir: String;

function PVKnownDataDir(): String;
begin
  Result := ExpandConstant('{userappdata}\VoiceCloneStudio');
end;

function PVIsUnder(Child, Parent: String): Boolean;
var C, P: String;
begin
  C := Lowercase(RemoveBackslashUnlessRoot(Child));
  P := Lowercase(AddBackslash(RemoveBackslashUnlessRoot(Parent)));
  Result := (Length(C) > Length(P)) and (Copy(C, 1, Length(P)) = P);
end;

function PVSafeDataDir(D: String): Boolean;
begin
  D := RemoveBackslashUnlessRoot(D);
  Result := (Length(D) > 3) and (Pos('..', D) = 0) and
            ((CompareText(D, PVKnownDataDir()) = 0) or PVIsUnder(D, ExpandConstant('{app}')));
end;

function PVJsonString(S, Key: String): String;
var I: Integer; R: String;
begin
  Result := '';
  I := Pos('"' + Key + '"', S);
  if I = 0 then exit;
  S := Copy(S, I + Length(Key) + 2, MaxInt);
  I := Pos(':', S); if I = 0 then exit;
  S := Trim(Copy(S, I + 1, MaxInt));
  if Length(S) = 0 then exit;
  if S[1] <> '"' then exit;
  S := Copy(S, 2, MaxInt);
  R := '';
  I := 1;
  while I <= Length(S) do begin
    if S[I] = '\' then begin
      I := I + 1;
      if I <= Length(S) then R := R + S[I];
    end else if S[I] = '"' then
      break
    else
      R := R + S[I];
    I := I + 1;
  end;
  Result := R;
end;

function InitializeUninstall(): Boolean;
var Raw: AnsiString; S, T, D: String; M: String;
begin
  Result := True;
  PVRemoveData := False;
  PVDataDir := PVKnownDataDir();
  M := ExpandConstant('{app}\uninstall_mode.json');
  if FileExists(M) then begin
    if LoadStringFromFile(M, Raw) then begin
      S := String(Raw);
      T := Lowercase(S);
      StringChangeEx(T, ' ', '', True); StringChangeEx(T, #9, '', True);
      StringChangeEx(T, #13, '', True); StringChangeEx(T, #10, '', True);
      PVRemoveData := Pos('"remove_data":true', T) > 0;
      D := PVJsonString(S, 'data_dir');
      if (D <> '') and PVSafeDataDir(D) then PVDataDir := RemoveBackslashUnlessRoot(D);
    end;
  end else if not UninstallSilent then
    PVRemoveData := MsgBox('Also delete my voices and data?' + #13#10#13#10 +
      'Yes: also removes your saved voices, trained voices, Library, settings and downloaded models.' + #13#10 +
      'No (recommended): keeps them, so reinstalling finds everything again.',
      mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    if PVRemoveData and PVSafeDataDir(PVDataDir) then
      DelTree(PVDataDir, True, True, True);
  if CurUninstallStep = usPostUninstall then
    DeleteFile(ExpandConstant('{app}\uninstall_mode.json'));
end;
