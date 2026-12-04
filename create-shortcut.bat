@echo off
REM Creates a Desktop shortcut "Phantom Voices" that launches the native window with no console.
setlocal
cd /d "%~dp0"
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if not exist "%ROOT%\launch-hidden.vbs" (
  echo launch-hidden.vbs is missing from %ROOT%
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$desktop = [Environment]::GetFolderPath('Desktop');" ^
  "$path = Join-Path $desktop 'Phantom Voices.lnk';" ^
  "$ws = New-Object -ComObject WScript.Shell;" ^
  "$sc = $ws.CreateShortcut($path);" ^
  "$sc.TargetPath = 'wscript.exe';" ^
  "$sc.Arguments = '//nologo ""%ROOT%\launch-hidden.vbs""';" ^
  "$sc.WorkingDirectory = '%ROOT%';" ^
  "$sc.WindowStyle = 7;" ^
  "$sc.Description = 'Phantom Voices - native desktop window';" ^
  "$sc.IconLocation = '%ROOT%\assets\icon.ico';" ^
  "$sc.Save();" ^
  "Write-Host ('Shortcut created: ' + $path)"
if errorlevel 1 (
  echo Could not create the Desktop shortcut.
  exit /b 1
)
echo You can move or pin this shortcut like any other app.
exit /b 0
