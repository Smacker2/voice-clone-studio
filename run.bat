@echo off
REM Phantom Voices launcher for Windows - opens a native desktop window (WebView2), not a browser tab.
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set COQUI_TOS_AGREED=1
set PYTHONUNBUFFERED=1
set NO_BROWSER=1
if "%PORT%"=="" set PORT=7860

set "PATH=%PATH%;%LOCALAPPDATA%\Microsoft\WinGet\Links"
call :checkff
if not errorlevel 1 goto ffok
where winget >nul 2>nul
if errorlevel 1 goto noffmpeg
echo ffmpeg not found - installing it with winget ^(one time^)...
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do for /d %%E in ("%%D\ffmpeg-*") do set "PATH=%PATH%;%%E\bin"
call :checkff
if not errorlevel 1 goto ffok
goto noffmpeg
:checkff
where ffmpeg >nul 2>nul
if errorlevel 1 exit /b 1
where ffprobe >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0
:noffmpeg
echo ERROR: ffmpeg ^(and ffprobe^) not found. It is required to read recordings, videos and YouTube audio.
echo   Install:  winget install Gyan.FFmpeg    ^(or download from https://ffmpeg.org/download.html^)
echo   Then open a NEW terminal so PATH is refreshed, and run run.bat again.
pause
exit /b 1
:ffok

call :findpy
if not "%PY%"=="" goto pyok
where winget >nul 2>nul
if errorlevel 1 goto nopy
echo Python 3.10-3.14 not found - installing Python 3.12 with winget ^(one time^)...
winget install --id Python.Python.3.12 -e --scope user --accept-source-agreements --accept-package-agreements
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%LOCALAPPDATA%\Programs\Python\Launcher"
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if "%PY%"=="" call :findpy
if not "%PY%"=="" goto pyok
:nopy
echo ERROR: Python 3.10-3.14 is required but was not found. Install it from https://www.python.org/downloads/ ^(tick "Add to PATH"^).
pause
exit /b 1
:findpy
set PY=
where py >nul 2>nul && (py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12")
if "%PY%"=="" where py >nul 2>nul && (py -3.11 -c "import sys" >nul 2>nul && set "PY=py -3.11")
if "%PY%"=="" where py >nul 2>nul && (py -3.13 -c "import sys" >nul 2>nul && set "PY=py -3.13")
if "%PY%"=="" where py >nul 2>nul && (py -3.10 -c "import sys" >nul 2>nul && set "PY=py -3.10")
if "%PY%"=="" where python >nul 2>nul && (python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,14) else 1)" >nul 2>nul && set "PY=python")
exit /b 0
:pyok

if not exist venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv venv
  if errorlevel 1 ( echo Failed to create the virtual environment. & pause & exit /b 1 )
)
if not exist venv\.installed (
  echo Installing dependencies ^(first run takes a few minutes^)...
  venv\Scripts\python -m pip install --upgrade pip
  where nvidia-smi >nul 2>nul
  if errorlevel 1 ( venv\Scripts\python -m pip install torch torchaudio ) else ( venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 )
  if errorlevel 1 ( echo Failed to install torch. & pause & exit /b 1 )
  venv\Scripts\python -m pip install -r requirements.txt
  if errorlevel 1 ( echo Failed to install requirements. & pause & exit /b 1 )
  echo done> venv\.installed
)

REM Existing venvs (from an earlier zip) may not have pywebview yet - install it now, not only on first create.
venv\Scripts\python -c "import webview" >nul 2>nul
if errorlevel 1 (
  echo Installing pywebview for the desktop window...
  venv\Scripts\python -m pip install "pywebview>=5"
  if errorlevel 1 (
    echo WARNING: pywebview could not be installed. The app will fall back to your default browser.
  )
)

REM WebView2 runtime (Windows 10/11 usually already has it). Needed for the native window, not a browser tab.
call :checkwv2
if not errorlevel 1 goto wv2ok
where winget >nul 2>nul
if errorlevel 1 (
  echo WebView2 runtime not found and winget is not available. The app will try to start anyway,
  echo or fall back to your browser. You can install it from: https://developer.microsoft.com/microsoft-edge/webview2/
  goto wv2ok
)
echo Microsoft Edge WebView2 runtime not found - installing it with winget ^(one time^)...
winget install --id Microsoft.EdgeWebView2Runtime -e --accept-source-agreements --accept-package-agreements
goto wv2ok
:checkwv2
reg query "HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>nul && exit /b 0
reg query "HKCU\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>nul && exit /b 0
reg query "HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>nul && exit /b 0
if exist "%ProgramFiles(x86)%\Microsoft\EdgeWebView\Application" exit /b 0
if exist "%ProgramFiles%\Microsoft\EdgeWebView\Application" exit /b 0
exit /b 1
:wv2ok

if not exist venv\.shortcut-asked (
  echo.
  set /p ANS=Create a Desktop shortcut that opens Phantom Voices in its own window, without a console? [Y/n]
  echo asked> venv\.shortcut-asked
  if /i not "!ANS!"=="n" call "%~dp0create-shortcut.bat"
)

echo.
echo Starting Phantom Voices in its own window...
echo First run downloads the XTTS-v2 model ^(~1.9 GB^) - the window shows progress.
echo Close the window to stop the app.
venv\Scripts\python launcher.py
if errorlevel 1 (
  echo.
  echo The desktop window could not start. See the message above. You can also try:
  echo   venv\Scripts\python launcher.py --browser
  pause
  exit /b 1
)
exit /b 0
