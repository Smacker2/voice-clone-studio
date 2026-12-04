@echo off
REM One double-click Windows build:  venv -> deps -> ffmpeg -> PyInstaller -> Inno Setup installer + portable zip
REM Needs: Windows 10/11 x64, Python 3.10-3.12 (python.org, "Add to PATH"), internet. Takes 15-40 minutes, ~10 GB disk.
setlocal enableextensions
cd /d "%~dp0"
set PYV=
where py >nul 2>nul && set PYV=py -3.12
if "%PYV%"=="" set PYV=python

if not exist buildenv\Scripts\python.exe (
  echo [1/6] Creating build environment...
  %PYV% -m venv buildenv || goto :fail
)
set VPY=buildenv\Scripts\python.exe
echo [2/6] Installing dependencies (CPU PyTorch)...
%VPY% -m pip install --upgrade pip || goto :fail
%VPY% -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu || goto :fail
%VPY% -m pip install -r requirements.txt pywebview pyinstaller || goto :fail

echo [3/6] Fetching ffmpeg...
if not exist build-cache\ffmpeg\bin\ffmpeg.exe (
  mkdir build-cache 2>nul
  powershell -NoProfile -Command "Invoke-WebRequest https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip -OutFile build-cache\ffmpeg.zip; Expand-Archive build-cache\ffmpeg.zip -DestinationPath build-cache\ff -Force; $d=(Get-ChildItem build-cache\ff -Directory | Select-Object -First 1).FullName; New-Item -ItemType Directory -Force build-cache\ffmpeg\bin | Out-Null; Copy-Item $d\bin\ffmpeg.exe,$d\bin\ffprobe.exe build-cache\ffmpeg\bin\" || goto :fail
)

echo [4/6] Building the app folder with PyInstaller (this is the slow step)...
%VPY% -m PyInstaller app.spec --noconfirm --clean || goto :fail

echo [5/6] Making the portable zip...
powershell -NoProfile -Command "Compress-Archive -Path dist\PhantomVoices -DestinationPath PhantomVoices-portable.zip -Force" || goto :fail

echo [6/6] Building the installer with Inno Setup...
set ISCC=
where iscc >nul 2>nul && set ISCC=iscc
if "%ISCC%"=="" if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set ISCC="%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" (
  echo Inno Setup not found. Install it with:  winget install JRSoftware.InnoSetup   then run build.bat again.
  echo The portable build is ready: dist\PhantomVoices\PhantomVoices.exe  and  PhantomVoices-portable.zip
  goto :done
)
%ISCC% installer.iss || goto :fail
:done
echo.
echo DONE.
echo   Installer: installer-out\PhantomVoices-Setup.exe
echo   Portable : PhantomVoices-portable.zip  (unzip, run PhantomVoices.exe)
pause
exit /b 0
:fail
echo.
echo BUILD FAILED - see the messages above.
pause
exit /b 1
