Phantom Voices — bootstrap patch (v1.1.0)
=========================================

This patch overlays an existing Voice Clone Studio / Phantom Voices folder
(the one that already contains run.bat). It brings that install all the way
to Phantom Voices 1.1.0:

  * Native desktop window (run.bat / pywebview / WebView2, not an Edge tab)
  * Desktop shortcut (create-shortcut.bat + launch-hidden.vbs) named
    "Phantom Voices.lnk", with the app icon
  * Discord audio plugin button (official VB-Audio Cable / BlackHole)
  * Live tab "Try a test clip" (record, play back in the selected voice)
  * App icon (window, shortcut, favicon, header, Windows build kit)
  * Auto-update system (GitHub manifest, in-app banner, Auto-install)
  * Rename: the app is now called Phantom Voices everywhere you see it

It does NOT include and must NOT replace your venv, data, or models folders.
Your saved voices stay where they are:

  * Folder install:  data\voices  (next to run.bat)
  * Windows exe:     %APPDATA%\VoiceCloneStudio

  That AppData path is unchanged on purpose, so a catalog from earlier
  versions is still found. Nothing is migrated or deleted.

run.bat / create-shortcut.bat in this zip are the current ASCII,
parenthesis-safe versions.


Exact steps (Windows)
---------------------
1. Close the app if it is running.

2. Unzip this archive INTO the folder that already contains run.bat.
   When Windows asks, choose "Replace the files in the destination."

   If you open the zip and see a nested voice-clone-studio folder, open
   that inner folder and copy its files into your existing folder — do
   not create a second nested copy.

3. Double-click run.bat.

   Your venv is kept. run.bat will install pywebview into an existing
   venv if it is missing, and WebView2 / ffmpeg / Python via winget if
   they are missing.

4. The window is titled "Phantom Voices." Optional: run create-shortcut.bat
   again so the Desktop shortcut is named "Phantom Voices.lnk" and uses
   the new icon.


Updates after this patch
------------------------
The footer shows the current version and a Check for updates button.
Auto-install updates is ON by default (toggle it there). When a newer
manifest is published at:

  https://github.com/Smacker2/voice-clone-studio

  (https://raw.githubusercontent.com/Smacker2/voice-clone-studio/main/manifest.json)

the app downloads only changed files over HTTPS, verifies sha256, backs
them up under updates-backup\, and restarts. You can press Later to skip
until the next launch. The packaged PhantomVoices.exe installer build
does not use this updater.


What this is not
----------------
This is not a compiled .exe. A standalone Windows installer
(PhantomVoices-Setup.exe) can still be built on a Windows machine or
GitHub Actions with build.bat (see README). Linux cannot produce a real
.exe; nothing in this patch fakes one.
