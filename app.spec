# PyInstaller spec for the Windows desktop build (onedir).  Build with:  pyinstaller app.spec --noconfirm
# Expects ffmpeg.exe / ffprobe.exe in  build-cache\ffmpeg\bin  (build.bat and the CI workflow download them).
import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [("static", "static"), ("assets", "assets"), ("version.txt", "."), ("update_config.json", ".")]
binaries = []
hiddenimports = ["updater", "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto", "uvicorn.protocols.websockets.auto",
                 "uvicorn.lifespan.on", "webview.platforms.edgechromium", "webview.platforms.winforms", "tkinter", "audio_out", "discord_plugin", "tts_worker", "model_host", "memory_manager", "library", "train_queue", "windowframe", "live_stream", "loudness", "avatar"]
for pkg in ("TTS", "trainer", "coqpit", "librosa", "soundfile", "sounddevice", "_sounddevice_data", "yt_dlp",
            "transformers", "tokenizers", "inflect", "typeguard", "num2words", "pysbd", "anyascii", "einops", "webview", "numba", "soxr"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    except Exception as e:  # package missing in this environment: keep building
        print("collect_all skipped", pkg, e)
hiddenimports += collect_submodules("uvicorn")

ff = os.path.join("build-cache", "ffmpeg", "bin")
for exe in ("ffmpeg.exe", "ffprobe.exe"):
    p = os.path.join(ff, exe)
    if os.path.exists(p):
        binaries.append((p, "bin"))      # ends up in _internal/bin, found by server.py at runtime
    else:
        print("WARNING: %s not found - the app will show the 'ffmpeg missing' message" % p)

a = Analysis(["launcher.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["matplotlib.tests", "torch.utils.tensorboard", "IPython", "pytest"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="PhantomVoices", console=False, icon='assets/icon.ico', upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="PhantomVoices", upx=False)
