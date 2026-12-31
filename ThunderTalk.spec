# -*- mode: python ; coding: utf-8 -*-
# ruff: noqa: E402, F821  # PyInstaller injects build classes into spec globals.
import platform
import sys
if sys.version_info[:2] != (3, 12) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise RuntimeError("The optional runtime release build requires Python 3.12 on Apple Silicon macOS")

from PyInstaller.utils.hooks import collect_submodules, collect_data_files, collect_dynamic_libs, copy_metadata

hidden_imports = []
hidden_imports += collect_submodules("pynput")
hidden_imports += collect_submodules("sherpa_onnx")
hidden_imports += collect_submodules("sounddevice")
hidden_imports += collect_submodules("ptts")               # Phonon runtime (Rust extension)
hidden_imports += collect_submodules("rubicon")
# MLX & mlx_qwen3_asr: only import names, not full submodule trees.
# They are lazy-loaded at runtime only when user selects an MLX model.
hidden_imports += ["mlx", "mlx.core", "mlx.nn", "mlx._reprlib_fix"]
hidden_imports += ["mlx_qwen3_asr"]
# mlx_audio loads STT model modules dynamically by name (MODEL_REMAPPING →
# importlib), so static analysis misses them — collect the full tree.
hidden_imports += collect_submodules("mlx_audio")
# MLX 0.32.4+ imports mlx.__array_api_info (and _reprlib_fix) while its extension initializes; a
# dunder module name is skipped by PyInstaller's analysis, and without it `import mlx.core` fails.
hidden_imports += collect_submodules("mlx") + ["mlx.__array_api_info", "mlx._reprlib_fix"]
hidden_imports += collect_submodules("mlx_lm")
# huggingface_hub: needed by mlx_qwen3_asr for model downloads
hidden_imports += ["huggingface_hub"]
# Transformers tokenizers and SciPy are also required by MLX speech. Only
# PyTorch/torchaudio and their exclusive deps move to the optional runtime.
hidden_imports += collect_submodules("transformers")
hidden_imports += collect_submodules("safetensors")
hidden_imports += collect_submodules("tokenizers")
hidden_imports += collect_submodules("sentencepiece")

# IndexTTS-2.5: vendored MLX port (third_party/mlx_indextts) and its extra deps.
import sys as _sys
_sys.path.insert(0, 'third_party')
hidden_imports += collect_submodules("mlx_indextts")
hidden_imports += collect_submodules("llada_talker")       # LLaDA3.0-Live's voice (third_party/llada_talker)
hidden_imports += collect_submodules("omegaconf")
hidden_imports += collect_submodules("wetext")
hidden_imports += collect_submodules("einops")
hidden_imports += ["psutil", "kaldifst", "tiktoken", "tiktoken_ext"]
# scipy imports parts of itself dynamically (array_api_compat backends); once it
# is in the bundle, transformers also imports it, so collect the whole tree.
hidden_imports += collect_submodules("scipy")
# ...and name this one explicitly: it is listed by collect_submodules but still
# dropped from the archive (PyInstaller 6.19's scipy hook predates scipy 1.18's
# move of array_api_compat from scipy._lib to scipy._external).
hidden_imports += ["scipy._external.array_api_compat.numpy.fft", "scipy._external.array_api_compat.numpy.linalg"]

# yt-dlp (Studio ▸ transcribe from a link). Its own PyInstaller hook adds the
# networking extras; extractors are listed here too so none can go missing.
hidden_imports += collect_submodules("yt_dlp")
# `ThunderTalk --mcp`: the MCP SDK is imported lazily from thundertalk.mcp.server.
hidden_imports += ["thundertalk.mcp.server"] + collect_submodules("mcp")
# `ThunderTalk --cli serve`: the speech API, imported lazily. Bundled when the
# build venv has the `api` extra (fastapi, websockets; uvicorn comes with mcp).
import importlib.util as _ilu
if all(_ilu.find_spec(_m) for _m in ("fastapi", "uvicorn", "websockets")):
    hidden_imports += ["thundertalk.api.server", "thundertalk.api.realtime", "thundertalk.api.speech_stream"]
    for _m in ("fastapi", "uvicorn", "websockets", "starlette"):
        hidden_imports += collect_submodules(_m)
hidden_imports += ["certifi"]
hidden_imports += collect_submodules("pypinyin")

# Apple Speech (recognition) and AVSpeechSynthesizer / NSSpeechSynthesizer
# (system voices) through PyObjC; imported lazily, so name them.
for _fw in ("Speech", "AVFoundation", "CoreMedia", "CoreAudio", "Foundation", "AppKit", "objc"):
    hidden_imports += collect_submodules(_fw)


# Optional wheels import stdlib modules PyInstaller can no longer discover
# through torch. Bundle available stdlib modules and source for introspection.
import importlib.util
import sysconfig
from pathlib import Path
_stdlib = Path(sysconfig.get_path("stdlib"))
_skip_stdlib = {"tkinter", "_tkinter", "turtle", "turtledemo", "idlelib", "test", "ensurepip", "venv", "site-packages", "__pycache__"}
for _name in sorted(_sys.stdlib_module_names - _skip_stdlib):
    if importlib.util.find_spec(_name) is not None:
        hidden_imports += collect_submodules(_name)
# Hidden entries (a stray .venv, .DS_Store) must not ship: a nested app bundle breaks signing.
custom_datas = [(str(_p), "assets" if _p.is_file() else f"assets/{_p.name}")
                for _p in sorted(Path("assets").iterdir()) if not _p.name.startswith(".")]
custom_datas += [('thundertalk/core/runtime_manifest.json', 'thundertalk/core'),
                 ('thundertalk/core/model_manifest.json', 'thundertalk/core'),     # mirror hash checks
                 ('thundertalk/core/runtime_music_manifest.json', 'thundertalk/core'),
                 ('thundertalk/core/runtime_foley_manifest.json', 'thundertalk/core')]
custom_datas += [(f'third_party/llada_talker/{_f}', 'third_party/llada_talker')
                 for _f in ('LICENSE', 'LICENSE-APACHE-2.0', 'NOTICE')]
from build_macos import acestep_data
custom_datas += acestep_data()
# Sound for video runs the open-source MLX port (foley_mlx), downloaded as the "foley" runtime component.
hidden_imports += ["thundertalk.core.foley", "thundertalk.core.foley_worker", "thundertalk.cli_foley"]
# Sound effects: Stable Audio 3 on MLX (adapted from mlx-audio, MIT; its licence text ships beside it).
hidden_imports += ["thundertalk.core.sfx", "thundertalk.core.sfx_worker", "thundertalk.cli_sfx",
                   "thundertalk.core.stable_audio_3", "thundertalk.core.stable_audio_3.model",
                   "thundertalk.core.stable_audio_3.dit", "thundertalk.core.stable_audio_3.same",
                   "thundertalk.core.stable_audio_3.t5gemma"]
custom_datas += [('thundertalk/core/stable_audio_3/LICENSE-mlx-audio', 'thundertalk/core/stable_audio_3')]
# Sound effects, best engine: MOSS-SoundEffect on MLX (adapted from moss-sfx-mlx, Apache-2.0).
hidden_imports += collect_submodules("thundertalk.core.moss_sfx")
custom_datas += [('thundertalk/core/moss_sfx/LICENSE', 'thundertalk/core/moss_sfx'),
                 ('thundertalk/core/moss_sfx/NOTICE', 'thundertalk/core/moss_sfx')]
# Word times (Qwen3 forced aligner), speaker labels (Nemotron, vendored from mlx-audio, MIT) and
# multi-speaker dialogue (MOSS-TTSD; the worker runs in a spawned process).
hidden_imports += ["thundertalk.core.align", "thundertalk.cli_align", "thundertalk.core.speakers",
                   "thundertalk.core.dialogue", "thundertalk.core.dialogue_worker", "thundertalk.cli_dialogue",
                   "thundertalk.core.text_norm"] + collect_submodules("thundertalk.core.nemotron_diarization")
custom_datas += [('thundertalk/core/nemotron_diarization/LICENSE-mlx-audio', 'thundertalk/core/nemotron_diarization'),
                 ('thundertalk/core/nemotron_diarization/NOTICE', 'thundertalk/core/nemotron_diarization')]
# foley_mlx resizes frames with PIL; keep all of PIL so the runtime component finds what it imports.
hidden_imports += collect_submodules("PIL")
# The build Python's sysconfig data names where it was installed on this Mac (the developer's
# home folder and user name). Nothing at run time reads those paths: ship the upstream
# placeholder prefix (python-build-standalone builds with --prefix=/install) instead.
_sanitized = Path("build") / "sanitized_stdlib"
for _file in _stdlib.rglob("*.py"):
    _rel = _file.relative_to(_stdlib)
    if not any(p in _skip_stdlib for p in _rel.parts):
        if _file.name.startswith("_sysconfigdata"):
            _clean = _sanitized / _rel
            _clean.parent.mkdir(parents=True, exist_ok=True)
            _clean.write_text(_file.read_text(encoding="utf-8").replace(sys.base_prefix, "/install")
                              .replace(str(Path.home()), "/install"), encoding="utf-8")
            _file = _clean
        custom_datas.append((str(_file), str(Path("runtime_stdlib") / _rel.parent)))
# (assets/voices — built-in reference voices shared by IndexTTS and VoxCPM2 — ship with assets/)
custom_datas += collect_data_files("mlx_indextts")
custom_datas += collect_data_files("wetext")
custom_datas += collect_data_files("contractions")      # wetext → contractions_dict.json
custom_datas += collect_data_files("anyascii")
custom_datas += collect_data_files("textsearch")
custom_datas += collect_data_files("mlx")
# transformers 5.2x reads the `kernels` package's data at import (translation failed without it).
import importlib.util as _ilu2
if _ilu2.find_spec("kernels"):
    custom_datas += collect_data_files("kernels")
    hidden_imports += collect_submodules("kernels")
custom_datas += collect_data_files("mlx_qwen3_asr")
custom_datas += collect_data_files("mlx_audio")
custom_datas += collect_data_files("mlx_lm")
custom_datas += collect_data_files("huggingface_hub")
custom_datas += collect_data_files("sherpa_onnx")
custom_datas += collect_data_files("transformers")
custom_datas += collect_data_files("pypinyin")
# The music runtime's diffusers checks these distributions' metadata at import.
custom_datas += copy_metadata("ptts")                     # with its MIT and Apache-2.0 texts
custom_datas += copy_metadata("requests")
custom_datas += copy_metadata("filelock")
custom_datas += copy_metadata("numpy")
custom_datas += copy_metadata("mcp")

custom_binaries = []
custom_binaries += collect_dynamic_libs("mlx")
custom_binaries += collect_dynamic_libs("sherpa_onnx")
custom_binaries += collect_dynamic_libs("sounddevice")
custom_binaries += collect_dynamic_libs("kaldifst")

a = Analysis(
    ['thundertalk/__main__.py'],
    pathex=['third_party'],
    binaries=custom_binaries,
    datas=custom_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['tools/runtime_hook.py'],
    # scipy is needed by VoxCPM2 (reference resampling in mlx-audio) and IndexTTS.
    excludes=['acestep', 'tensorflow', 'keras', 'matplotlib', 'pandas',
              'torch', 'torchaudio', 'sympy', 'mpmath', 'networkx',
              'tkinter', '_tkinter', 'test', 'idlelib'],
    noarchive=False,
    optimize=0,
)
# The frozen archive compiles its own copy of _sysconfigdata (sysconfig imports it): swap in the
# sanitized file there too, or the user name ships inside PYZ.pyz.
# Transformers' own test helpers carry a dummy Hugging Face token of their CI: nothing here needs them.
a.pure = [e for e in a.pure if e[0] != "transformers.testing_utils"]
a.datas = [e for e in a.datas if e[0] != "transformers/testing_utils.py"]
a.pure = [(n, str(_sanitized / Path(src).name) if n.startswith("_sysconfigdata") else src, t)
          for n, src, t in a.pure]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ThunderTalk',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['assets/icon.icns'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ThunderTalk',
)
# Read app version from thundertalk/__init__.py so spec stays in sync.
import re as _re_for_spec
with open('thundertalk/__init__.py', 'r') as _vf:
    _APP_VERSION = _re_for_spec.search(
        r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]', _vf.read(), _re_for_spec.M
    ).group(1)

app = BUNDLE(
    coll,
    name='ThunderTalk.app',
    icon='assets/icon.icns',
    bundle_identifier='com.thundertalk.app',
    version=_APP_VERSION,
    info_plist={
        'NSMicrophoneUsageDescription': 'ThunderTalk needs microphone access for voice-to-text transcription.',
        'NSAppleEventsUsageDescription': 'ThunderTalk needs accessibility access to paste transcribed text.',
        # Asked once when the Apple (built-in) recognizer is first activated.
        'NSSpeechRecognitionUsageDescription': 'ThunderTalk uses Apple speech recognition on this Mac, '
                                               'when you choose the built-in Apple model, to turn your speech into text. '
                                               'Audio is recognized on device and never leaves the Mac.',
        # Other apps (Wemute) read this before running `--cli`, so an older
        # ThunderTalk is never launched with arguments it would not understand.
        # 2: transcribe --engine best / --speakers / md, speak --engine best.
        'ThunderTalkCLIVersion': 3,
        'NSHumanReadableCopyright': '© 2024–2026 Zhiyuan Song · AGPL-3.0',
        'ThunderTalkMCP': 1,          # `ThunderTalk --mcp` (stdio MCP server)
        'CFBundleShortVersionString': _APP_VERSION,
        'CFBundleVersion': _APP_VERSION,
        # Bundled libraries set the real floor: Qt needs macOS 13, onnxruntime 14,
        # MLX 15. Declaring it lets older systems say so instead of crashing.
        'LSMinimumSystemVersion': '15.0',
    },
)
