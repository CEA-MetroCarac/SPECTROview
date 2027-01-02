# -*- mode: python ; coding: utf-8 -*-

import glob
import os
import re
import sys

def get_version():
    """Extract version from spectroview/__init__.py."""
    init_path = os.path.join("spectroview", "__init__.py")
    if not os.path.exists(init_path):
        return "0.0.0"
    with open(init_path, "r", encoding="utf-8") as f:
        content = f.read()
    match = re.search(r'^VERSION\s*=\s*["\']([^"\']+)["\']', content, re.MULTILINE)
    return match.group(1) if match else "0.0.0"


VERSION = get_version()
APP_NAME = "SPECTROview"
BUNDLE_IDENTIFIER = "fr.cea.spectroview"

block_cipher = None

is_windows = sys.platform.startswith("win")
is_macos = sys.platform == "darwin"
is_linux = sys.platform.startswith("linux")

spec_dir = os.path.dirname(os.path.abspath(SPEC)) if "SPEC" in locals() else os.getcwd()
if spec_dir not in sys.path:
    sys.path.insert(0, spec_dir)

# ------------------------------------------------------------
# Security Gate: Verify CA / TLS Trust Store Before Freezing
# ------------------------------------------------------------
from spectroview.model.system.m_tls import assert_safe_build_tls

tls_report = assert_safe_build_tls(require_pip=False)
print(
    f"[main.spec] TLS gate passed: certifi={tls_report['certifi_version']}, "
    f"truststore={tls_report['truststore_available']}, pip={tls_report['pip_version']}"
)

# ------------------------------------------------------------
# Build Environment Snapshot -> staged build/build_info.json
# ------------------------------------------------------------
build_dir = os.path.join(spec_dir, "build")
os.makedirs(build_dir, exist_ok=True)
build_info_stage = os.path.join(build_dir, "build_info.json")
package_format = os.environ.get("SPECTROVIEW_PACKAGE_FORMAT") or None

try:
    from spectroview.settings.build_info import generate_build_snapshot

    snapshot = generate_build_snapshot(
        target_path=build_info_stage,
        package_format=package_format,
    )
    pkg_count = len(snapshot.get("packages", {}))
    print(f"[main.spec] Staged build snapshot at {build_info_stage}: {pkg_count} packages recorded.")
except Exception as exc:
    print(f"[main.spec] Warning: Could not generate build snapshot: {exc}")

# ------------------------------------------------------------
# Extra Datas, Metadata, and AI Agent Assets
# ------------------------------------------------------------
extra_datas = []

# Static AI Agent prompts/rules/knowledge/examples/config & domain skills
# (never CHATLOG or TEMPLATE)
for rel_pattern in [
    "spectroview/ai_features/config/*.yaml",
    "spectroview/ai_features/prompts/*.md",
    "spectroview/ai_features/rules/*.md",
    "spectroview/ai_features/knowledge/*.md",
    "spectroview/ai_features/examples/*.md",
    "skills/SKILL.md",
    "skills/references/*.md",
    "skills/*/SKILL.md",
    "skills/*/references/*.md",
]:
    for src_path in glob.glob(rel_pattern):
        dest_dir = os.path.dirname(src_path).replace("\\", "/")
        extra_datas.append((src_path, dest_dir))

try:
    from PyInstaller.utils.hooks import collect_data_files, copy_metadata

    for pkg in [
        "PySide6",
        "numpy",
        "scipy",
        "matplotlib",
        "pandas",
        "pybaselines",
        "openpyxl",
        "superqt",
        "pyarrow",
        "certifi",
        "truststore",
        "openai",
        "anthropic",
        "ollama",
        "mcp",
        "pyyaml",
        "markdown",
        "onnxruntime",
        "pywin32",
        "velopack",
    ]:
        try:
            extra_datas += copy_metadata(pkg)
        except Exception:
            pass

    for data_pkg in ["certifi", "truststore"]:
        try:
            extra_datas += collect_data_files(data_pkg)
        except Exception:
            pass
except Exception as exc:
    print(f"[main.spec] Warning: PyInstaller hook helper issue: {exc}")

# Bundle Qt base translations so standard QMessageBox/QDialogButtonBox buttons
# remain localized in frozen builds across all supported languages.
try:
    from PySide6.QtCore import QLibraryInfo

    _qt_tr_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for _qm_name in ("qtbase_fr.qm", "qtbase_zh_CN.qm", "qtbase_de.qm", "qtbase_ru.qm"):
        _qm_path = os.path.join(_qt_tr_dir, _qm_name)
        if os.path.isfile(_qm_path):
            extra_datas.append((_qm_path, "spectroview/resources/i18n"))
except Exception as exc:
    print(f"[main.spec] Warning: Qt translation bundling skipped: {exc}")

# ------------------------------------------------------------
# Icon & Version Info Handling
# ------------------------------------------------------------
if is_windows:
    icon_file = "spectroview/resources/icons/logo_spectroview.ico"
elif is_macos:
    icon_file = "spectroview/resources/icons/logo_spectroview.icns"
else:
    icon_file = "spectroview/resources/icons/logo_spectroview.png"

win_version_file = os.path.join(build_dir, "win_version_info.txt")
if is_windows and not os.path.isfile(win_version_file):
    win_version_file = None

# ------------------------------------------------------------
# Hidden Imports (lazy-loaded modules + platform backends)
# ------------------------------------------------------------
hidden_imports = [
    "truststore",
    "certifi",
    "httpx",
    "yaml",
    "spectroview.view.workspaces.v_workspace_spectra",
    "spectroview.view.workspaces.v_workspace_maps",
    "spectroview.view.workspaces.graphs.v_workspace_graphs",
    "spectroview.view.workspaces.graphs.v_mdi_subwindow",
    "spectroview.view.components.v_settings",
    "spectroview.viewmodel.utils",
    "spectroview.viewmodel.vm_settings",
    "spectroview.model.graphs.plot_registry",
    "spectroview.model.graphs.style_presets",
    "spectroview.view.components.graphs.v_plot_statistical",
    "spectroview.view.components.graphs.v_plot_scientific",
    "spectroview.i18n",
    "spectroview.i18n.manager",
    "spectroview.i18n.bindings",
    "spectroview.ai_features",
    "spectroview.ai_features.agent",
    "spectroview.ai_features.agent.commands",
    "spectroview.ai_features.agent.ports",
    "spectroview.ai_features.chat",
    "spectroview.ai_features.chat.m_conversation",
    "spectroview.ai_features.chat.m_conversation_store",
    "spectroview.ai_features.chat.v_chat_panel",
    "spectroview.ai_features.chat.v_chat_widgets",
    "spectroview.ai_features.chat.v_history_dialog",
    "spectroview.ai_features.chat.vm_chat",
    "spectroview.ai_features.llm",
    "spectroview.ai_features.llm.m_llm_client",
    "spectroview.ai_features.llm.m_prompt_manager",
    "spectroview.ai_features.skills",
    "spectroview.ai_features.skills.m_skill_registry",
    "spectroview.ai_features.skills.m_skill_manager",
    "spectroview.ai_features.utils.security",
    "spectroview.ai_features.utils.cache",
    "spectroview.ai_features.utils.df_summary",
    "spectroview.ai_features.utils.plot_utils",
    "spectroview.ai_features.utils.safe_eval",
    "spectroview.settings.ui.tab_ai_skills",
    "spectroview.settings.ui.skill_editor_dialog",
    "spectroview.welcome",
    "spectroview.welcome.m_welcome_state",
    "spectroview.welcome.m_whats_new",
    "spectroview.welcome.vm_welcome",
    "spectroview.welcome.ui",
    "spectroview.welcome.ui.v_welcome_dialog",
    "spectroview.welcome.ui.v_onboarding_view",
    "spectroview.welcome.ui.v_whats_new_view",
    "spectroview.application.dispatch",
    "spectroview.application.errors",
    "spectroview.application.service",
    "spectroview.application.service_datasets",
    "spectroview.application.service_fitting",
    "spectroview.application.service_analysis",
    "spectroview.application.service_graphs",
    "spectroview.ai_features.mcp",
    "spectroview.ai_features.mcp.config",
    "spectroview.ai_features.mcp.server",
    "spectroview.ai_features.mcp.desktop_tools",
    "spectroview.ai_features.mcp.runtime",
    "spectroview.ai_features.mcp.hub",
    "mcp",
    "mcp.server.fastmcp",
    "starlette",
    "sse_starlette",
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "matplotlib.backends.backend_ps",
    "matplotlib.backends._backend_pdf_ps",
    "matplotlib.backends.backend_pgf",
    "uvicorn.lifespan.on",
    "onnxruntime",
    "spectroview.ai_features.stt",
    "spectroview.ai_features.stt.m_stt_models",
    "spectroview.ai_features.stt.m_stt_downloader",
    "spectroview.ai_features.stt.m_audio_preprocess",
    "spectroview.ai_features.stt.m_tinyasr_engine",
    "spectroview.ai_features.stt.m_vad_segmenter",
    "spectroview.ai_features.stt.m_audio_recorder",
    "spectroview.ai_features.stt.v_audio_waveform",
    "spectroview.ai_features.stt.vm_stt",
]
if is_windows:
    hidden_imports.extend(["velopack"])

# ------------------------------------------------------------
# Analysis
# ------------------------------------------------------------
a = Analysis(
    ["spectroview/main.py"],
    pathex=[spec_dir],
    binaries=[],
    datas=[
        ("spectroview/resources", "spectroview/resources"),
        ("LICENSE", "spectroview/resources"),
        ("THIRD_PARTY_LICENSES.txt", "spectroview/resources"),
    ]
    + extra_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={
        "matplotlib": {
            "backends": ["QtAgg", "Agg", "pdf", "svg", "ps", "pgf"],
        },
    },
    runtime_hooks=["packaging/macos/pyinstaller_runtime_hook.py"] if is_macos else [],
    excludes=[
        "PyQt5",
        "PyQt5.QtCore",
        "PyQt5.QtGui",
        "PyQt5.QtWidgets",
        "PyQt6",
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
        "PySide6.QtWebEngine",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "tkinter",
        "IPython",
        "notebook",
        "jedi",
        # Heavy optional ML & speech packages present in local dev environments
        "torch",
        "torchvision",
        "torchaudio",
        "timm",
        "numba",
        "llvmlite",
        "transformers",
        "huggingface_hub",
        "babel",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Replace any copied build_info.json cleanly with staged build/build_info.json
if os.path.isfile(build_info_stage):
    norm_target = os.path.normpath("spectroview/resources/build_info.json")
    a.datas = [
        entry for entry in a.datas if os.path.normpath(entry[0]) != norm_target
    ]
    a.datas.append(
        ("spectroview/resources/build_info.json", build_info_stage, "DATA")
    )

# ------------------------------------------------------------
# PYZ
# ------------------------------------------------------------
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher,
)

if is_macos:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        name=APP_NAME,
    )

    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=icon_file,
        bundle_identifier=BUNDLE_IDENTIFIER,
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleIdentifier": BUNDLE_IDENTIFIER,
            "CFBundleVersion": VERSION,
            "CFBundleShortVersionString": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
            "NSPrincipalClass": "NSApplication",
            "NSMicrophoneUsageDescription": "SPECTROview uses the microphone for local offline TinyASR voice dictation in AI Chat.",
        },
    )

elif is_windows:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
        version=win_version_file,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )

else:
    # Linux (--onedir bundle reused for AppImage and .deb packaging)
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        name=APP_NAME,
    )
