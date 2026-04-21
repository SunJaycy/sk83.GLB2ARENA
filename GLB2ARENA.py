import sys
import os
import importlib.util
import traceback

# Ensure PyInstaller bundles these — converter scripts are loaded as data files
# so their `import numpy` / `import pygltflib` lines are invisible to the analyzer.
import numpy  # noqa: F401
import pygltflib  # noqa: F401
import struct  # noqa: F401
import re  # noqa: F401
from dataclasses import dataclass, field  # noqa: F401
from collections import deque  # noqa: F401

from PyQt6.QtWidgets import (
    QApplication, QDialog, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QWidget
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QIcon, QPixmap


def resource_path(name: str) -> str:
    """Resolve bundled resource path (works in dev and in PyInstaller onefile)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def load_module(module_name: str, filename: str):
    path = resource_path(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class PlatformPicker(QDialog):
    def __init__(self):
        super().__init__()
        self.choice = None
        self.setWindowTitle("GLB 2 ARENA — Choose Platform")
        self.setFixedSize(QSize(560, 380))

        root = QVBoxLayout(self)
        root.setContentsMargins(30, 30, 30, 30)
        root.setSpacing(20)

        title = QLabel("Choose Platform")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setObjectName("titleLabel")
        root.addWidget(title)

        row = QHBoxLayout()
        row.setSpacing(20)

        self.btn_xbox = self._make_button("xbox.png", "Xbox", "#52B043", "#3d8a30")
        self.btn_xbox.clicked.connect(lambda: self._pick("xbox"))
        row.addWidget(self.btn_xbox)

        self.btn_ps3 = self._make_button("ps3.png", "PS3", "#4fc3f7", "#29b6f6")
        self.btn_ps3.clicked.connect(lambda: self._pick("ps3"))
        row.addWidget(self.btn_ps3)

        root.addLayout(row)

        sub = QLabel("Xbox → RX2   |   PS3 → PSG")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setObjectName("subLabel")
        root.addWidget(sub)

        self.setStyleSheet("""
            QDialog { background-color: #1a1a1a; }
            QLabel#titleLabel { color: #e0e0e0; font-size: 26px; font-weight: bold; }
            QLabel#subLabel   { color: #999999; font-size: 11px; }
            QPushButton { color: #0a1a22; font-size: 18px; font-weight: bold;
                          border: none; border-radius: 12px; padding: 15px; }
        """)

    def _make_button(self, png_name: str, text: str, bg: str, bg_hover: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setFixedSize(QSize(230, 230))
        icon_path = resource_path(png_name)
        if os.path.exists(icon_path):
            pm = QPixmap(icon_path)
            btn.setIcon(QIcon(pm))
            btn.setIconSize(QSize(140, 140))
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; }}"
            f"QPushButton:hover {{ background-color: {bg_hover}; }}"
        )
        return btn

    def _pick(self, which: str):
        self.choice = which
        self.accept()


def set_windows_app_id():
    """Make Windows taskbar use our icon (not python's) by giving us an AppUserModelID."""
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("glb2arena.tool.1")
    except Exception:
        pass


def main():
    set_windows_app_id()
    app = QApplication(sys.argv)
    app.setApplicationName("GLB 2 ARENA")

    icon_path = resource_path("icon.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    picker = PlatformPicker()
    if os.path.exists(icon_path):
        picker.setWindowIcon(QIcon(icon_path))
    if picker.exec() != QDialog.DialogCode.Accepted or picker.choice is None:
        sys.exit(0)

    if picker.choice == "xbox":
        mod = load_module("glbtorx2", "GLBtoRX2-v1.0.py")
        win = mod.RX2Converter()
    else:
        mod = load_module("glbtopsg", "GLBGLTFtoPSG-v1.4.py")
        win = mod.PSGConverter()

    if os.path.exists(icon_path):
        win.setWindowIcon(QIcon(icon_path))
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        input("Press Enter to exit...")
