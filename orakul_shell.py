import codecs
import ctypes
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext

# Включаем чёткое DPI-масштабирование в Windows
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

# Корректный путь и для .py, и для собранного PyInstaller .exe
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

VENV_PY = BASE_DIR / "venv_312" / "Scripts" / "python.exe"
MONITOR_SCRIPT = BASE_DIR / "monitor.py"

ANSI_RE = re.compile(r"\x1b\[([0-9;]*)m")
ANSI_COLORS = {
    30: "#4b5563",
    31: "#ef4444",
    32: "#22c55e",
    33: "#eab308",
    34: "#3b82f6",
    35: "#c084fc",
    36: "#06b6d4",
    37: "#d7e0ea",
    90: "#64748b",
    91: "#f87171",
    92: "#4ade80",
    93: "#facc15",
    94: "#60a5fa",
    95: "#d8b4fe",
    96: "#22d3ee",
    97: "#f8fafc",
}

LANG_CONFIG = {
    "en": {
        "script": BASE_DIR / "viking_train_hub_en.py",
        "send": "Enter",
        "monitor": "Monitor (Logs)",
        "restart": "STOP / RESTART HUB",
        "buttons": [
            ("1. Select Template", "1"),
            ("2. Quick Setup", "2"),
            ("3. Edit Params", "3"),
            ("4. Save YAML", "4"),
            ("5. START TRAINING", "5"),
            ("6. Clean Folder", "6"),
            ("7. Load / Resume", "7"),
            ("8. Info", "8"),
            ("Yes (y)", "y"),
            ("No (n)", "n"),
            ("Enter", ""),
            ("Back (0)", "0"),
        ],
    },
    "ru": {
        "script": BASE_DIR / "viking_train_hub_ru.py",
        "send": "Ввод",
        "monitor": "Монитор (Логи)",
        "restart": "СТОП / ПЕРЕЗАПУСК",
        "buttons": [
            ("1. Выбрать шаблон", "1"),
            ("2. Быстрая настройка", "2"),
            ("3. Параметры", "3"),
            ("4. Сохранить YAML", "4"),
            ("5. СТАРТ ОБУЧЕНИЯ", "5"),
            ("6. Очистить папку", "6"),
            ("7. Загрузить / Продолжить", "7"),
            ("8. Инфо", "8"),
            ("Да (y)", "y"),
            ("Нет (n)", "n"),
            ("Enter", ""),
            ("Назад (0)", "0"),
        ],
    },
}


class OrakulShell(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Orakul Studio")

        icon_path = Path(getattr(sys, "_MEIPASS", BASE_DIR)) / "Orakul_Studio_0330.ico"
        if icon_path.exists():
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

        # Масштаб шрифтов (подбери 1.5 – 2.5 под свой монитор)
        self.tk.call("tk", "scaling", 2.0)

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = int(sw * 0.80)
        h = int(sh * 0.80)
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

        self.configure(bg="#2d445c")
        self.proc = None
        self.monitor_proc = None
        self.lang = "en"  # язык по умолчанию: "en" или "ru"
        self.btn_widgets = []
        self.active_btn = None
        self.cur_tag = None

        # Левая часть — терминал
        left = tk.Frame(self, bg="#47515c")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 4), pady=8)

        self.term = scrolledtext.ScrolledText(
            left,
            bg="#464c58",
            fg="#d7e0ea",
            insertbackground="#4c5c70",
            font=("Consolas", 10),
            wrap=tk.NONE,
            borderwidth=0,
            padx=10,
            pady=5,
        )
        self.term.pack(fill=tk.BOTH, expand=True)

        # Регистрируем теги цветов ANSI
        for code, color in ANSI_COLORS.items():
            self.term.tag_configure(f"ansi_{code}", foreground=color)

        # Строка ручного ввода
        inp_frame = tk.Frame(left, bg="#9e9e9e")
        inp_frame.pack(fill=tk.X, pady=(6, 0))
        self.entry = tk.Entry(
            inp_frame,
            bg="#616b75",
            fg="#ffffff",
            insertbackground="#9e9e9e",
            font=("Consolas", 10),
            relief=tk.RIDGE,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self.send_input())
        self.send_btn = tk.Button(
            inp_frame,
            text=LANG_CONFIG[self.lang]["send"],
            width=10,
            bg="#25476a",
            fg="#ffffff",
            activebackground="#354457",
            activeforeground="#9e9e9e",
            relief=tk.RIDGE,
            command=self.send_input,
        )
        self.send_btn.pack(side=tk.RIGHT, padx=(6, 0))

       # Правая колонка — переключатель языка и кнопки
        right = tk.Frame(self, bg="#464c58", width=340)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        right.pack_propagate(False)

        # Переключатель EN / RU
        lang_frame = tk.Frame(right, bg="#121418")
        lang_frame.pack(fill=tk.X, pady=(0, 8))
        self.lang_btns = {}
        for code, label in (("ru", "RU"), ("en", "EN")):
            b = tk.Button(
                lang_frame,
                text=label,
                command=lambda c=code: self.switch_lang(c),
                bg="#1f242c",
                fg="#ffffff",
                activebackground="#2f3846",
                activeforeground="#ffffff",
                relief=tk.FLAT,
                pady=6,
                font=("Segoe UI", 10, "bold"),
            )
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self.lang_btns[code] = b

        class SlantedButton(tk.Canvas):
            def __init__(self, parent, text, command=None, bg_parent="#464c58",
                         bg_fill="#696c72", fg="#ffffff", height=38, cut=10,
                         font=("Segoe UI", 10, "normal")):
                super().__init__(parent, height=height, bg=bg_parent,
                                 highlightthickness=0, bd=0, cursor="hand2")
                self.text = text
                self.command = command
                self.bg_fill = bg_fill
                self.fg = fg
                self.cut = cut
                self.font = font
                self.is_active = False

                self.bind("<Configure>", self._draw)
                self.bind("<Button-1>", lambda e: self.command() if self.command else None)

            def _draw(self, event=None):
                self.delete("all")
                w = max(self.winfo_width(), 40)
                h = max(self.winfo_height(), 24)
                c = min(self.cut, h // 2)
                pts = [c, 1, w - 1, 1, w - c - 1, h - 1, 1, h - 1]
                fill = "#1a5c38" if self.is_active else self.bg_fill
                self.create_polygon(pts, fill=fill, outline="#353b45", width=1)
                self.create_text(c + 12, h // 2, text=self.text, anchor="w",
                                 fill=self.fg, font=self.font)

            def configure(self, **kwargs):
                if "text" in kwargs:
                    self.text = kwargs.pop("text")
                if "bg" in kwargs:
                    color = kwargs.pop("bg")
                    self.is_active = (color == "#1a5c38")
                    if not self.is_active:
                        self.bg_fill = color
                if "font" in kwargs:
                    self.font = kwargs.pop("font")
                if kwargs:
                    super().configure(**kwargs)
                self._draw()

            config = configure

        # Основные кнопки действий
        for text, cmd in LANG_CONFIG[self.lang]["buttons"]:
            btn = SlantedButton(
                right,
                text=text,
                bg_parent="#464c58",
                bg_fill="#696c72",
                fg="#ffffff",
                height=38,
                cut=10,
                font=("Segoe UI", 10, "normal"),
            )
            btn.command = lambda c=cmd, b=btn: self.on_button_click(c, b)
            btn.pack(fill=tk.X, pady=3)
            self.btn_widgets.append(btn)

        self.restart_btn = tk.Button(
            right,
            text=LANG_CONFIG[self.lang]["restart"],
            command=self.restart_hub,
            bg="#7a2323",
            fg="#ffffff",
            activebackground="#962c2c",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            pady=8,
            font=("Segoe UI", 10, "bold"),
        )
        self.restart_btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        self.monitor_btn = tk.Button(
            right,
            text=LANG_CONFIG[self.lang]["monitor"],
            command=self.open_monitor,
            bg="#263b52",
            fg="#e4bb62",
            activebackground="#324e6b",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            pady=8,
            font=("Segoe UI", 10, "bold"),
        )
        self.monitor_btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        self.update_lang_ui()
        self.set_active_button(self.btn_widgets[0])
        self.start_hub()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_lang_ui(self):
        cfg = LANG_CONFIG[self.lang]
        for code, b in self.lang_btns.items():
            b.configure(bg="#2d5a88" if code == self.lang else "#1f242c")

        for btn, (text, _) in zip(self.btn_widgets, cfg["buttons"]):
            btn.configure(text=text)

        self.send_btn.configure(text=cfg["send"])
        self.monitor_btn.configure(text=cfg["monitor"])
        self.restart_btn.configure(text=cfg["restart"])

    def switch_lang(self, code: str):
        if code == self.lang:
            return
        self.lang = code
        self.update_lang_ui()
        self.set_active_button(self.btn_widgets[0])
        self.restart_hub()

    def set_active_button(self, btn):
        if self.active_btn is not None:
            self.active_btn.configure(bg="#1f242c", font=("Segoe UI", 10, "normal"))
        self.active_btn = btn
        btn.configure(bg="#1a5c38", font=("Segoe UI", 10, "bold"))

    def on_button_click(self, cmd: str, btn):
        self.set_active_button(btn)
        self.send_cmd(cmd)

    def open_monitor(self):
        if not MONITOR_SCRIPT.exists():
            self.append_text(f"\n[Monitor] Not found: {MONITOR_SCRIPT}\n")
            return
        if self.monitor_proc and self.monitor_proc.poll() is None:
            return

        logs = list(BASE_DIR.glob("log_*.txt"))
        cmd = [str(VENV_PY if VENV_PY.exists() else "python"), "-u", str(MONITOR_SCRIPT)]
        if logs:
            latest_log = max(logs, key=lambda f: f.stat().st_mtime)
            cmd.append(str(latest_log))
            self.append_text(f"\n[Monitor] Opening: {latest_log.name}\n")
        else:
            self.append_text("\n[Monitor] No log_*.txt found yet, waiting...\n")

        env = os.environ.copy()
        env.pop("TCL_LIBRARY", None)
        env.pop("TK_LIBRARY", None)
        env.pop("TCLLIBPATH", None)

        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.monitor_proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )

        def watch_monitor():
            proc = self.monitor_proc
            if not proc or not proc.stdout:
                return
            for line in proc.stdout:
                if line.strip():
                    self.after(0, self.append_text, f"[Monitor] {line}")

        threading.Thread(target=watch_monitor, daemon=True).start()

    def start_hub(self):
        py = str(VENV_PY if VENV_PY.exists() else "python")
        hub_script = LANG_CONFIG[self.lang]["script"]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["COLUMNS"] = "130"
        env["LINES"] = "45"

        boot = (
            "import runpy, sys; "
            "from rich.console import Console; "
            "_orig = Console.__init__; "
            "Console.__init__ = lambda self, *a, **k: _orig(self, *a, width=k.pop('width', 130), **k); "
            f"sys.argv = [{str(hub_script)!r}]; "
            f"runpy.run_path({str(hub_script)!r}, run_name='__main__')"
        )

        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

        self.proc = subprocess.Popen(
            [py, "-u", "-c", boot],
            cwd=str(BASE_DIR),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=creation_flags,
        )
        threading.Thread(target=self.read_loop, daemon=True).start()

    def read_loop(self):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while self.proc and self.proc.stdout:
            chunk = self.proc.stdout.read(1024)
            if not chunk:
                tail = decoder.decode(b"", final=True)
                if tail:
                    self.after(0, self.append_text, tail)
                break
            text = decoder.decode(chunk, final=False)
            if text:
                self.after(0, self.append_text, text)

    def _insert_ansi(self, chunk: str):
        pos = 0
        for m in ANSI_RE.finditer(chunk):
            if m.start() > pos:
                seg = chunk[pos:m.start()]
                if self.cur_tag:
                    self.term.insert(tk.END, seg, self.cur_tag)
                else:
                    self.term.insert(tk.END, seg)

            codes_str = m.group(1)
            codes = [int(c) for c in codes_str.split(";") if c.isdigit()] if codes_str else [0]
            for c in codes:
                if c == 0:
                    self.cur_tag = None
                elif c in ANSI_COLORS:
                    self.cur_tag = f"ansi_{c}"
            pos = m.end()

        if pos < len(chunk):
            seg = chunk[pos:]
            if self.cur_tag:
                self.term.insert(tk.END, seg, self.cur_tag)
            else:
                self.term.insert(tk.END, seg)

    def append_text(self, text: str):
        # Нормализуем переводы строк и обрабатываем \r (для tqdm) + ANSI-цвета
        text = text.replace("\r\n", "\n")
        parts = text.split("\r")
        if parts[0]:
            self._insert_ansi(parts[0])
        for part in parts[1:]:
            self.term.delete("end-1c linestart", "end-1c")
            if part:
                self._insert_ansi(part)
        self.term.see(tk.END)

    def send_cmd(self, cmd: str):
        if self.proc and self.proc.stdin and self.proc.poll() is None:
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8"))
                self.proc.stdin.flush()
                self.append_text(f"{cmd}\n")
            except Exception:
                pass

    def send_input(self):
        val = self.entry.get()
        self.entry.delete(0, tk.END)
        self.send_cmd(val)

    def restart_hub(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.term.delete("1.0", tk.END)
        self.cur_tag = None
        self.start_hub()

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.monitor_proc and self.monitor_proc.poll() is None:
            self.monitor_proc.terminate()
        self.destroy()


if __name__ == "__main__":
    OrakulShell().mainloop()