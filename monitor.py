import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('TkAgg')
matplotlib.rcParams['toolbar'] = 'None'

import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- НАСТРОЙКИ ---
BASE_DIR = Path(__file__).resolve().parent
UPDATE_MS = 3000  # Обновление каждые 3 секунды


def find_latest_log() -> Path | None:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if p.exists():
            return p
    logs = list(BASE_DIR.glob("log_*.txt"))
    if not logs:
        return None
    return max(logs, key=lambda f: f.stat().st_mtime)


# --- ИНИЦИАЛИЗАЦИЯ ОКНА ---
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(9, 4.5))

try:
    fig.canvas.manager.window.wm_title('Orakul Viking Monitor')
except Exception:
    pass

fig.patch.set_facecolor('#0B0F14')
ax.set_facecolor('#0B0F14')
plt.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.1)


def animate(i):
    log_path = find_latest_log()
    if log_path is None or not log_path.exists():
        ax.clear()
        ax.set_facecolor('#0B0F14')
        ax.set_title(" Orakul Viking Monitor  |  No log_*.txt found", color='#e4bb62', fontsize=10, loc='left', fontfamily='monospace', fontweight='bold')
        return

    try:
        content = log_path.read_text(encoding='utf-8', errors='ignore')
        found = re.findall(r'loss:\s*([0-9\.]+(?:e[-+]?\d+)?)', content, re.IGNORECASE)

        losses = []
        for x in found:
            try:
                v = float(x)
                if 0.0 < v < 4.0:
                    losses.append(v)
            except ValueError:
                pass
    except Exception as e:
        ax.clear()
        ax.set_facecolor('#0B0F14')
        ax.set_title(f" Orakul Viking Monitor  |  Read error: {e}", color='#e4bb62', fontsize=10, loc='left', fontfamily='monospace')
        return

    if losses:
        ax.clear()
        ax.set_facecolor('#0B0F14')

        steps = range(len(losses))

        # Экспоненциальное сглаживание (EMA)
        alpha = 0.04
        smoothed = []
        curr_ema = losses[0]
        for val in losses:
            curr_ema = alpha * val + (1 - alpha) * curr_ema
            smoothed.append(curr_ema)

        y_min = max(0, min(smoothed) * 0.85)
        y_max = max(smoothed) * 1.15
        ax.set_ylim(y_min, y_max)

        # 1. Сырые значения
        ax.plot(steps, losses, color='#e48a0c', alpha=0.12, linewidth=0.5)
        # 2. Кривая тренда
        ax.plot(steps, smoothed, color='#a1a1a1', linewidth=1.0)
        # 3. Заливка под графиком
        ax.fill_between(steps, smoothed, y_min, color='#00FFFF', alpha=0.06)

        ax.grid(True, alpha=0.08, color='#e4bb62', linestyle='--')

        title_text = (
            f" {log_path.name}  |  Step: {len(losses)}  |  "
            f"Loss: {losses[-1]:.4f}  |  EMA: {smoothed[-1]:.4f}"
        )
        ax.set_title(title_text, color='#e4bb62', fontsize=10, loc='left', fontfamily='monospace', fontweight='bold')

        for spine in ax.spines.values():
            spine.set_edgecolor('#1E293B')
            spine.set_linewidth(0.8)

        ax.tick_params(colors='#64748B', labelsize=8)
    else:
        ax.clear()
        ax.set_facecolor('#0B0F14')
        ax.set_title(f" {log_path.name}  |  Waiting for loss data...", color='#e4bb62', fontsize=10, loc='left', fontfamily='monospace', fontweight='bold')


# --- ЗАПУСК ---
ani = animation.FuncAnimation(fig, animate, interval=UPDATE_MS)
plt.show()