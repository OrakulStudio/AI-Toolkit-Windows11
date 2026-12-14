import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from pathlib import Path

ORAKUL_ONLY_KEYS = ("brain_path", "meta_train", "meta_lr", "svd_interval", "rank_gating")

def setup_optimizer_block(cfg: dict, template_path: str = "") -> dict:
    proc = cfg["config"]["process"][0]
    train_cfg = proc.setdefault("train", {})
    opt_params = train_cfg.setdefault("optimizer_params", {})
    model_cfg = proc.get("model", {})

    # Берём архитектуру из YAML (например, moss_image) или из имени шаблона (Moss.yaml -> moss)
    arch = model_cfg.get("arch") or Path(template_path).stem.lower() or "default"

    print("\nОптимизатор:")
    print("  1. Orakul (стратегия + bf16)")
    print("  2. AdamW8bit (стандартный, без мозга)")
    choice = input("Выбор [1]: ").strip() or "1"

    if choice == "1":
        train_cfg["optimizer"] = "orakul"

        # Создаём отдельную папку для мозгов конкретной модели
        brain_dir = Path("viking_train") / "brains" / arch
        brain_dir.mkdir(parents=True, exist_ok=True)

        brains = sorted(brain_dir.glob("*.safetensors"))
        if brains:
            print(f"\nСтратегии для [{arch}]:")
            for idx, f in enumerate(brains, 1):
                print(f"  {idx}. {f.name}")
            print("  0. Создать новый файл стратегии")
            b_sel = input("Выберите стратегию [1]: ").strip() or "1"
            if b_sel == "0":
                new_name = input("Имя файла (без .safetensors): ").strip() or "orakul_meta_v1"
                brain_file = brain_dir / f"{new_name}.safetensors"
            else:
                brain_file = brains[int(b_sel) - 1]
        else:
            brain_file = brain_dir / "orakul_meta_v1.safetensors"
            print(f"\nСоздана папка: {brain_dir}")
            print(f"Файл стратегии: {brain_file.name}")

        meta_ans = input("Обучать мозг в этом прогоне? [д/н] (Enter = н): ").strip().lower()
        opt_params["brain_path"] = brain_file.as_posix()
        opt_params["meta_train"] = meta_ans in ("д", "да", "y", "yes")
    else:
        train_cfg["optimizer"] = "adamw8bit"
        # Полностью удаляем параметры Orakul из словаря перед записью в YAML
        for key in ORAKUL_ONLY_KEYS:
            opt_params.pop(key, None)
            train_cfg.pop(key, None)

    return cfg

console = Console()

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "viking_train"
TEMPLATE_DIR = TRAIN_DIR / "templates"
BRAINS_DIR = TRAIN_DIR / "brains"
DEFAULT_BRAIN_REL = "viking_train/brains/orakul_meta_v1.safetensors"
LAST_CONFIG_FILE = TRAIN_DIR / "last_config.txt"
TRAIN_RUNNER_SCRIPT = BASE_DIR / "run.py"
BORDER_STYLE = "bright_black"


def _build_template_yaml(
    name: str,
    name_or_path: str,
    arch: str,
    *,
    linear: int = 128,
    alpha: int = 64,
    lr: float = 0.0002,
    optimizer: str = "adamw8bit",
    meta_controller_path: str = DEFAULT_BRAIN_REL,
    meta_train: bool = True,
    steps: int = 2000,
    resolution: int = 1024,
    num_frames: int = 1,
    quantize: bool = True,
    qtype: str = "bf8",
    quantize_te: bool = True,
    qtype_te: str = "bf8",
    layer_offloading: bool = True,
    te_offload: float = 0.75,
    tr_offload: float = 0.75,
    low_vram: bool = False,
) -> str:
    data = {
        "job": "extension",
        "config": {
            "name": name,
            "process": [
                {
                    "type": "diffusion_trainer",
                    "training_folder": r"D:\AI_Models\ai-toolkit\output",
                    "device": "cuda",
                    "trigger_word": name,
                    "performance_log_every": 10,
                    "network": {
                        "type": "lora",
                        "linear": linear,
                        "linear_alpha": alpha,
                        "conv": 32,
                        "conv_alpha": 64,
                        "lokr_full_rank": True,
                        "lokr_factor": -1,
                        "network_kwargs": {"ignore_if_contains": []},
                    },
                    "save": {
                        "dtype": "bf16",
                        "save_every": 500,
                        "max_step_saves_to_keep": 4,
                        "save_format": "diffusers",
                        "push_to_hub": False,
                    },
                    "datasets": [
                        {
                            "folder_path": r"D:\AI_Models\datasets\zavadskydarius",
                            "mask_path": None,
                            "mask_min_value": 0.1,
                            "default_caption": "",
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "cache_latents_to_disk": False,
                            "is_reg": False,
                            "network_weight": 1,
                            "resolution": [resolution],
                            "controls": [],
                            "shrink_video_to_frames": True,
                            "num_frames": num_frames,
                            "flip_x": False,
                            "flip_y": False,
                            "num_repeats": 1,
                            "control_path_1": None,
                            "control_path_2": None,
                            "control_path_3": None,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "bypass_guidance_embedding": False,
                        "steps": steps,
                        "gradient_accumulation": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "timestep_type": "weighted",
                        "content_or_style": "balanced",
                        "optimizer_params": {"weight_decay": 0.0001},
                        "unload_text_encoder": True,
                        "cache_text_embeddings": False,
                        "lr": lr,
                        "ema_config": {"use_ema": False, "ema_decay": 0.99},
                        "skip_first_sample": True,
                        "force_first_sample": False,
                        "disable_sampling": True,
                        "dtype": "bf16",
                        "diff_output_preservation": False,
                        "diff_output_preservation_multiplier": 1,
                        "diff_output_preservation_class": "person",
                        "switch_boundary_every": 1,
                        "loss_type": "mse",
                    },
                    "logging": {
                        "log_every": 1,
                        "use_ui_logger": False,
                    },
                    "model": {
                        "name_or_path": name_or_path,
                        "quantize": quantize,
                        "qtype": qtype,
                        "quantize_te": quantize_te,
                        "qtype_te": qtype_te,
                        "arch": arch,
                        "low_vram": low_vram,
                        "model_kwargs": {"match_target_res": False},
                        "layer_offloading": layer_offloading,
                        "layer_offloading_text_encoder_percent": te_offload,
                        "layer_offloading_transformer_percent": tr_offload,
                    },
                }
            ],
        },
        "meta": {"name": name, "version": "1.0"},
    }
    train = data["config"]["process"][0]["train"]
    opt_params = train.setdefault("optimizer_params", {})
    opt_name = str(train.get("optimizer", "")).lower()

    if "orakul" not in opt_name:
        for k in ("brain_path", "meta_train", "meta_lr", "svd_interval", "rank_gating"):
            opt_params.pop(k, None)
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        brain_dir = os.path.join(base_dir, "viking_train", "brains", arch)
        os.makedirs(brain_dir, exist_ok=True)
        old_path = opt_params.get("brain_path") or "orakul_meta_v1.safetensors"
        brain_filename = os.path.basename(old_path)
        opt_params["brain_path"] = f"viking_train/brains/{arch}/{brain_filename}"
    
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


MODEL_SPECS = [
    ("Chroma.yaml", "Chroma", "lodestones/Chroma", "chroma", {}),
    ("Chroma-Radiance.yaml", "Chroma-Radiance", "lodestones/Chroma-Radiance", "chroma_radiance", {}),
    ("HiDream.yaml", "HiDream", "HiDream-ai/HiDream-I1-Full", "hidream", {}),
    ("HiDream-E1.yaml", "HiDream-E1", "HiDream-ai/HiDream-E1-Full", "hidream_e1", {}),
    ("F-Lite.yaml", "F-Lite", "Freepik/F-Lite", "f_light", {}),
    ("OmniGen2.yaml", "OmniGen2", "OmniGen2/OmniGen2", "omnigen2", {}),
    ("FLUX.1-Kontext-dev.yaml", "FLUX.1-Kontext-dev", "black-forest-labs/FLUX.1-Kontext-dev", "flux_kontext", {}),
    ("wan22_5b.yaml", "Wan2.2-5B", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan22_5b", {"num_frames": 41, "resolution": 768}),
    ("wan22_14b_i2v.yaml", "Wan2.2-14B-I2V", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "wan22_14b_i2v", {"num_frames": 41, "resolution": 768}),
    ("wan22_14b.yaml", "Wan2.2-14B", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan22_14b", {"num_frames": 41, "resolution": 768}),
    ("Qwen-Image.yaml", "Qwen-Image", "Qwen/Qwen-Image", "qwen_image", {}),
    ("Qwen-Image-Edit.yaml", "Qwen-Image-Edit", "Qwen/Qwen-Image-Edit", "qwen_image_edit", {}),
    ("Qwen-Image-Edit-Plus.yaml", "Qwen-Image-Edit-Plus", "Qwen/Qwen-Image-Edit-2509", "qwen_image_edit_plus", {}),
    ("Qwen-image2.yaml", "Qwen-image2", "Qwen/Qwen-Image-2", "qwen_image_2", {}),
    ("FLUX.2-dev.yaml", "FLUX.2-dev", "black-forest-labs/FLUX.2-dev", "flux2", {}),
    ("Z-Image.yaml", "Z-Image", "Tongyi-MAI/Z-Image-Turbo", "zimage", {}),
    ("LTX2.yaml", "LTX2", "Lightricks/LTX-2", "ltx2", {"num_frames": 41, "resolution": 768}),
    ("FLUX.2-klein-4B.yaml", "FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-base-4B", "flux2_klein_4b", {}),
    ("FLUX.2-klein-9B.yaml", "FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-base-9B", "flux2_klein_9b", {}),
    ("Flux3-klein-base.yaml", "Flux3-klein-base", "black-forest-labs/FLUX.3-klein-base", "flux3", {}),
    ("Moss.yaml", "Moss", "OpenMOSS-Team/MOSS-Image-Base", "moss_image", {}),
]


def _safe_int(val, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def sanitize_name(raw: str) -> str:
    cleaned = raw.strip().strip('"').strip("'")
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or "Custom_LoRA"


def clean_dropped_path(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("& "):
        cleaned = cleaned[2:].strip()
    return cleaned.strip('"').strip("'").strip()


def parse_bool(val: str, default: bool) -> bool:
    v = val.strip().lower()
    if not v:
        return default
    if v in ("1", "y", "yes", "true", "on", "да", "д", "йес"):
        return True
    if v in ("0", "n", "no", "false", "off", "нет", "н", "ноу", "не"):
        return False
    return default


def save_last_config(yaml_path: Path):
    try:
        TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        LAST_CONFIG_FILE.write_text(str(yaml_path.resolve()), encoding="utf-8")
    except Exception:
        pass


def load_last_config() -> Path | None:
    if not LAST_CONFIG_FILE.exists():
        return None
    try:
        raw = LAST_CONFIG_FILE.read_text(encoding="utf-8").strip()
        if raw:
            p = Path(raw)
            if p.exists():
                return p
    except Exception:
        pass
    return None


def ensure_dirs_and_templates():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    BRAINS_DIR.mkdir(parents=True, exist_ok=True)

    readme = TEMPLATE_DIR / "DO_NOT_TOUCH_TEMPLATES.txt"
    if not readme.exists():
        readme.write_text(
            "Базовые YAML-шаблоны. Не правьте руками без необходимости.\n",
            encoding="utf-8",
        )

    existing_lower = {
        p.name.lower()
        for p in list(TEMPLATE_DIR.glob("*.yaml")) + list(TEMPLATE_DIR.glob("*.yml"))
    }
    for filename, name, name_or_path, arch, extra in MODEL_SPECS:
        if filename.lower() in existing_lower:
            continue
        tpl_path = TEMPLATE_DIR / filename
        tpl_path.write_text(
            _build_template_yaml(name, name_or_path, arch, **extra),
            encoding="utf-8",
        )


def discover_templates() -> list[Path]:
    ensure_dirs_and_templates()
    files = list(TEMPLATE_DIR.glob("*.yaml")) + list(TEMPLATE_DIR.glob("*.yml"))
    return sorted(files, key=lambda p: p.name.lower())


def clear_screen():
    console.clear()


def print_header():
    console.print(
        Panel(
            "ORAKUL STUDIO - AI DATASET & MODEL MULTITOOL",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )


def build_session_state(tpl_path: Path) -> dict:
    data = yaml.safe_load(tpl_path.read_text(encoding="utf-8")) or {}
    cfg = data.get("config") or {}
    proc = (cfg.get("process") or [{}])[0] or {}
    net = proc.get("network") or {}
    save = proc.get("save") or cfg.get("save") or {}
    ds = (proc.get("datasets") or [{}])[0] or {}
    train = proc.get("train") or {}
    opt_params = train.get("optimizer_params") or {}
    model = proc.get("model") or cfg.get("model") or {}

    res_list = ds.get("resolution") or [1024]
    if isinstance(res_list, int):
        res_list = [res_list]
    elif not isinstance(res_list, list) or not res_list:
        res_list = [1024]

    base_name = str(cfg.get("name") or proc.get("trigger_word") or tpl_path.stem)
    linear = _safe_int(net.get("linear"), 128)

    return {
        "template_path": tpl_path,
        "raw_data": data,
        "arch": str(model.get("arch") or "unknown"),
        "name_or_path": str(model.get("name_or_path") or ""),
        "name": base_name,
        "linear": linear,
        "alpha": 64,
        "save_every": _safe_int(save.get("save_every"), 500),
        "max_step_saves_to_keep": _safe_int(save.get("max_step_saves_to_keep"), 4),
        "folder_path": str(ds.get("folder_path") or ""),
        "cache_latents_to_disk": bool(ds.get("cache_latents_to_disk", False)),
        "resolution": res_list,
        "steps": _safe_int(train.get("steps"), 2000),
        "train_text_encoder": bool(train.get("train_text_encoder", False)),
        "optimizer": str(train.get("optimizer") or "adamw8bit"),
        "meta_controller_path": str(
            opt_params.get("brain_path")
            or opt_params.get("meta_controller_path")
            or f"viking_train/brains/{model.get('arch') or 'unknown'}/orakul_meta_v1.safetensors"
        ),
        "meta_train": bool(opt_params.get("meta_train", True)),
        "unload_text_encoder": bool(train.get("unload_text_encoder", True)),
        "lr": _safe_float(train.get("lr"), 0.0002),
        "quantize": bool(model.get("quantize", True)),
        "quantize_te": bool(model.get("quantize_te", True)),
        "low_vram": bool(model.get("low_vram", False)),
        "layer_offloading": bool(model.get("layer_offloading", True)),
        "te_offload_pct": _safe_float(model.get("layer_offloading_text_encoder_percent"), 0.75),
        "tr_offload_pct": _safe_float(model.get("layer_offloading_transformer_percent"), 0.75),
    }


def apply_state_to_yaml(state: dict) -> Path:
    data = state["raw_data"]
    ident = state["name"]

    data.setdefault("job", "extension")
    cfg = data.setdefault("config", {})
    cfg["name"] = ident

    procs = cfg.setdefault("process", [{}])
    if not procs:
        procs.append({"type": "diffusion_trainer"})
    proc = procs[0]
    proc["trigger_word"] = ident

    net = proc.setdefault("network", {})
    net["linear"] = int(state["linear"])
    net["linear_alpha"] = state["alpha"]

    save = proc.setdefault("save", {})
    if "save" in cfg and isinstance(cfg["save"], dict):
        proc["save"] = {**cfg.pop("save"), **save}
        save = proc["save"]
    save["save_every"] = int(state["save_every"])
    save["max_step_saves_to_keep"] = int(state["max_step_saves_to_keep"])

    datasets = proc.setdefault("datasets", [{}])
    if not datasets:
        datasets.append({})
    ds = datasets[0]
    ds["folder_path"] = state["folder_path"]
    ds["cache_latents_to_disk"] = bool(state["cache_latents_to_disk"])
    ds["resolution"] = list(state["resolution"])

    train = proc.setdefault("train", {})
    train["steps"] = int(state["steps"])
    train["train_text_encoder"] = bool(state["train_text_encoder"])
    train["optimizer"] = state["optimizer"]
    train["unload_text_encoder"] = bool(state["unload_text_encoder"])
    train["lr"] = float(state["lr"])

    opt_params = dict(train.get("optimizer_params") or {})
    if "orakul" in str(state["optimizer"]).lower():
        arch_dir = BRAINS_DIR / state["arch"]
        arch_dir.mkdir(parents=True, exist_ok=True)
        brain_name = Path(state["meta_controller_path"]).name or "orakul_meta_v1.safetensors"
        rel_brain = f"viking_train/brains/{state['arch']}/{brain_name}"
        state["meta_controller_path"] = rel_brain
        opt_params["meta_controller_path"] = rel_brain
        opt_params["meta_train"] = bool(state["meta_train"])
        opt_params.setdefault("meta_warmup_steps", 100)
        opt_params.setdefault("meta_save_every", 250)
        opt_params.pop("brain_path", None)
    else:
        for k in (
            "brain_path",
            "meta_controller_path",
            "meta_train",
            "meta_lr",
            "svd_interval",
            "rank_gating",
            "meta_warmup_steps",
            "meta_save_every",
        ):
            opt_params.pop(k, None)
    train["optimizer_params"] = opt_params

    model = proc.setdefault("model", {})
    if "model" in cfg and isinstance(cfg["model"], dict):
        proc["model"] = {**cfg.pop("model"), **model}
        model = proc["model"]
    model["quantize"] = bool(state["quantize"])
    model["quantize_te"] = bool(state["quantize_te"])
    model["low_vram"] = bool(state["low_vram"])
    model["layer_offloading"] = bool(state["layer_offloading"])
    model["layer_offloading_text_encoder_percent"] = float(state["te_offload_pct"])
    model["layer_offloading_transformer_percent"] = float(state["tr_offload_pct"])

    meta = data.setdefault("meta", {})
    meta["name"] = ident
    meta.setdefault("version", "1.0")

    out_file = TRAIN_DIR / f"{ident}.yaml"
    out_file.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_last_config(out_file)
    return out_file


def _ask_required_int(label: str, error_msg: str) -> int:
    while True:
        raw = Prompt.ask(label).strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        console.print(f"[red]{error_msg}[/red]")


def quick_wizard(state: dict):
    clear_screen()
    print_header()
    console.print(
        Panel(
            f"Шаблон      : [bold white]{state['template_path'].name}[/bold white]  |  "
            f"Архитектура: [white]{state['arch']}[/white]\n"
            f"Модель      : [dim]{state['name_or_path']}[/dim]\n"
            "[dim]Имя синхронизируется в файл, config.name, trigger_word и meta.name[/dim]",
            title="БЫСТРАЯ НАСТРОЙКА",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )

    raw_name = Prompt.ask("[1] Имя LoRA и триггер-слово", default=state["name"]).strip()
    if raw_name:
        state["name"] = sanitize_name(raw_name)

    raw_path = Prompt.ask("[5] Перетащи папку с датасетом", default=state["folder_path"]).strip()
    if raw_path:
        state["folder_path"] = clean_dropped_path(raw_path)

    raw_cache = Prompt.ask(
        "[17] Кэшировать латенты на диск (cache_latents_to_disk) (д/н)",
        default="д" if state["cache_latents_to_disk"] else "н",
    ).strip()
    state["cache_latents_to_disk"] = parse_bool(raw_cache, state["cache_latents_to_disk"])

    console.print("[dim][6] Разрешение: [1] 512 | [2] 768 | [3] 1024 | [4] 1536 | [5] 2048 | своё число[/dim]")
    res_map = {"1": 512, "2": 768, "3": 1024, "4": 1536, "5": 2048}
    raw_res = Prompt.ask("    Размер датасета", default=str(state["resolution"][0])).strip()
    if raw_res in res_map:
        state["resolution"] = [res_map[raw_res]]
    elif raw_res.isdigit():
        state["resolution"] = [int(raw_res)]

    raw_rank = Prompt.ask("[2] Ранг / linear (альфа авто)", default=str(state["linear"])).strip()
    if raw_rank.isdigit():
        state["linear"] = int(raw_rank)

    state["steps"] = _ask_required_int(
        "[7] Всего шагов обучения (steps)",
        "Введи целое число больше 0 — без умолчаний.",
    )
    state["save_every"] = _ask_required_int(
        "[3] Сохранять чекпоинт каждые N шагов (save_every)",
        "Введи целое число больше 0 — без умолчаний.",
    )
    state["max_step_saves_to_keep"] = _ask_required_int(
        "[4] Сколько чекпоинтов хранить (max_step_saves_to_keep)",
        "Введи целое число больше 0 — без умолчаний.",
    )

    console.print(
        "[dim][8] Оптимизатор: [1] adamw8bit | [2] adam8bit | [3] adafactor | [4] automagic | [5] prodigy_8bit | [6] orakul | свой[/dim]"
    )
    opt_map = {
        "1": "adamw8bit",
        "2": "adam8bit",
        "3": "adafactor",
        "4": "automagic",
        "5": "prodigy_8bit",
        "6": "orakul",
    }
    raw_opt = Prompt.ask("    Оптимизатор", default=state["optimizer"]).strip()
    if raw_opt in opt_map:
        state["optimizer"] = opt_map[raw_opt]
    elif raw_opt:
        state["optimizer"] = raw_opt

    if "orakul" in str(state["optimizer"]).lower():
        arch_dir = BRAINS_DIR / state["arch"]
        arch_dir.mkdir(parents=True, exist_ok=True)
        cur_name = Path(state["meta_controller_path"]).name or "orakul_meta_v1.safetensors"
        default_brain = f"viking_train/brains/{state['arch']}/{cur_name}"
        raw_mc = Prompt.ask(
            f"    Путь к стратегии мозга [{state['arch']}]",
            default=default_brain,
        ).strip()
        if raw_mc:
            state["meta_controller_path"] = clean_dropped_path(raw_mc)
        else:
            state["meta_controller_path"] = default_brain
        raw_mt = Prompt.ask(
            "    Обучать мозг в этом прогоне (meta_train) (д/н)",
            default="д" if state["meta_train"] else "н",
        ).strip()
        state["meta_train"] = parse_bool(raw_mt, state["meta_train"])

    raw_lr = Prompt.ask("[10] Скорость обучения (LR)", default=str(state["lr"])).strip()
    try:
        if raw_lr:
            state["lr"] = float(raw_lr)
    except ValueError:
        pass

    raw_q = Prompt.ask(
        "[11/12] Квантовать модель и текстовый энкодер (д/н)",
        default="д" if state["quantize"] else "н",
    ).strip()
    q_val = parse_bool(raw_q, state["quantize"])
    state["quantize"] = q_val
    state["quantize_te"] = q_val
    
    raw_tte = Prompt.ask(
        "[18] Обучать текстовый энкодер (train_text_encoder) (д/н)",
        default="д" if state["train_text_encoder"] else "н",
    ).strip()
    state["train_text_encoder"] = parse_bool(raw_tte, state["train_text_encoder"])
    state["unload_text_encoder"] = not state["train_text_encoder"]

    raw_low_vram = Prompt.ask(
        "[13] Режим малой VRAM / low_vram (д/н)",
        default="д" if state["low_vram"] else "н",
    ).strip()
    state["low_vram"] = parse_bool(raw_low_vram, state["low_vram"])

    raw_off = Prompt.ask(
        "[14] Выгрузка слоёв в RAM / layer offloading (д/н)",
        default="д" if state["layer_offloading"] else "н",
    ).strip()
    state["layer_offloading"] = parse_bool(raw_off, state["layer_offloading"])

    if state["layer_offloading"]:
        while True:
            raw_pct = Prompt.ask(
                "[15/16] Процент выгрузки для TE и трансформера (0.0 - 1.0)",
                default=str(state["te_offload_pct"]),
            ).strip().replace(",", ".")
            try:
                pct = float(raw_pct)
                if 0.0 <= pct <= 1.0:
                    state["te_offload_pct"] = pct
                    state["tr_offload_pct"] = pct
                    break
                console.print("[red]Значение должно быть от 0.0 до 1.0.[/red]")
            except ValueError:
                console.print("[red]Введи корректное число (например, 0.75).[/red]")
    else:
        state["te_offload_pct"] = 1
        state["tr_offload_pct"] = 1   

    out_file = apply_state_to_yaml(state)
    offload_str = f"Да ({state['tr_offload_pct']})" if state["layer_offloading"] else "Нет"
    console.print(
        Panel(
            f"Конфиг сохранён : [bold green]{out_file}[/bold green]\n"
            f"Датасет         : [white]{state['folder_path']}[/white]  |  Размер: {state['resolution']}\n"
            f"Ранг / Альфа    : {state['linear']} / {state['alpha']}  |  LR: {state['lr']}  |  Opt: {state['optimizer']}\n"
            f"Шаги / Save     : {state['steps']}  |  каждые {state['save_every']} (хранить {state['max_step_saves_to_keep']})\n"
            f"Cache Latents   : {'Да' if state['cache_latents_to_disk'] else 'Нет'}  |  "
            f"Quantize: {'Да' if state['quantize'] else 'Нет'}\n"
            f"Low VRAM        : {'Да' if state['low_vram'] else 'Нет'}  |  "
            f"Offload: {offload_str}",
            title="НАСТРОЙКА ЗАВЕРШЕНА",
            box=box.ROUNDED,
            border_style="green",
        )
    )
    start_now = Prompt.ask("Настройка завершена. Запускаем обучение? (д/н)", default="д").strip()
    if parse_bool(start_now, True):
        launch_training(state)


def edit_params_menu(state: dict):
    while True:
        clear_screen()
        print_header()
        table = Table(box=box.SIMPLE_HEAD, expand=True)
        table.add_column("CMD", justify="right", style="white", width=5)
        table.add_column("ПАРАМЕТР", style="bold white", ratio=2)
        table.add_column("ЗНАЧЕНИЕ", style="dim white", ratio=2)

        rows = [
            ("1", "Имя и триггер (name / trigger_word)", state["name"]),
            ("2", "Ранг сети (linear)", f"{state['linear']} (альфа={state['alpha']})"),
            ("3", "Сохранять каждые N шагов (save_every)", str(state["save_every"])),
            ("4", "Сколько чекпоинтов хранить", str(state["max_step_saves_to_keep"])),
            ("5", "Папка датасета (folder_path)", state["folder_path"]),
            ("6", "Разрешение (resolution)", str(state["resolution"])),
            ("7", "Всего шагов (steps)", str(state["steps"])),
            ("8", "Оптимизатор (optimizer)", state["optimizer"]),
            ("9", "Выгружать текст-энкодер", "Да" if state["unload_text_encoder"] else "Нет"),
            ("10", "Скорость обучения (lr)", str(state["lr"])),
            ("11", "Квантование модели (quantize)", "Да" if state["quantize"] else "Нет"),
            ("12", "Квантование энкодера (quantize_te)", "Да" if state["quantize_te"] else "Нет"),
            ("13", "Режим малой VRAM (low_vram)", "Да" if state["low_vram"] else "Нет"),
            ("14", "Выгрузка слоёв (layer_offloading)", "Да" if state["layer_offloading"] else "Нет"),
            ("15", "Процент выгрузки TE", str(state["te_offload_pct"])),
            ("16", "Процент выгрузки трансформера", str(state["tr_offload_pct"])),
            ("17", "Кэш латентов на диск (cache_latents_to_disk)", "Да" if state["cache_latents_to_disk"] else "Нет"),
            ("18", "Обучать текст-энкодер (train_text_encoder)", "Да" if state["train_text_encoder"] else "Нет"),
        ]
        for r in rows:
            table.add_row(*r)

        console.print(
            Panel(
                table,
                title=f"17 ПАРАМЕТРОВ — {state['name']}.yaml ({state['arch']})",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        console.print(
            Panel(
                "Действия: [1-17] Изменить | [A] Пересчитать альфу | [0] Назад",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        choice = Prompt.ask("> Выбор", default="0").strip().lower()

        if choice == "0":
            return
        
        if not choice.isdigit():
            continue

        idx = int(choice)
        if idx == 1:
            v = Prompt.ask("Новое имя / триггер", default=state["name"]).strip()
            if v:
                state["name"] = sanitize_name(v)
        elif idx == 2:
            v = Prompt.ask("Новый ранг (linear)", default=str(state["linear"])).strip()
            if v.isdigit():
                state["linear"] = int(v)
                
        elif idx == 3:
            v = Prompt.ask("Сохранять каждые N шагов", default=str(state["save_every"])).strip()
            if v.isdigit():
                state["save_every"] = int(v)
        elif idx == 4:
            v = Prompt.ask("Сколько чекпоинтов хранить", default=str(state["max_step_saves_to_keep"])).strip()
            if v.isdigit():
                state["max_step_saves_to_keep"] = int(v)
        elif idx == 5:
            v = Prompt.ask("Перетащи папку с датасетом", default=state["folder_path"]).strip()
            if v:
                state["folder_path"] = clean_dropped_path(v)
        elif idx == 6:
            v = Prompt.ask("Разрешение (напр. 1024 или 512, 1024, 2048)", default=str(state["resolution"][0])).strip()
            if v:
                parts = [int(x.strip()) for x in v.replace(";", ",").split(",") if x.strip().isdigit()]
                if parts:
                    state["resolution"] = parts
        elif idx == 7:
            v = Prompt.ask("Количество шагов", default=str(state["steps"])).strip()
            if v.isdigit():
                state["steps"] = int(v)
        elif idx == 8:
            console.print("[dim][1] adamw8bit | [2] adam8bit | [3] adafactor | [4] automagic | [5] prodigy_8bit | [6] orakul | свой[/dim]")
            opt_map = {"1": "adamw8bit", "2": "adam8bit", "3": "adafactor", "4": "automagic", "5": "prodigy_8bit", "6": "orakul"}
            v = Prompt.ask("Оптимизатор", default=state["optimizer"]).strip()
            if v in opt_map:
                state["optimizer"] = opt_map[v]
            elif v:
                state["optimizer"] = v
            if "orakul" in str(state["optimizer"]).lower():
                arch_dir = BRAINS_DIR / state["arch"]
                arch_dir.mkdir(parents=True, exist_ok=True)
                cur_name = Path(state["meta_controller_path"]).name or "orakul_meta_v1.safetensors"
                default_brain = f"viking_train/brains/{state['arch']}/{cur_name}"
                mc = Prompt.ask(f"Путь к стратегии мозга [{state['arch']}]", default=default_brain).strip()
                state["meta_controller_path"] = clean_dropped_path(mc) if mc else default_brain
                mt = Prompt.ask("Обучать мозг в этом прогоне (meta_train) (д/н)", default="д" if state["meta_train"] else "н")
                state["meta_train"] = parse_bool(mt, state["meta_train"])
        elif idx == 9:
            v = Prompt.ask("Выгружать текст-энкодер (д/н)", default="д" if state["unload_text_encoder"] else "н")
            state["unload_text_encoder"] = parse_bool(v, state["unload_text_encoder"])
        elif idx == 10:
            v = Prompt.ask("Скорость обучения (lr)", default=str(state["lr"])).strip()
            try:
                if v:
                    state["lr"] = float(v)
            except ValueError:
                pass
        elif idx == 11:
            v = Prompt.ask("Квантовать модель (д/н)", default="д" if state["quantize"] else "н")
            state["quantize"] = parse_bool(v, state["quantize"])
        elif idx == 12:
            v = Prompt.ask("Квантовать текст-энкодер (д/н)", default="д" if state["quantize_te"] else "н")
            state["quantize_te"] = parse_bool(v, state["quantize_te"])
        elif idx == 13:
            v = Prompt.ask("Режим малой VRAM (д/н)", default="д" if state["low_vram"] else "н")
            state["low_vram"] = parse_bool(v, state["low_vram"])
        elif idx == 14:
            v = Prompt.ask("Выгрузка слоёв в RAM (д/н)", default="д" if state["layer_offloading"] else "н")
            state["layer_offloading"] = parse_bool(v, state["layer_offloading"])
            if not state["layer_offloading"]:
                state["te_offload_pct"] = 1
                state["tr_offload_pct"] = 1
        elif idx == 15:
            v = Prompt.ask("Процент выгрузки TE (0.0 - 1.0)", default=str(state["te_offload_pct"])).strip().replace(",", ".")
            try:
                if v:
                    state["te_offload_pct"] = float(v)
            except ValueError:
                pass
        elif idx == 16:
            v = Prompt.ask("Процент выгрузки трансформера (0.0 - 1.0)", default=str(state["tr_offload_pct"])).strip().replace(",", ".")
            try:
                if v:
                    state["tr_offload_pct"] = float(v)
            except ValueError:
                pass
        elif idx == 18:
            v = Prompt.ask("Обучать текстовый энкодер (д/н)", default="д" if state["train_text_encoder"] else "н")
            state["train_text_encoder"] = parse_bool(v, state["train_text_encoder"])
            state["unload_text_encoder"] = not state["train_text_encoder"]


def launch_training(state: dict):
    out_yaml = apply_state_to_yaml(state)
    ident = state["name"]
    rel_yaml = out_yaml.relative_to(BASE_DIR).as_posix()
    log_file = BASE_DIR / f"log_{ident}.txt"

    clear_screen()
    print_header()
    console.print(
        Panel(
            f"Команда     : [white]python {TRAIN_RUNNER_SCRIPT.name} {rel_yaml} 2>&1 | tee \"{log_file.name}\"[/white]\n"
            f"Архитектура : [white]{state['arch']}[/white]  |  Модель: [dim]{state['name_or_path']}[/dim]\n"
            f"Имя         : [bold green]{ident}[/bold green]  |  Ранг/Альфа: {state['linear']}/{state['alpha']}  |  LR: {state['lr']}",
            title="ЗАПУСК ОБУЧЕНИЯ",
            box=box.ROUNDED,
            border_style="green",
        )
    )

    if not TRAIN_RUNNER_SCRIPT.exists():
        console.print(f"[red]Не найден скрипт запуска:[/red] {TRAIN_RUNNER_SCRIPT}")
        Prompt.ask("Нажмите Enter", default="")
        return

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [sys.executable, "-u", TRAIN_RUNNER_SCRIPT.name, rel_yaml]
    rc = -1
    try:
        with log_file.open("wb") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            out_buf = getattr(sys.stdout, "buffer", None)
            while True:
                chunk = os.read(fd, 1024)
                if not chunk:
                    break
                if out_buf is not None:
                    out_buf.write(chunk)
                    out_buf.flush()
                else:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                lf.write(chunk)
                lf.flush()
            rc = proc.wait()
    except Exception as exc:
        console.print(f"\n[red]Ошибка запуска:[/red] {exc}")

    if rc == 0:
        console.print(f"\n[bold green]Обучение завершено (код 0). Лог: {log_file.name}[/bold green]")
    else:
        console.print(f"\n[bold red]Процесс завершился с кодом {rc}. Проверь {log_file.name}[/bold red]")

    Prompt.ask("\nНажмите Enter", default="")


def clean_viking_train_folder():
    clear_screen()
    print_header()
    console.print(
        Panel(
            f"Папка: [white]{TRAIN_DIR}[/white]\n\n"
            "[1] Удалить только сгенерированные .yaml (шаблоны останутся)\n"
            "[2] Сбросить всю папку и восстановить 21 базовый шаблон\n"
            "[0] Отмена",
            title="ОЧИСТКА VIKING_TRAIN",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    choice = Prompt.ask("> Выбор", default="0").strip()

    if choice == "1":
        removed = 0
        for yml in TRAIN_DIR.glob("*.yaml"):
            yml.unlink(missing_ok=True)
            removed += 1
        LAST_CONFIG_FILE.unlink(missing_ok=True)
        console.print(f"Удалено конфигов: {removed}")
        Prompt.ask("Нажмите Enter", default="")
    elif choice == "2":
        for item in TRAIN_DIR.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        ensure_dirs_and_templates()
        console.print("Папка очищена, базовые шаблоны восстановлены.")
        Prompt.ask("Нажмите Enter", default="")


def load_saved_config_menu(current_state: dict) -> dict:
    clear_screen()
    print_header()
    saved_files = sorted(TRAIN_DIR.glob("*.yaml"), key=lambda p: p.name.lower())
    if not saved_files:
        console.print("[yellow]В папке viking_train пока нет сохранённых конфигов.[/yellow]")
        Prompt.ask("Нажмите Enter", default="")
        return current_state

    tbl = Table(box=box.SIMPLE_HEAD, expand=True)
    tbl.add_column("CMD", justify="right", style="white", width=5)
    tbl.add_column("КОНФИГ", style="bold white", ratio=2)
    tbl.add_column("АРХИТЕКТУРА", style="white", ratio=1)
    tbl.add_column("ШАГИ / LR", style="dim white", ratio=2)

    for i, f in enumerate(saved_files, 1):
        try:
            d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            cfg = d.get("config") or {}
            proc = (cfg.get("process") or [{}])[0] or {}
            m = proc.get("model") or cfg.get("model") or {}
            t = proc.get("train") or {}
            arch = str(m.get("arch") or "-")
            info = f"{t.get('steps', '?')} steps | lr={t.get('lr', '?')}"
        except Exception:
            arch, info = "ERR", "Invalid YAML"
        tbl.add_row(str(i), f.name, arch, info)

    console.print(
        Panel(
            tbl,
            title=f"СОХРАНЁННЫЕ КОНФИГИ ({len(saved_files)})",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    sel = Prompt.ask("> Номер конфига (0 = отмена)", default="1").strip()
    if sel == "0" or not sel.isdigit():
        return current_state

    idx = int(sel)
    if not (1 <= idx <= len(saved_files)):
        return current_state

    chosen = saved_files[idx - 1]
    try:
        new_state = build_session_state(chosen)
        save_last_config(chosen)
    except Exception as exc:
        console.print(f"[red]Ошибка загрузки {chosen.name}:[/red] {exc}")
        Prompt.ask("Нажмите Enter", default="")
        return current_state

    act = Prompt.ask(
        f"Выбран {chosen.name}. [1] Начать обучение | [2] Отредактировать (Нажмите 0 для сохранения) | [0] Назад",
        default="1",
    ).strip()

    if act == "2":
        edit_params_menu(new_state)
        out_file = apply_state_to_yaml(new_state)
        if out_file.resolve() != chosen.resolve():
            chosen.write_text(out_file.read_text(encoding="utf-8"), encoding="utf-8")
            save_last_config(chosen)
        if parse_bool(Prompt.ask("Сохранено. Запустить обучение? (д/н)", default="д"), True):
            launch_training(new_state)
    elif act == "1":
        launch_training(new_state)

    return new_state


def select_template_menu(templates: list[Path], current_state: dict) -> dict:
    clear_screen()
    print_header()
    tpl_table = Table(box=box.SIMPLE_HEAD, expand=True)
    tpl_table.add_column("CMD", justify="right", style="white", width=5)
    tpl_table.add_column("ФАЙЛ", style="bold white", ratio=2)
    tpl_table.add_column("АРХИТЕКТУРА", style="white", ratio=1)
    tpl_table.add_column("МОДЕЛЬ", style="dim white", ratio=3)

    for i, tpl in enumerate(templates, 1):
        try:
            d = yaml.safe_load(tpl.read_text(encoding="utf-8")) or {}
            cfg = d.get("config") or {}
            proc = (cfg.get("process") or [{}])[0] or {}
            m = proc.get("model") or cfg.get("model") or {}
            arch = str(m.get("arch") or "-")
            path = str(m.get("name_or_path") or "-")
        except Exception:
            arch, path = "ERR", "Invalid YAML"
        tpl_table.add_row(str(i), tpl.name, arch, path)

    console.print(
        Panel(
            tpl_table,
            title=f"ШАБЛОНЫ МОДЕЛЕЙ ({len(templates)})",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    sel = Prompt.ask("> Номер шаблона (0 = отмена)", default="1").strip()
    if sel == "0" or not sel.isdigit():
        return current_state

    idx = int(sel)
    if not (1 <= idx <= len(templates)):
        return current_state

    chosen = templates[idx - 1]
    try:
        new_state = build_session_state(chosen)
    except Exception as exc:
        console.print(f"[red]Не удалось загрузить {chosen.name}:[/red] {exc}")
        Prompt.ask("Нажмите Enter", default="")
        return current_state

    console.print(
        Panel(
            f"Загружен: [bold green]{chosen.name}[/bold green]  |  "
            f"Архитектура: [white]{new_state['arch']}[/white]  |  "
            f"Ранг: {new_state['linear']}  |  LR: {new_state['lr']}",
            box=box.ROUNDED,
            border_style="green",
        )
    )
    go_wizard = Prompt.ask("Открыть быструю настройку? (д/н)", default="д")
    if parse_bool(go_wizard, True):
        quick_wizard(new_state)

    return new_state


def show_info():
    clear_screen()
    print_header()

    # 1. ЖЁСТКОЕ ПРАВИЛО
    console.print(
        Panel(
            "[bold bright_white]НЕ ТРОГАЙ БАЗОВЫЕ КОНСТАНТЫ.[/bold bright_white]\n\n"
            "Оставляй [bold bright_yellow]linear_alpha = 64[/bold bright_yellow], "
            "[bold bright_yellow]conv = 32[/bold bright_yellow], "
            "[bold bright_yellow]conv_alpha = 64[/bold bright_yellow] и автопилот динамической альфы без изменений.\n"
            "ЕДИНСТВЕННЫЙ параметр ёмкости, который здесь нужно менять — это [bold bright_yellow]linear (Rank / Ранг)[/bold bright_yellow].\n"
            "Также держи [bold bright_yellow]low_vram = false[/bold bright_yellow], когда включён [bold bright_yellow]layer_offloading = true[/bold bright_yellow] "
            "(одновременное включение ломает потоки CUDA и даёт задержки до 750 мс).\n"
            "Сломаешь константы — сломаешь автопилот скейлинга и получишь мыло.",
            title="[bold bright_yellow] КРИТИЧЕСКОЕ ПРАВИЛО — ПРОЧТИ ПЕРЕД ЗАПУСКОМ [/bold bright_yellow]",
            box=box.HEAVY,
            border_style="bright_red",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Страница 1/2] Нажми Enter — дальше (или 0 — в меню)", default="").strip()
    if nav == "0":
        return
    
    clear_screen()
    print_header()
    
   

    # 2. ИССЛЕДОВАНИЯ И НОВЫЕ ПАРАМЕТРЫ
    console.print(
        Panel(
            "[bold bright_white]Практические выводы по тестам обучения и SVD-замерам:[/bold bright_white]\n\n"
            "[bold bright_cyan]1. Разрешение и низкий ключ:[/bold bright_cyan]\n"
            "• Рабочее разрешение базы: [bold bright_yellow]1024x1024[/bold bright_yellow].\n"
            "• Слабые или белёсые исходники при подготовке датасета уводим в [bold bright_yellow]низкий ключ (low-key)[/bold bright_yellow], "
            "чтобы не плодить мутные пересветы.\n\n"
            "[bold bright_cyan]2. Рабочий коридор (MOSS-Image):[/bold bright_cyan]\n"
            "• Оптимальный старт: [bold bright_yellow]LR 2e-4[/bold bright_yellow] до [bold bright_yellow]2000 шагов[/bold bright_yellow].\n"
            "• Обязательный контроль Loss в [bold bright_yellow]MONITOR.py[/bold bright_yellow] — у MOSS стохастический разброс кривой "
            "(один и тот же конфиг может дать скачок лосса или лечь ровно при перезапуске).\n\n"
            "[bold bright_cyan]3. Потолок ёмкости по SVD:[/bold bright_cyan]\n"
            "• [bold bright_yellow]FLUX.3 Klein[/bold bright_yellow]: реальный потолок ~28–32 рабочих вектора.\n"
            "• [bold bright_yellow]MOSS-Image[/bold bright_yellow]: на ранге 128 задействует все [bold bright_yellow]128/128[/bold bright_yellow] векторов "
            "(против потолка ~200 активных векторов на 512-м ранге).\n\n"
            "[bold bright_cyan]4. Универсальная LoRA, квантование и оффлоад:[/bold bright_cyan]\n"
            "• [bold bright_yellow]LoRA + квантование + оффлоад (offloading)[/bold bright_yellow] добавлены ко [bold bright_yellow]всем существующим моделям[/bold bright_yellow] — "
            "даже к тем, где меньше [bold bright_yellow]10B параметров[/bold bright_yellow].\n"
            "• Можно спокойно обучать на ноутбуках и при дефиците памяти.\n\n"
            "[bold bright_cyan]5. Система, шина и контроль железа:[/bold bright_cyan]\n"
            "[bold bright_white]Для достижения той скорости обучения, которая есть в моих метриках на GitHub и во всех пруфах, выполни эти действия:[/bold bright_white]\n"
            "• [bold bright_yellow]Шина PCIe[/bold bright_yellow]: запретить засыпание шины в настройках электропитания.\n"
            "• [bold bright_yellow]NVIDIA Inspector[/bold bright_yellow]: принудительно отключить [bold bright_yellow]PState 2[/bold bright_yellow] (Force P2 State = Off).\n"
            "• [bold bright_yellow]Process Lasso[/bold bright_yellow]: жёстко рассадить все процессы по своим ядрам, чтобы никто свободно не гулял по системе (обязательно для рабочего ПК и среднего железа).\n"
            "• [bold bright_yellow]Разблокировка ядер (рекомендовано)[/bold bright_yellow]: переписанный [bold bright_yellow]memory module[/bold bright_yellow] прошибает даже заблокированные ядра на 4090/5090, но снятие блока всё равно даёт лучший результат. Это [bold bright_white]не разгон и не андервольтинг[/bold bright_white] - лишь снятие ограничений возможностей железа, за которое ты заплатил.\n\n"
            "[bold bright_cyan]6. Оптимизатор Orakul и картридж стратегии («мозг»):[/bold bright_cyan]\n"
            "• [bold bright_yellow]Картридж не обязателен[/bold bright_yellow]: если не хочешь тренировать или подключать «мозг», запускай [bold bright_yellow]Orakul[/bold bright_yellow] вообще без карты стратегии  он отработает с нуля по полной геометрии оптимизатора.\n"
            "• [bold bright_yellow]Зачем нужна карта стратегии[/bold bright_yellow]: с подключённым картриджем ([bold bright_white]meta_train: false[/bold bright_white]) следующий прогон не будет «слепым тыканьем» на старте  оптимизатор сразу пойдёт по проверенной логике сходимости из прошлых запусков. Режим [bold bright_white]meta_train: true[/bold bright_white] записывает этот опыт в файл картриджа.\n"
            "• [bold bright_yellow]Картридж НЕ запоминает картинки[/bold bright_yellow]: он не хранит свет, стиль, цвета или лица из прошлых датасетов. «Стратегия обучения» — это чистая математика поведения градиентов (гашение шумовых выбросов и баланс между рангами).",
            title="[bold bright_cyan] ИССЛЕДОВАНИЯ И НОВЫЕ ПАРАМЕТРЫ [/bold bright_cyan]",
            box=box.ROUNDED,
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Страница 2/3] Нажми Enter — дальше (или 0 — в меню)", default="").strip()
    if nav == "0":
        return
    
    clear_screen()
    print_header()
       

    # 3. SVD HEALTH MONITOR
    console.print(
        Panel(
            "[bold white]Принцип работы:[/bold white] LoRA хранит поправки к весам в двух матрицах (Delta W = B * A). "
            "SVD (сингулярное разложение, W = U * Sigma * V^T) в реальном времени раскладывает эти матрицы на "
            "независимые направления обучения, отсортированные по силе. Обычный Loss показывает только среднюю температуру "
            "по больнице и часто врёт, а SVD-монитор показывает, какой объём заданного ранга нейросеть задействует [bold white]на самом деле[/bold white].\n\n"
            "[bold white]Как читать 4 строки в консоли:[/bold white]\n"
            "  * [bold bright_yellow]Layer \\[lora_down][/bold bright_yellow] (Строки 1 и 3 — входная проекция): "
            "На старте заполнена шумом, поэтому почти сразу показывает максимум (например, 128/128).\n"
            "  * [bold bright_yellow]Layer \\[lora_up][/bold bright_yellow] (Строка 2 — ГЛАВНЫЙ ИНДИКАТОР): "
            "Обучаемые векторы внимания, которые реально записывают стиль или персонажа. Если ты задал ранг 128, "
            "а потолок упёрся в 35/128 — это НЕ ошибка: датасету больше не нужно, задирать ранг выше бессмысленно.\n"
            "  * [bold bright_yellow]Layer \\[lora_up][/bold bright_yellow] (Строка 4 — глубокий слой): "
            "Отвечает за сложную композицию и мелкие детали; просыпается медленнее второй строки (например, 99/128 -> 104/128).\n\n"
            "[bold white]Ключевые метрики и алерты:[/bold white]\n"
            "  * [white]Active Axes = X/Y[/white]: сколько сингулярных осей (X) из заданного в конфиге ранга (Y) реально работает.\n"
            "  * [white]Dominant Feature (Max SVD)[/white]: сила главного вектора. "
            "Здоровый диапазон: [bold green]0.5 - 1.5[/bold green]. Скачки выше [bold bright_yellow]2.0 - 2.5[/bold bright_yellow] — риск переобучения и артефактов.\n"
            "  * [bold bright_yellow]\\[!] SVD ALERT: critical changes at the step X![/bold bright_yellow]: без паники. "
            "Пропиши свой .txt лог в 13-й строке файла [white]monitor.py[/white] (LOG_FILE) и глянь график Loss: если Loss "
            "продолжает плавно падать — модель просто перестроила векторы под новый элемент; если Loss улетел в бесконечность — взрыв градиентов, стопай обучение.",
            title="[bold white] SVD HEALTH MONITOR — КАК ЭТО РАБОТАЕТ [/bold white]",
            box=box.ROUNDED,
            border_style="bright_yellow",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Страница 3/4] Нажми Enter — дальше (или 0 — в меню)", default="").strip()
    if nav == "0":
        return
    
    clear_screen()
    print_header()



    # 4. ПОДГОТОВКА И РАЗМЕР ДАТАСЕТА
    console.print(
        Panel(
            "[bold white]Качество (без сюсюканий):[/bold white]\n"
            "Вопреки всем мифам и досужим россказням: загрузишь мыло — получишь мыло. Да, нейронка в какой-то мере "
            "вытянет фактуру, но датасет должен быть вычищен и обработан так же качественно, как твоя лучшая домашняя "
            "фотография на печать. Если хочешь просто побаловаться — вообще не читай дальше, закрывай эту страницу и всё.\n\n"
            "[bold white]Размер датасета:[/bold white]\n"
            "  * [bold bright_yellow]Персонажи / люди:[/bold bright_yellow] проверено на практике — прокатывает даже от [bold white]15 фото[/bold white]. "
            "Но будь готов, что в зависимости от базы (FLUX.1 или FLUX.2) такая модель может получиться более жёсткой "
            "и трудноуправляемой в сложных сценах — не всегда, но это нужно учитывать.\n"
            "  * [bold bright_yellow]Стили:[/bold bright_yellow] от [bold white]100 до 500+ картинок[/bold white] можно закидывать смело и не стесняясь, "
            "если позволяют ресурсы и время.\n\n"
            "[bold white]Выбор функции потерь (Loss):[/bold white]\n"
            "  * [white]mse + balanced[/white] — портреты, фотореализм, точная внешность (попиксельная точность, максимальная скорость).\n"
            "  * [white]perceptual + style[/white] — живопись, масло, акварель, уголь, фактура мазка (замороженный VGG19 + torch.bmm; +1-2 ГБ VRAM, на 20-30% медленнее).",
            title="[bold white] ПОДГОТОВКА И РАЗМЕР ДАТАСЕТА [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Страница 4/5] Нажми Enter — дальше (или 0 — в меню)", default="").strip()
    if nav == "0":
        return
    
    clear_screen()
    print_header()
    
    

    # 5. НОВОВВЕДЕНИЯ VIKING ENGINE (ВЫЖИМКА ЗА ГОД)
    innov_table = Table(box=box.SIMPLE_HEAD, expand=True)
    innov_table.add_column("КОМПОНЕНТ", style="bold white", ratio=1)
    innov_table.add_column("ЧТО ПЕРЕПИСАНО И ЗАЧЕМ", style="dim white", ratio=3)

    innov_table.add_row(
        "Чистый CLI\n(без Web-UI)",
        "Gradio и Streamlit вырезаны полностью. Веб-оболочки под капотом принудительно ставят alpha=16 (убивая высокие ранги) и роняют асинхронные потоки вывода CUDA.",
    )
    innov_table.add_row(
        "Viking Engine\n(manager_modules.pyd)",
        "Асинхронный оффлоад с двойной буферизацией через pinned CPU RAM (пока считается слой N, в параллельном CUDA-потоке уже едет слой N+1). Проверен вплоть до Rank 2048 на 32B FLUX.2 (RTX 4090, offload 0.71) и до 4x быстрее на HiDream / Qwen-Image за счёт ухода от свопа WDDM.",
    )
    innov_table.add_row(
        "Protocol Orakul-60\nи нативный BF16",
        "Аппаратное FP8 (E5M2) предквантование на CPU (сохраняет текстуру кожи) + жёсткая инициализация LoRA в bfloat16 (lora_special.py, BaseSDTrainProcess.py) + фикс пропуска .alpha в network_mixins.py (убирает просадку сигнала в 64 раза на Rank 1024). ~1.5 с/шаг на FLUX.3 Klein; в 24.5 раза быстрее базы на Rank 512 FLUX.2.",
    )
    innov_table.add_row(
        "Perceptual Loss\nи тишина Timer",
        "Переписан VGG19 loss (style.py): убрана утечка VRAM на градиентах замороженного VGG19, матрица Грама переведена на torch.bmm. timer.py заглушен, чтобы не грузить CPU и шину на каждом микрошаге.",
    )
    innov_table.add_row(
        "Железо и стек\n(21 архитектура)",
        "Работает на RTX 30/40/50 (8-24+ ГБ VRAM; Ampere bf16 + Ada/Blackwell bf8; RTX 20 / GTX 10 не поддерживаются). 21 готовый шаблон (FLUX.1/2/3, Klein, Qwen-Image/2.1, MOSS-Image, Z-Image, HiDream, Wan 2.2, LTX-2, Chroma, OmniGen2). Python 3.12 (venv_312) + график EMA в MONITOR.py + автоапдейтер update_toolkit.bat.",
    )

    console.print(
        Panel(
            innov_table,
            title="[bold white] VIKING ENGINE — КЛЮЧЕВЫЕ НОВОВВЕДЕНИЯ [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    
    
    
    nav = Prompt.ask("\n[Страница 5/6] Нажми Enter — дальше (или 0 — в меню)", default="").strip()
    if nav == "0":
        return
    
    clear_screen()
    print_header()
    

    # 6. ССЫЛКИ И ПРУФЫ
    console.print(
        Panel(
            "[bold white]GitHub (тулкит и код):[/bold white]      https://github.com/OrakulStudio\n"
            "[bold white]GitHub (бенчмарки и логи):[/bold white]  https://github.com/OrakulStudio/FLUX2-RANK-2048\n"
            "[bold white]HuggingFace:[/bold white]                https://huggingface.co/OrakulStorm\n"
            "[bold white]Civitai (модели R32-2048):[/bold white]  https://civitai.com/user/orakul_studio\n"
            "[bold white]Почта:[/bold white]                      orakulstorm@gmail.com",
            title="[bold white] ССЫЛКИ И ПРУФЫ [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
            padding=(1, 2),
        )
    )

    Prompt.ask("\nНажми Enter для возврата", default="")


def main():
    templates = discover_templates()
    if not templates:
        console.print("[red]YAML-шаблоны не найдены.[/red]")
        return

    last_cfg = load_last_config()
    if last_cfg:
        try:
            current_state = build_session_state(last_cfg)
        except Exception:
            current_state = build_session_state(templates[0])
    else:
        current_state = build_session_state(templates[0])

    while True:
        templates = discover_templates()
        clear_screen()
        print_header()

        table = Table(box=box.SIMPLE_HEAD, expand=True)
        table.add_column("CMD", justify="right", style="white", width=5)
        table.add_column("MODULE", style="bold white", ratio=2)
        table.add_column("DESCRIPTION", style="dim white", ratio=3)

        table.add_row("1", "Выбор шаблона", f"Текущий: {current_state['template_path'].name} (всего {len(templates)})")
        table.add_row("2", "Быстрая настройка", "Имя, датасет (drag&drop), размер, ранг, LR, квантование")
        table.add_row("3", "Все 17 параметров", f"Правка параметров ({current_state['name']}.yaml)")
        table.add_row("4", "Сохранить YAML", f"Записать viking_train/{current_state['name']}.yaml")
        table.add_row("5", "ЗАПУСК ОБУЧЕНИЯ", f"Собрать конфиг, писать log_{current_state['name']}.txt и старт")
        table.add_row("6", "Очистка папки", "Удалить сгенерированные конфиги или сбросить шаблоны")
        table.add_row("7", "Загрузить конфиг", "Выбрать готовый .yaml из viking_train и продолжить обучение")
        table.add_row("8", "Инфо", "Правила, SVD-монитор, гайд по датасету, нововведения и ссылки")

        console.print(
            Panel(
                table,
                title=f"VIKING TRAIN HUB RU  |  {current_state['name']}.yaml  |  {current_state['arch']}",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        console.print(
            Panel(
                f"Активно: [white]{current_state['name']}.yaml[/white]  |  "
                f"Rank: {current_state['linear']}/{current_state['alpha']}  |  LR: {current_state['lr']}\n"
                "Actions: [1-8] Run Module | [0] Quit",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        choice = Prompt.ask("> Select action (0-8)", default="5").strip()

        if choice == "0":
            break
        if choice == "1":
            current_state = select_template_menu(templates, current_state)
        elif choice == "2":
            quick_wizard(current_state)
        elif choice == "3":
            edit_params_menu(current_state)
        elif choice == "4":
            out_file = apply_state_to_yaml(current_state)
            console.print(f"[green]Сохранено:[/green] {out_file}")
            Prompt.ask("Нажмите Enter", default="")
        elif choice == "5":
            launch_training(current_state)
        elif choice == "6":
            clean_viking_train_folder()
        elif choice == "7":
            current_state = load_saved_config_menu(current_state)
        elif choice == "8":
            show_info()    


if __name__ == "__main__":
    main()