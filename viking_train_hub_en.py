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

ORAKUL_ONLY_KEYS = ("brain_path", "meta_train", "meta_lr", "svd_interval", "rank_gating")


def setup_optimizer_block(cfg: dict, template_path: str = "") -> dict:
    proc = cfg["config"]["process"][0]
    train_cfg = proc.setdefault("train", {})
    opt_params = train_cfg.setdefault("optimizer_params", {})
    model_cfg = proc.get("model", {})

    arch = model_cfg.get("arch") or Path(template_path).stem.lower() or "default"

    print("\nOptimizer:")
    print("  1. Orakul (strategy + bf16)")
    print("  2. AdamW8bit (standard, no brain)")
    choice = input("Choice [1]: ").strip() or "1"

    if choice == "1":
        train_cfg["optimizer"] = "orakul"

        brain_dir = Path("viking_train") / "brains" / arch
        brain_dir.mkdir(parents=True, exist_ok=True)

        brains = sorted(brain_dir.glob("*.safetensors"))
        if brains:
            print(f"\nStrategies for [{arch}]:")
            for idx, f in enumerate(brains, 1):
                print(f"  {idx}. {f.name}")
            print("  0. Create a new strategy file")
            b_sel = input("Select strategy [1]: ").strip() or "1"
            if b_sel == "0":
                new_name = input("File name (without .safetensors): ").strip() or "orakul_meta_v1"
                brain_file = brain_dir / f"{new_name}.safetensors"
            else:
                brain_file = brains[int(b_sel) - 1]
        else:
            brain_file = brain_dir / "orakul_meta_v1.safetensors"
            print(f"\nCreated folder: {brain_dir}")
            print(f"Strategy file: {brain_file.name}")

        meta_ans = input("Train brain in this run? [y/n] (Enter = n): ").strip().lower()
        opt_params["brain_path"] = brain_file.as_posix()
        opt_params["meta_train"] = meta_ans in ("y", "yes", "1", "true")
    else:
        train_cfg["optimizer"] = "adamw8bit"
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
            "Base YAML templates. Do not edit manually unless needed.\n",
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
            f"Template : [bold white]{state['template_path'].name}[/bold white]  |  "
            f"Arch: [white]{state['arch']}[/white]\n"
            f"Model    : [dim]{state['name_or_path']}[/dim]\n"
            "[dim]One name syncs to YAML filename, config.name, trigger_word & meta.name[/dim]",
            title="QUICK SETUP",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )

    raw_name = Prompt.ask("[1] Name / trigger_word", default=state["name"]).strip()
    if raw_name:
        state["name"] = sanitize_name(raw_name)

    raw_path = Prompt.ask("[5] Drag & drop dataset folder", default=state["folder_path"]).strip()
    if raw_path:
        state["folder_path"] = clean_dropped_path(raw_path)

    raw_cache = Prompt.ask(
        "[17] Cache latents to disk (cache_latents_to_disk) (y/n)",
        default="y" if state["cache_latents_to_disk"] else "n",
    ).strip()
    state["cache_latents_to_disk"] = parse_bool(raw_cache, state["cache_latents_to_disk"])

    console.print("[dim][6] Resolution: [1] 512 | [2] 768 | [3] 1024 | [4] 1536 | [5] 2048 | custom[/dim]")
    res_map = {"1": 512, "2": 768, "3": 1024, "4": 1536, "5": 2048}
    raw_res = Prompt.ask("    Dataset size", default=str(state["resolution"][0])).strip()
    if raw_res in res_map:
        state["resolution"] = [res_map[raw_res]]
    elif raw_res.isdigit():
        state["resolution"] = [int(raw_res)]

    raw_rank = Prompt.ask("[2] Rank / linear (alpha auto)", default=str(state["linear"])).strip()
    if raw_rank.isdigit():
        state["linear"] = int(raw_rank)

    state["steps"] = _ask_required_int(
        "[7] Total training steps (steps)",
        "Enter a positive integer (> 0) — no defaults.",
    )
    state["save_every"] = _ask_required_int(
        "[3] Save checkpoint every N steps (save_every)",
        "Enter a positive integer (> 0) — no defaults.",
    )
    state["max_step_saves_to_keep"] = _ask_required_int(
        "[4] Max checkpoints to keep (max_step_saves_to_keep)",
        "Enter a positive integer (> 0) — no defaults.",
    )

    console.print(        
        "[dim][8] Optimizer: [1] adamw8bit | [2] adam8bit | [3] adafactor | [4] automagic | [5] prodigy_8bit | [6] orakul | custom[/dim]"
    )
    opt_map = {
        "1": "adamw8bit",
        "2": "adam8bit",
        "3": "adafactor",
        "4": "automagic",
        "5": "prodigy_8bit",
        "6": "orakul",
    }
    raw_opt = Prompt.ask("    Optimizer", default=state["optimizer"]).strip()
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
            f"    Brain strategy path [{state['arch']}]",
            default=default_brain,
        ).strip()
        if raw_mc:
            state["meta_controller_path"] = clean_dropped_path(raw_mc)
        else:
            state["meta_controller_path"] = default_brain
        raw_mt = Prompt.ask(
            "    Train brain in this run (meta_train) (y/n)",
            default="y" if state["meta_train"] else "n",
        ).strip()
        state["meta_train"] = parse_bool(raw_mt, state["meta_train"])

    raw_lr = Prompt.ask("[10] Learning rate", default=str(state["lr"])).strip()
    try:
        if raw_lr:
            state["lr"] = float(raw_lr)
    except ValueError:
        pass

    raw_q = Prompt.ask("[11/12] Quantize model & TE (y/n)", default="y" if state["quantize"] else "n").strip()
    q_val = parse_bool(raw_q, state["quantize"])
    state["quantize"] = q_val
    state["quantize_te"] = q_val
    
    raw_tte = Prompt.ask(
        "[18] Train text encoder (train_text_encoder) (y/n)",
        default="y" if state["train_text_encoder"] else "n",
    ).strip()
    state["train_text_encoder"] = parse_bool(raw_tte, state["train_text_encoder"])
    state["unload_text_encoder"] = not state["train_text_encoder"]

    raw_low_vram = Prompt.ask("[13] Low VRAM mode (y/n)", default="y" if state["low_vram"] else "n").strip()
    state["low_vram"] = parse_bool(raw_low_vram, state["low_vram"])

    raw_off = Prompt.ask("[14] Layer offloading (y/n)", default="y" if state["layer_offloading"] else "n").strip()
    state["layer_offloading"] = parse_bool(raw_off, state["layer_offloading"])

    if state["layer_offloading"]:
        while True:
            raw_pct = Prompt.ask(
                "[15/16] Offload percent for TE & Transformer (0.0 - 1.0)",
                default=str(state["te_offload_pct"]),
            ).strip().replace(",", ".")
            try:
                pct = float(raw_pct)
                if 0.0 <= pct <= 1.0:
                    state["te_offload_pct"] = pct
                    state["tr_offload_pct"] = pct
                    break
                console.print("[red]Value must be between 0.0 and 1.0.[/red]")
            except ValueError:
                console.print("[red]Enter a valid number (e.g. 0.75).[/red]")
                
    else:
        state["te_offload_pct"] = 1
        state["tr_offload_pct"] = 1            

    out_file = apply_state_to_yaml(state)
    offload_str = f"Yes ({state['tr_offload_pct']})" if state["layer_offloading"] else "No"
    console.print(
        Panel(
            f"Config saved : [bold green]{out_file}[/bold green]\n"
            f"Dataset      : [white]{state['folder_path']}[/white]  |  Size: {state['resolution']}\n"
            f"Rank / Alpha : {state['linear']} / {state['alpha']}  |  LR: {state['lr']}  |  Opt: {state['optimizer']}\n"
            f"Steps / Save : {state['steps']}  |  every {state['save_every']} (keep {state['max_step_saves_to_keep']})\n"
            f"Cache Latents: {'Yes' if state['cache_latents_to_disk'] else 'No'}  |  "
            f"Quantize: {'Yes' if state['quantize'] else 'No'}\n"
            f"Low VRAM     : {'Yes' if state['low_vram'] else 'No'}  |  "
            f"Offload: {offload_str}",
            title="SETUP COMPLETE",
            box=box.ROUNDED,
            border_style="green",
        )
    )
    start_now = Prompt.ask("Setup complete. Start training? (y/n)", default="y").strip()
    if parse_bool(start_now, True):
        launch_training(state)


def edit_params_menu(state: dict):
    while True:
        clear_screen()
        print_header()
        table = Table(box=box.SIMPLE_HEAD, expand=True)
        table.add_column("CMD", justify="right", style="white", width=5)
        table.add_column("PARAMETER", style="bold white", ratio=2)
        table.add_column("VALUE", style="dim white", ratio=2)

        rows = [
            ("1", "name / trigger_word", state["name"]),
            ("2", "linear (rank)", f"{state['linear']} (alpha={state['alpha']})"),
            ("3", "save_every", str(state["save_every"])),
            ("4", "max_step_saves_to_keep", str(state["max_step_saves_to_keep"])),
            ("5", "folder_path", state["folder_path"]),
            ("6", "resolution", str(state["resolution"])),
            ("7", "steps", str(state["steps"])),
            ("8", "optimizer", state["optimizer"]),
            ("9", "unload_text_encoder", str(state["unload_text_encoder"])),
            ("10", "lr", str(state["lr"])),
            ("11", "quantize", str(state["quantize"])),
            ("12", "quantize_te", str(state["quantize_te"])),
            ("13", "low_vram", str(state["low_vram"])),
            ("14", "layer_offloading", str(state["layer_offloading"])),
            ("15", "layer_offloading_text_encoder_percent", str(state["te_offload_pct"])),
            ("16", "layer_offloading_transformer_percent", str(state["tr_offload_pct"])),
            ("17", "cache_latents_to_disk", str(state["cache_latents_to_disk"])),
            ("18", "train_text_encoder", str(state["train_text_encoder"])),
        ]
        for r in rows:
            table.add_row(*r)

        console.print(
            Panel(
                table,
                title=f"17 PARAMETERS — {state['name']}.yaml ({state['arch']})",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        console.print(
            Panel(
                "Actions: [1-17] Edit Param | [A] Recalc Alpha | [0] Back",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        choice = Prompt.ask("> Select", default="0").strip().lower()

        if choice == "0":
            return
        
        if not choice.isdigit():
            continue

        idx = int(choice)
        if idx == 1:
            v = Prompt.ask("New name / trigger_word", default=state["name"]).strip()
            if v:
                state["name"] = sanitize_name(v)
        elif idx == 2:
            v = Prompt.ask("New linear (rank)", default=str(state["linear"])).strip()
            if v.isdigit():
                state["linear"] = int(v)
                
        elif idx == 3:
            v = Prompt.ask("New save_every", default=str(state["save_every"])).strip()
            if v.isdigit():
                state["save_every"] = int(v)
        elif idx == 4:
            v = Prompt.ask("New max_step_saves_to_keep", default=str(state["max_step_saves_to_keep"])).strip()
            if v.isdigit():
                state["max_step_saves_to_keep"] = int(v)
        elif idx == 5:
            v = Prompt.ask("Drag & drop dataset folder", default=state["folder_path"]).strip()
            if v:
                state["folder_path"] = clean_dropped_path(v)
        elif idx == 6:
            v = Prompt.ask("Resolution (e.g. 1024 or 512, 1024, 2048)", default=str(state["resolution"][0])).strip()
            if v:
                parts = [int(x.strip()) for x in v.replace(";", ",").split(",") if x.strip().isdigit()]
                if parts:
                    state["resolution"] = parts
        elif idx == 7:
            v = Prompt.ask("New steps", default=str(state["steps"])).strip()
            if v.isdigit():
                state["steps"] = int(v)
        elif idx == 8:
            console.print("[dim][1] adamw8bit | [2] adam8bit | [3] adafactor | [4] automagic | [5] prodigy_8bit | [6] orakul | custom[/dim]")
            opt_map = {"1": "adamw8bit", "2": "adam8bit", "3": "adafactor", "4": "automagic", "5": "prodigy_8bit", "6": "orakul"}
            v = Prompt.ask("Optimizer", default=state["optimizer"]).strip()
            if v in opt_map:
                state["optimizer"] = opt_map[v]
            elif v:
                state["optimizer"] = v
            if "orakul" in str(state["optimizer"]).lower():
                arch_dir = BRAINS_DIR / state["arch"]
                arch_dir.mkdir(parents=True, exist_ok=True)
                cur_name = Path(state["meta_controller_path"]).name or "orakul_meta_v1.safetensors"
                default_brain = f"viking_train/brains/{state['arch']}/{cur_name}"
                mc = Prompt.ask(f"Brain strategy path [{state['arch']}]", default=default_brain).strip()
                state["meta_controller_path"] = clean_dropped_path(mc) if mc else default_brain
                mt = Prompt.ask("Train brain in this run (meta_train) (y/n)", default="y" if state["meta_train"] else "n")
                state["meta_train"] = parse_bool(mt, state["meta_train"])
        elif idx == 9:
            v = Prompt.ask("unload_text_encoder (y/n)", default="y" if state["unload_text_encoder"] else "n")
            state["unload_text_encoder"] = parse_bool(v, state["unload_text_encoder"])
        elif idx == 10:
            v = Prompt.ask("New lr", default=str(state["lr"])).strip()
            try:
                if v:
                    state["lr"] = float(v)
            except ValueError:
                pass
        elif idx == 11:
            v = Prompt.ask("quantize (y/n)", default="y" if state["quantize"] else "n")
            state["quantize"] = parse_bool(v, state["quantize"])
        elif idx == 12:
            v = Prompt.ask("quantize_te (y/n)", default="y" if state["quantize_te"] else "n")
            state["quantize_te"] = parse_bool(v, state["quantize_te"])
        elif idx == 13:
            v = Prompt.ask("low_vram (y/n)", default="y" if state["low_vram"] else "n")
            state["low_vram"] = parse_bool(v, state["low_vram"])
        elif idx == 14:
            v = Prompt.ask("layer_offloading (y/n)", default="y" if state["layer_offloading"] else "n")
            state["layer_offloading"] = parse_bool(v, state["layer_offloading"])
            if not state["layer_offloading"]:
                state["te_offload_pct"] = 1
                state["tr_offload_pct"] = 1
        elif idx == 15:
            v = Prompt.ask("layer_offloading_text_encoder_percent", default=str(state["te_offload_pct"])).strip().replace(",", ".")
            try:
                if v:
                    state["te_offload_pct"] = float(v)
            except ValueError:
                pass
        elif idx == 16:
            v = Prompt.ask("layer_offloading_transformer_percent", default=str(state["tr_offload_pct"])).strip().replace(",", ".")
            try:
                if v:
                    state["tr_offload_pct"] = float(v)
            except ValueError:
                pass
        elif idx == 18:
            v = Prompt.ask("train_text_encoder (y/n)", default="y" if state["train_text_encoder"] else "n")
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
            f"Command : [white]python {TRAIN_RUNNER_SCRIPT.name} {rel_yaml} 2>&1 | tee \"{log_file.name}\"[/white]\n"
            f"Arch    : [white]{state['arch']}[/white]  |  Model: [dim]{state['name_or_path']}[/dim]\n"
            f"Name    : [bold green]{ident}[/bold green]  |  Rank/Alpha: {state['linear']}/{state['alpha']}  |  LR: {state['lr']}",
            title="LAUNCHING TRAINING",
            box=box.ROUNDED,
            border_style="green",
        )
    )

    if not TRAIN_RUNNER_SCRIPT.exists():
        console.print(f"[red]Runner not found:[/red] {TRAIN_RUNNER_SCRIPT}")
        Prompt.ask("Press Enter", default="")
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
        console.print(f"\n[red]Launch error:[/red] {exc}")

    if rc == 0:
        console.print(f"\n[bold green]Training finished (code 0). Log: {log_file.name}[/bold green]")
    else:
        console.print(f"\n[bold red]Process exited with code {rc}. Check {log_file.name}[/bold red]")

    Prompt.ask("\nPress Enter", default="")


def clean_viking_train_folder():
    clear_screen()
    print_header()
    console.print(
        Panel(
            f"Target: [white]{TRAIN_DIR}[/white]\n\n"
            "[1] Delete generated .yaml only (keep templates)\n"
            "[2] Reset viking_train & restore 21 base templates\n"
            "[0] Cancel",
            title="CLEAN VIKING_TRAIN",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    choice = Prompt.ask("> Select", default="0").strip()

    if choice == "1":
        removed = 0
        for yml in TRAIN_DIR.glob("*.yaml"):
            yml.unlink(missing_ok=True)
            removed += 1
        LAST_CONFIG_FILE.unlink(missing_ok=True)
        console.print(f"Removed YAMLs: {removed}")
        Prompt.ask("Press Enter", default="")
    elif choice == "2":
        for item in TRAIN_DIR.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        ensure_dirs_and_templates()
        console.print("Folder reset and base templates restored.")
        Prompt.ask("Press Enter", default="")


def load_saved_config_menu(current_state: dict) -> dict:
    clear_screen()
    print_header()
    saved_files = sorted(TRAIN_DIR.glob("*.yaml"), key=lambda p: p.name.lower())
    if not saved_files:
        console.print("[yellow]No saved configs found in viking_train.[/yellow]")
        Prompt.ask("Press Enter", default="")
        return current_state

    tbl = Table(box=box.SIMPLE_HEAD, expand=True)
    tbl.add_column("CMD", justify="right", style="white", width=5)
    tbl.add_column("CONFIG", style="bold white", ratio=2)
    tbl.add_column("ARCH", style="white", ratio=1)
    tbl.add_column("STEPS / LR", style="dim white", ratio=2)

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
            title=f"SAVED CONFIGS ({len(saved_files)})",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    sel = Prompt.ask("> Config number (0 = cancel)", default="1").strip()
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
        console.print(f"[red]Error loading {chosen.name}:[/red] {exc}")
        Prompt.ask("Press Enter", default="")
        return current_state

    act = Prompt.ask(
        f"Selected {chosen.name}. [1] Start training | [2] Edit (press 0 inside to save) | [0] Back",
        default="1",
    ).strip()

    if act == "2":
        edit_params_menu(new_state)
        out_file = apply_state_to_yaml(new_state)
        if out_file.resolve() != chosen.resolve():
            chosen.write_text(out_file.read_text(encoding="utf-8"), encoding="utf-8")
            save_last_config(chosen)
        if parse_bool(Prompt.ask("Saved. Start training? (y/n)", default="y"), True):
            launch_training(new_state)
    elif act == "1":
        launch_training(new_state)

    return new_state


def select_template_menu(templates: list[Path], current_state: dict) -> dict:
    clear_screen()
    print_header()
    tpl_table = Table(box=box.SIMPLE_HEAD, expand=True)
    tpl_table.add_column("CMD", justify="right", style="white", width=5)
    tpl_table.add_column("FILE", style="bold white", ratio=2)
    tpl_table.add_column("ARCH", style="white", ratio=1)
    tpl_table.add_column("MODEL PATH", style="dim white", ratio=3)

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
            title=f"MODEL TEMPLATES ({len(templates)})",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    sel = Prompt.ask("> Template number (0 = cancel)", default="1").strip()
    if sel == "0" or not sel.isdigit():
        return current_state

    idx = int(sel)
    if not (1 <= idx <= len(templates)):
        return current_state

    chosen = templates[idx - 1]
    try:
        new_state = build_session_state(chosen)
    except Exception as exc:
        console.print(f"[red]Failed to load {chosen.name}:[/red] {exc}")
        Prompt.ask("Press Enter", default="")
        return current_state

    console.print(
        Panel(
            f"Loaded: [bold green]{chosen.name}[/bold green]  |  "
            f"Arch: [white]{new_state['arch']}[/white]  |  "
            f"Rank: {new_state['linear']}  |  LR: {new_state['lr']}",
            box=box.ROUNDED,
            border_style="green",
        )
    )
    go_wizard = Prompt.ask("Open Quick Setup now? (y/n)", default="y")
    if parse_bool(go_wizard, True):
        quick_wizard(new_state)

    return new_state


def show_info():
    clear_screen()
    print_header()

    # 1. CRITICAL RULE
    console.print(
        Panel(
            "[bold bright_white]DO NOT TOUCH THE CORE CONSTANTS.[/bold bright_white]\n\n"
            "Leave [bold bright_yellow]linear_alpha = 64[/bold bright_yellow], "
            "[bold bright_yellow]conv = 32[/bold bright_yellow], "
            "[bold bright_yellow]conv_alpha = 64[/bold bright_yellow], and the dynamic alpha autopilot untouched.\n"
            "The ONLY parameter you are supposed to adjust for capacity is [bold bright_yellow]linear (Rank)[/bold bright_yellow].\n"
            "Also keep [bold bright_yellow]low_vram = false[/bold bright_yellow] when [bold bright_yellow]layer_offloading = true[/bold bright_yellow] "
            "(enabling both causes CUDA stream contention and up to 750 ms stalls).\n"
            "Break the constants — break the scaling autopilot and get soap.",
            title="[bold bright_yellow] CRITICAL RULE — READ BEFORE TRAINING [/bold bright_yellow]",
            box=box.HEAVY,
            border_style="bright_red",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Page 1/2] Press Enter for next (or 0 to return)", default="").strip()
    if nav == "0":
        return

    clear_screen()
    print_header()
    
    
    # 2. RESEARCH & NEW PARAMETERS
    console.print(
        Panel(
            "[bold bright_white]Empirical notes from live training runs & SVD checks:[/bold bright_white]\n\n"
            "[bold bright_cyan]1. Resolution & Low-Key Discipline:[/bold bright_cyan]\n"
            "• Optimal base training resolution: [bold bright_yellow]1024x1024[/bold bright_yellow].\n"
            "• Weak or washed-out sources must be pushed into [bold bright_yellow]low-key[/bold bright_yellow] lighting "
            "during dataset prep instead of feeding flat/milky highlights.\n\n"
            "[bold bright_cyan]2. Working Corridor (MOSS-Image):[/bold bright_cyan]\n"
            "• Sweet-spot learning rate: [bold bright_yellow]LR 2e-4[/bold bright_yellow] up to [bold bright_yellow]2000 steps[/bold bright_yellow].\n"
            "• Always track Loss in [bold bright_yellow]MONITOR.py[/bold bright_yellow] — MOSS exhibits stochastic loss variance "
            "(identical configs can spike on one run and train smoothly on another).\n\n"
            "[bold bright_cyan]3. SVD Rank Capacity Findings:[/bold bright_cyan]\n"
            "• [bold bright_yellow]FLUX.3 Klein[/bold bright_yellow]: effective ceiling ~28–32 active singular vectors.\n"
            "• [bold bright_yellow]MOSS-Image[/bold bright_yellow]: utilizes all [bold bright_yellow]128/128[/bold bright_yellow] vectors at Rank 128 "
            "(vs. ~200 active ceiling at Rank 512).\n\n"
            "[bold bright_cyan]4. Universal LoRA, Quantization & Offload:[/bold bright_cyan]\n"
            "• [bold bright_yellow]LoRA + quantization + offloading[/bold bright_yellow] added to [bold bright_yellow]all existing models[/bold bright_yellow] — "
            "even architectures under [bold bright_yellow]10B parameters[/bold bright_yellow].\n"
            "• Ready for low-RAM / low-VRAM setups and laptop training.\n\n"
            "[bold bright_cyan]5. System, Bus & Hardware Control:[/bold bright_cyan]\n"
            "[bold bright_white]To hit the training speeds shown in my GitHub metrics and all my proofs, you must perform these actions:[/bold bright_white]\n"
            "• [bold bright_yellow]PCIe Bus[/bold bright_yellow]: disable bus sleep / link-state power saving.\n"
            "• [bold bright_yellow]NVIDIA Inspector[/bold bright_yellow]: force-disable [bold bright_yellow]PState 2[/bold bright_yellow] (Force P2 State = Off).\n"
            "• [bold bright_yellow]Process Lasso[/bold bright_yellow]: pin every process to dedicated cores so nothing wanders freely across the system (mandatory for daily-driver PCs & mid-range rigs).\n"
            "• [bold bright_yellow]Core Unlocking (recommended)[/bold bright_yellow]: our rewritten [bold bright_yellow]memory module[/bold bright_yellow] pushes past locked cores even on 4090/5090, yet unlocking them still yields better results. This is [bold bright_white]neither overclocking nor undervolting[/bold bright_white] - just lifting artificial limits on hardware you paid for.\n\n"
            "[bold bright_cyan]6. Orakul Optimizer & Strategy Cartridge ('Brain'):[/bold bright_cyan]\n"
            "• [bold bright_yellow]Cartridge is optional[/bold bright_yellow]: if you don't want to train or attach a 'brain', run [bold bright_yellow]Orakul[/bold bright_yellow] with no strategy map at all — it will work from scratch using the full optimizer geometry.\n"
            "• [bold bright_yellow]Why use a strategy map[/bold bright_yellow]: with an attached cartridge ([bold bright_white]meta_train: false[/bold bright_white]), your next run isn't blind guesswork at the start — the optimizer immediately follows proven convergence dynamics from past runs. Enabling [bold bright_white]meta_train: true[/bold bright_white] records new experience into the cartridge file.\n"
            "• [bold bright_yellow]The cartridge does NOT memorize images[/bold bright_yellow]: it never stores lighting, styles, colors, or faces from previous datasets. A 'training strategy' is pure gradient behavior math (suppressing noise spikes and balancing rank dynamics).",
            title="[bold bright_cyan] RESEARCH & NEW PARAMETERS [/bold bright_cyan]",
            box=box.ROUNDED,
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Page 2/3] Press Enter for next (or 0 to return)", default="").strip()
    if nav == "0":
        return

    clear_screen()
    print_header()
    
    

    # 3. SVD HEALTH MONITOR
    console.print(
        Panel(
            "[bold white]Principle:[/bold white] LoRA stores weight updates in two low-rank matrices (Delta W = B * A). "
            "SVD (Singular Value Decomposition, W = U * Sigma * V^T) breaks those matrices down live during training into "
            "independent learning directions sorted by strength. Unlike raw Loss (which only shows a rough average and often lies), "
            "the SVD monitor shows how much of your configured rank the network is [bold white]actually using[/bold white].\n\n"
            "[bold white]How to read the 4 console lines:[/bold white]\n"
            "  * [bold bright_yellow]Layer \\[lora_down][/bold bright_yellow] (Lines 1 & 3 — Input Projection): "
            "Initialized with noise, so it typically shows full capacity (e.g. 128/128) from step 0.\n"
            "  * [bold bright_yellow]Layer \\[lora_up][/bold bright_yellow] (Line 2 — PRIMARY METRIC): "
            "Trainable attention vectors actively writing your style or character. If you set rank 128 and this caps at 35/128, "
            "it is NOT an error — the dataset/model only needs 35 vectors; pushing rank higher adds zero detail.\n"
            "  * [bold bright_yellow]Layer \\[lora_up][/bold bright_yellow] (Line 4 — Deep Block): "
            "Handles complex composition and fine detail; wakes up slower than Line 2 (e.g. 99/128 -> 104/128).\n\n"
            "[bold white]Key metrics & alerts:[/bold white]\n"
            "  * [white]Active Axes = X/Y[/white]: Active singular vectors (X) out of configured rank (Y).\n"
            "  * [white]Dominant Feature (Max SVD)[/white]: Strength of the main learned direction. "
            "Healthy range: [bold green]0.5 - 1.5[/bold green]. Spikes above [bold bright_yellow]2.0 - 2.5[/bold bright_yellow] = overfitting risk.\n"
            "  * [bold bright_yellow]\\[!] SVD ALERT: critical changes at step X![/bold bright_yellow]: Do not panic. "
            "Set LOG_FILE on line 13 in [white]monitor.py[/white] and check the Loss curve: if Loss keeps dropping, "
            "the model just reorganized vectors for a new dataset element; if Loss spikes to infinity, a gradient explosion occurred — stop the run.",
            title="[bold white] SVD HEALTH MONITOR — HOW IT WORKS [/bold white]",
            box=box.ROUNDED,
            border_style="bright_yellow",
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Page 3/4] Press Enter for next (or 0 to return)", default="").strip()
    if nav == "0":
        return

    clear_screen()
    print_header()
    

    # 4. DATASET PREP & SIZING
    console.print(
        Panel(
            "[bold white]Quality (No Sugarcoating):[/bold white]\n"
            "Contrary to every myth out there, a neural network does NOT turn garbage into gold. "
            "Feed it soap — you get soap. The engine can pull out some texture, but your dataset must be cleaned, "
            "cropped, and graded with the exact same discipline as your best home photo for print. "
            "If you just want to mess around half-assed, close this page now.\n\n"
            "[bold white]Dataset Size:[/bold white]\n"
            "  * [bold bright_yellow]Characters / People:[/bold bright_yellow] Proven to work even from [bold white]15 images[/bold white]. "
            "Be ready that depending on the base architecture (FLUX.1 vs FLUX.2), a low-count character LoRA can turn out "
            "stiffer and harder to steer into complex scenes — not always, but expect it.\n"
            "  * [bold bright_yellow]Styles:[/bold bright_yellow] Throw in [bold white]100 to 500+ images[/bold white] without hesitation, "
            "as long as your hardware and time allow it.\n\n"
            "[bold white]Loss Mode Quick Rule:[/bold white]\n"
            "  * [white]mse + balanced[/white] — Portraits, photorealism, identity (pixel-accurate, fastest).\n"
            "  * [white]perceptual + style[/white] — Oil, watercolor, charcoal, brush styles (uses frozen VGG19 + torch.bmm; +1-2 GB VRAM, ~20-30% slower).",
            title="[bold white] DATASET PREPARATION & SIZE [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
            padding=(1, 2),
        )
    )
    
    
    nav = Prompt.ask("\n[Page 4/5] Press Enter for next (or 0 to return)", default="").strip()
    if nav == "0":
        return

    clear_screen()
    print_header()
    

    # 5. VIKING ENGINE INNOVATIONS (1-YEAR CHANGELOG)
    innov_table = Table(box=box.SIMPLE_HEAD, expand=True)
    innov_table.add_column("COMPONENT", style="bold white", ratio=1)
    innov_table.add_column("WHAT WAS REWRITTEN & WHY IT MATTERS", style="dim white", ratio=3)

    innov_table.add_row(
        "Pure CLI (No Web UI)",
        "Gradio/Streamlit stripped completely. Web UIs force alpha=16 under the hood (killing high-rank training) and crash async CUDA stdout streams.",
    )
    innov_table.add_row(
        "Viking Engine\n(manager_modules.pyd)",
        "Double-buffered async CUDA offloading via pinned CPU RAM (streams layer N+1 while computing layer N). Proven up to Rank 2048 on 32B FLUX.2 (RTX 4090, offload 0.71) and up to 4x faster on HiDream / Qwen-Image by eliminating WDDM driver swap.",
    )
    innov_table.add_row(
        "Protocol Orakul-60\n& Native BF16",
        "Native FP8 (E5M2) CPU pre-quantization (preserves skin texture) + strict bfloat16 LoRA initialization (lora_special.py, BaseSDTrainProcess.py) + network_mixins.py alpha-skip fix (prevents 64x signal collapse at Rank 1024). ~1.5 s/it on FLUX.3 Klein; 24.5x faster than upstream at Rank 512 FLUX.2.",
    )
    innov_table.add_row(
        "Perceptual Loss\n& Timer Silence",
        "Rewritten VGG19 loss (style.py): eliminated VRAM gradient leak on frozen reference VGG19 and switched Gram matrix to torch.bmm. timer.py silenced to remove per-step CPU polling overhead.",
    )
    innov_table.add_row(
        "Hardware & Stack\n(21 Architectures)",
        "Supports RTX 30/40/50 GPUs (8-24+ GB VRAM; Ampere bf16 + Ada/Blackwell native bf8; RTX 20/GTX 10 unsupported). 21 ready templates (FLUX.1/2/3, Klein, Qwen-Image/2.1, MOSS-Image, Z-Image, HiDream, Wan 2.2, LTX-2, Chroma, OmniGen2). Python 3.12 (venv_312) + MONITOR.py EMA graph + safe one-click update_toolkit.bat.",
    )

    console.print(
        Panel(
            innov_table,
            title="[bold white] VIKING ENGINE — CORE INNOVATIONS [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
        )
    )
    
    
    nav = Prompt.ask("\n[Page 5/6] Press Enter for next (or 0 to return)", default="").strip()
    if nav == "0":
        return

    clear_screen()
    print_header()
    

    # 6. LINKS & PROOF
    console.print(
        Panel(
            "[bold white]GitHub (Toolkit & Code):[/bold white]    https://github.com/OrakulStudio\n"
            "[bold white]GitHub (Benchmarks & Logs):[/bold white] https://github.com/OrakulStudio/FLUX2-RANK-2048\n"
            "[bold white]HuggingFace:[/bold white]                https://huggingface.co/OrakulStorm\n"
            "[bold white]Civitai (Models R32-2048):[/bold white]  https://civitai.com/user/orakul_studio\n"
            "[bold white]Contact:[/bold white]                    orakulstorm@gmail.com",
            title="[bold white] LINKS & PROOFS [/bold white]",
            box=box.ROUNDED,
            border_style=BORDER_STYLE,
            padding=(1, 2),
        )
    )

    Prompt.ask("\nPress Enter to return", default="")


def main():
    templates = discover_templates()
    if not templates:
        console.print("[red]No YAML templates found.[/red]")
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

        table.add_row("1", "Select Template", f"Current: {current_state['template_path'].name} ({len(templates)} total)")
        table.add_row("2", "Quick Setup", "Name, dataset drag&drop, size, rank, lr, quantize & offload")
        table.add_row("3", "Edit 17 Params", f"Fine-tune parameters ({current_state['name']}.yaml)")
        table.add_row("4", "Save YAML Only", f"Write viking_train/{current_state['name']}.yaml")
        table.add_row("5", "START TRAINING", f"Build YAML, save log_{current_state['name']}.txt & run trainer")
        table.add_row("6", "Clean viking_train", "Remove generated YAMLs or reset folder")
        table.add_row("7", "Load Saved Config", "Pick existing .yaml from viking_train to resume training")
        table.add_row("8", "Info", "Core rules, SVD Monitor, dataset guide, changelog & links")

        console.print(
            Panel(
                table,
                title=f"VIKING TRAIN HUB EN  |  {current_state['name']}.yaml  |  {current_state['arch']}",
                box=box.ROUNDED,
                border_style=BORDER_STYLE,
            )
        )
        console.print(
            Panel(
                f"Active: [white]{current_state['name']}.yaml[/white]  |  "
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
            console.print(f"[green]Saved:[/green] {out_file}")
            Prompt.ask("Press Enter", default="")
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