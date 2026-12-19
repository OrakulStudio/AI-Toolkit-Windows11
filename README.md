# AI-Toolkit - Viking Engine 
[![DOI](https://img.shields.io/badge/DOI.org/10.5281/zenodo.22700107-blue.svg?style=flat&logo=doi)](https://doi.org/10.5281/zenodo.22700107)
---

> [!CAUTION]
> **DO NOT TOUCH THE `network:` CONSTANTS.**
> If editing YAML manually, change **ONLY `linear` (Rank)**. Leave everything else untouched
> *(В секции `network:` ничего не менять - меняйте только `linear`.)*
>
> ```yaml
> network:
>   type: lora
>   linear: 128        # <-- ONLY change this (Rank)
>   linear_alpha: 64   # DO NOT TOUCH
>   conv: 32           # DO NOT TOUCH
>   conv_alpha: 64     # DO NOT TOUCH
> ```


> [!IMPORTANT]
> **UPDATE v3.0 (18.12.2026) - `OrakulStudio.exe` GUI Launcher!**  
> No more black console windows. Launch **`OrakulStudio.exe`** directly from the project root for a clean desktop interface with instant **RU / EN** switching, full ANSI color output, smooth `tqdm` progress bars, and a built-in **Monitor (Logs)** button that auto-detects the latest `log_*.txt` file.  
> *(Больше никаких чёрных консолей: запускайте **`OrakulStudio.exe`** из корня проекта - внутри переключение **RU / EN**, цветной терминал и кнопка **Монитор (Логи)** с автоподхватом свежего лога.)*
>
>|🇬🇧 Main Menu (EN)|🇷🇺 Main Menu (RU)|Training + Live Monitor| 
>| :--- | :--- | :--- |
>|![1](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/OrakulStudio%20v3.0%20-%20Interface%20Preview/InterfacePreview1.png) | ![2](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/OrakulStudio%20v3.0%20-%20Interface%20Preview/InterfacePreview2.png) | ![3](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/OrakulStudio%20v3.0%20-%20Interface%20Preview/InterfacePreview3.png) |
>
>## AI-Toolkit for Windows 11 (Orakul Studio Edition)
>
>Simple one-click installation and model training powered by the custom **`OrakulStudio.exe`** launcher, a graphical interface (GUI), and the automated **`install.bat`** installer.
>
>### What's New
>* **Custom Launcher (`OrakulStudio.exe`)** — no need to open a terminal or type commands manually.
>* **Built-in GUI** — choose a template, adjust settings, save configs, and start training from a single window (supports both **RU** and **EN**).
>* **Smart Installer (`install.bat`)** — automatically sets up a clean Python 3.12 environment, installs PyTorch with CUDA 12.6, installs all dependencies, and verifies your GPU.
>* **Custom Model Cache Path (`HF_HOME`)** — during setup, the installer asks you once which folder and drive to store downloaded models on (so your `C:` drive stays clean). The path is saved to `.env` and always takes precedence over existing system environment variables.
>
>---
>
>### Installation
>
>1. **Download the project**
>   Open a terminal in your desired folder and run:
>   ```cmd
>   git clone https://github.com/OrakulStudio/AI-Toolkit-Windows11.git
>   ```
>   *(Or click the green **Code → Download ZIP** button on GitHub and extract the archive.)*
>
>2. **Run the installer**
>   Open the `AI-Toolkit-Windows11` folder and **double-click `install.bat`**.
>
>3. **Wait for steps [1/5]–[3/5]**
>   The script will automatically:
>   * create a Python 3.12 virtual environment (`venv_312`);
>   * download and install PyTorch CUDA 12.6;
>   * install all required packages.
>
>4. **Choose your model cache folder**
>   At step **`[4/5]`**, enter (or paste) the full path to a folder on a drive with plenty of free space and press **Enter**.  
>   *(Example: `E:\AI_Cache` — if the folder does not exist yet, the installer will create it automatically.)*
>
>5. **Finish setup**
>   Wait for the CUDA check at step **`[5/5]`**. Once you see **`[+] Setup completed!`**, press any key to close the window.
>
>---
>
>### Usage
>
>1. Inside `AI-Toolkit-Windows11`, **double-click `OrakulStudio.exe`**.
>2. Select a template and adjust your parameters (you can switch between **RU / EN** in the top-right corner).
>3. Click **Start Training** (**«СТАРТ ОБУЧЕНИЯ»**).
>
>### Fixes & Stability
* **Cache override (`HF_HOME`):** `.env` now overrides existing Windows environment variables so downloads stay on the selected drive.
* **Default output path:** removed hardcoded `D:\` template paths from the hub generators; checkpoints now save to `output/` inside the repository root.
* **Clean templates:** cleared personal dataset paths from generated base YAML templates.
>




# OrakulTransformerOptimizer (14.12.2026)

I created a custom optimizer, **OrakulTransformerOptimizer**. Unlike standard optimizers, it works in tandem with a trainable **Training Strategy Cartridge**.

## The Problem with Standard Optimizers

Standard optimizers like `AdamW`, `AdamW8bit`, or `Adafactor` behave like blind kittens on every run. Whenever you start training a new LoRA, they start completely from scratch, blindly feeling their way through random noise, and immediately forget everything once training finishes. Every next run starts blind all over again.

## How Orakul Works

The optimizer itself is not trainable - it is a fast computation engine running in `bf16`. What actually trains is the **Training Strategy Cartridge**, which is a compact neural network. While your LoRA trains, this neural network watches how layers and noise levels behave, memorizes the best weight-update trajectory for that specific model architecture, and saves the accumulated experience into a separate `safetensors` file. After the very first solid run, the cartridge is no longer blind. On future runs, it guides training along a proven trajectory from step one, and the strategy file itself can be shared with other toolkit users just like a regular LoRA.

## How to Use It

* **Step 1. Train the Cartridge.** Select `orakul` in the CLI hub or set `optimizer: orakul` - spelled with a `k` - and `meta_train: true` in your config. Run your LoRA training as usual. During the run, the cartridge studies the model architecture and saves the updated strategy to disk every 250 steps. The more successful runs completed on that model, the sharper its cartridge becomes.
* **Step 2. Use a Trained Strategy.** Once the cartridge is trained, or when you load a ready-made strategy from someone else, switch `meta_train` to `false`. In this mode, the cartridge runs read-only: the strategy file is never overwritten, and the optimizer uses the saved experience for cleaner, more stable LoRA training.
* **Step 3. Share Strategies with Other Users.** Since the entire strategy lives in a standalone `safetensors` file, any toolkit user can share their best strategy with others. Simply copy the file into the corresponding architecture folder, select it in the hub or set its path in `meta_controller_path`, and keep `meta_train: false` so you do not overwrite someone else's strategy.

## Under the Hood

The optimizer runs in pure `bfloat16` with stochastic rounding, so even microscopic weight updates at low learning rates or high ranks never round down to zero or blur fine details. The cartridge separately adjusts step size and momentum for early layers handling overall composition and deep layers handling fine textures based on the current noise level, while  built-in rank gating suppresses noisy LoRA channels.


## Folder Structure and Important Naming Rule

The training hubs (`viking_train_hub_ru.py` and `viking_train_hub_en.py`) implement **automatic strategy isolation per model architecture**.

For each of the 21 supported architectures in the toolkit, a dedicated subfolder is automatically created inside `viking_train/brains/`:

```text
viking_train/
└── brains/
    ├── zimage/
    │   └── orakul_meta_v1.safetensors   <-- Strategy cartridge exclusively for Z-Image
    ├── moss_image/
    │   └── orakul_meta_v1.safetensors   <-- Strategy cartridge exclusively for MOSS-Image
    ├── flux2/
    │   └── orakul_meta_v1.safetensors   <-- Strategy cartridge exclusively for FLUX.2
    └── ...
```

## Pre-Trained Strategy Cartridge for MOSS-Image (Ready to Use)

You can download the optimizer package (`optimizer-orakul`), the **pre-trained Training Strategy Cartridge for `MOSS-Image`** (`orakul_meta_v1.safetensors`), and full training logs here: **[Orakul Optimizer, MOSS-Image Cartridge & Logs](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/tree/main/logs/optimizer-orakul)**
The download archive already includes a ready-to-use `brains/` subfolder containing the trained `MOSS-Image` cartridge (`brains/moss_image/orakul_meta_v1.safetensors`), validated on a 3,000-step `r128` run. You do not need to train the strategy from scratch - you can use it immediately for your own `MOSS-Image` LoRA runs:

1. **Copy the `brains` folder:** Copy the `brains` folder from the downloaded archive directly into your `viking_train/` directory (so the file sits at `viking_train/brains/moss_image/orakul_meta_v1.safetensors`).
2. **Set `meta_train: false` in your `.yaml` config (Mandatory):** Because this cartridge is already trained, you **must manually set `meta_train: false`** in your YAML config before starting training. Leaving `meta_train: true` will overwrite the pre-trained strategy weights during your run:

```yaml
train:
  dtype: bf16
  optimizer: orakul
  lr: 0.0002
  optimizer_params:
    weight_decay: 0.0001
    meta_controller_path: viking_train/brains/moss_image/orakul_meta_v1.safetensors
    meta_train: false  # <-- MANDATORY: keeps the pre-trained MOSS-Image cartridge frozen (read-only)
```


### Why Each Model Gets Its Own Folder:

Every neural network has its own architecture, block count, learning rate sensitivity, and singular rank distribution (for instance, `FLUX.3 Klein`, `MOSS-Image`, and `Z-Image` behave completely differently). Mixing experience from different models into a single shared file would cause the strategy to confuse patterns. A dedicated folder per architecture ensures that each cartridge is tailored strictly to a specific model engine for maximum stability.

> **CRITICAL RULE - DO NOT RENAME THE STRATEGY FILE:**
>
> Do not manually rename the cartridge file (`orakul_meta_v1.safetensors`) or alter the subfolder layout inside `viking_train/brains/<arch>/`. The training hub, YAML configs, and the `meta_controller_path` parameter are strictly bound to this exact filename and path. If you rename the file manually, the toolkit will lose track of the accumulated experience and initialize an empty cartridge from scratch.

## Technical Architecture (How It Differs from AdamW / AdamW8bit)

Standard optimizers update every scalar weight in isolation, unaware of layer depth, current noise levels, or adapter rank structure. `OrakulTransformerOptimizer` introduces four layers of contextual adaptation:

1. **Cross-Layer Attention (`OrakulMetaController`):** A compact 3-layer Transformer Encoder analyzes statistics across all trainable layers simultaneously (gradient and weight norms, `g_norm / w_norm` ratios, trajectory cosine similarity, tensor dimensionality, and the current timestep) to dynamically balance step size (`lr_scale`) and momentum (`beta1_mod`) between early and late network blocks.

2. **Timestep-Aware Modulation:** Via a sinusoidal `TimestepEmbedding`, the optimizer perceives the current noise level $t$ of the diffusion batch and separates update regimes for coarse composition/anatomy versus fine surface textures.

3. **Dynamic Rank Gating (2D & 4D):** Automatically detects the rank axis in `linear` (`ndim == 2`) and `conv` (`ndim == 4`) matrices, evaluates gradient energy per rank channel, and softly suppresses noisy directions while amplifying meaningful ones.

4. **Pure BF16 + Stochastic Rounding (`copy_stochastic`):** Internal state buffers (`exp_avg`, `exp_avg_sq`, `prev_grad_dir`) are stored in `bfloat16` to save VRAM, step calculations run in `float32`, and writing updates back to `bf16` weights uses stochastic rounding from `optimizer_utils.py` - ensuring micro-updates never vanish regardless of `lr` or rank.

## Repository Change Map

| File | Purpose & Changes Made | Status |
| :--- | :--- | :---: |
| `toolkit/optimizers/OrakulTransformerOptimizer.py` | Implements `TimestepEmbedding`, `OrakulMetaController`, and `OrakulTransformerOptimizer` with `copy_stochastic`, `stochastic_grad_accummulation` (`step_hook`), 2D/4D rank gating, and `state_dict()` serialization. | Added |
| `toolkit/optimizer.py` | Registers `orakul` and `orakul_transformer` aliases in the `get_optimizer()` factory, forwarding `learning_rate` and `**optimizer_params`. | Modified |
| `extensions_built_in/sd_trainer/SDTrainer.py` | Collects mean `timesteps` in `train_single_accumulation` (`self._accum_timesteps`) and passes them to `opt.set_timestep(mean_t)` right before `self.optimizer.step()` in `hook_train_loop` (isolated via `hasattr`, zero impact on other optimizers). | Modified |
| `viking_train_hub_ru.py` & `viking_train_hub_en.py` | Integrates `[6] orakul` into the quick wizard and parameters menu, auto-creates architecture strategy folders `viking_train/brains/<arch>/`, manages `meta_controller_path` and `meta_train`, and strips `orakul`-specific keys when switching to standard optimizers. | Modified |

## Usage in YAML Config (Enabling, Freezing Brain & Switching Off)

### 1. How to Enable `OrakulTransformerOptimizer`

If you use the CLI hub (`viking_train_hub_ru.py` or `viking_train_hub_en.py`), simply select **`[6] orakul`** in the Quick Wizard or Parameters Menu  it will configure the target folder and parameters automatically.

If you edit your `.yaml` config manually, set `optimizer: orakul` (or `orakul_transformer` - **note the spelling with `k`, not `oracle`**) inside the `train:` block:

```yaml
train:
  dtype: bf16
  optimizer: orakul   # <-- exact name to enable (or "orakul_transformer")
  lr: 0.0002
  optimizer_params:
    weight_decay: 0.0001
    meta_controller_path: viking_train/brains/zimage/orakul_meta_v1.safetensors
    meta_train: true  # <-- true = actively train/update the brain; false = freeze brain (inference only)
    meta_warmup_steps: 100
    meta_save_every: 250
```

### 2. How to Turn Off Brain Training (`meta_train: false`)

By default, `meta_train` is set to `true` so the optimizer actively builds and updates the strategy cartridge. If you want to **stop training/modifying the brain** (for example, when using an already trained strategy cartridge or before switching configurations), you must explicitly set **`meta_train: false`** in your YAML config (or answer `n` to the *"Train brain in this run (meta_train)"* prompt in the CLI hub):

```yaml
  optimizer_params:
    weight_decay: 0.0001
    meta_controller_path: viking_train/brains/moss_image/orakul_meta_v1.safetensors
    meta_train: false  # <-- MANDATORY: keeps the pre-trained MOSS-Image cartridge frozen (read-only)
```

### 3. How to Disable `orakul` Completely & Switch to Another Optimizer

If you want to stop using `OrakulTransformerOptimizer` altogether and switch to a standard optimizer (such as `adamw8bit`, `adafactor`, `automagic`, `prodigy_8bit`, etc.):

* **Via the CLI Hub (Recommended / Automatic):** Open the Quick Wizard or Parameters Menu (`[8] Optimizer`) and pick any other optimizer (`[1]`–`[5]`). The hub automatically disables `meta_train` and strips all `orakul`-specific keys (`meta_controller_path`, `meta_train`, `meta_warmup_steps`, `meta_save_every`, `brain_path`, `meta_lr`, `svd_interval`, `rank_gating`) from `optimizer_params` before saving the YAML.

* **Manually in `.yaml`:** First ensure `meta_train: false` (or delete the `orakul` keys completely), change `optimizer:` to your chosen optimizer name, and leave only standard arguments in `optimizer_params:` (if you leave `meta_train` or `meta_controller_path` in the file while using `adamw8bit`, PyTorch/bitsandbytes will crash with an `unexpected keyword argument` error):

```yaml
train:
  dtype: bf16
  optimizer: adamw8bit   # <-- switched to another optimizer
  lr: 0.0002
  optimizer_params:
    weight_decay: 0.0001 # <-- all orakul keys (meta_train, meta_controller_path, etc.) removed
```

## Status & Roadmap

* [x] Core `OrakulTransformerOptimizer` implemented with `bf16` + `copy_stochastic` and `step_hook` gradient accumulation support.
* [x] Registered in `toolkit/optimizer.py` with diffusion `timesteps` forwarding from `SDTrainer.py`.
* [x] Per-architecture strategy cartridge isolation (`viking_train/brains/<arch>/`) implemented in `viking_train_hub_ru.py` and `viking_train_hub_en.py`.


|Strategy Cartridge Proof - Viking Monitor & Terminal Telemetry (3,000 Steps)| | | 
| :--- | :--- | :--- |
|![1](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/optimizer-orakul/opti-orakul1.png) | ![2](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/optimizer-orakul/opti-orakul2.png) | ![3](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/optimizer-orakul/opti-orakul3.png) |


> [!TIP]
>
> <details>
> <summary> <b> Benchmarks 11.12.2026 (RTX 4090 / Windows / Native BF16)</b></summary> 
>
>Profiled via **NVIDIA Nsight Systems 2026.3.1** (`cuda, nvtx`, `10 kHz` GPU metrics) on **RTX 4090 (24 GB)** + **i9-13900K** + **128 GB RAM**. Zero offloading, zero quantization.
>
>### 1. MOSS-Image (`Rank 128`, Native BF16)
>
>| Metric | Value | Notes |
>| :--- | :--- | :--- |
>| **Step Time (Steady State)** | `~2.1–2.3 s/step` | `~0.6 s` forward + `~1.5 s` backward & optimizer step |
>| **CUDA Time Split** | `90.5%` Kernels / `9.5%` Memory | PCIe transfers stop after model load (`~75s`) |
>| **Top Attention / GEMM Kernels** | `fmha_cutlassB_bf16` (`19.1%`) / `ampere_bf16_gemm` (`9.9%`) | Native BF16 compute without quantization fallback |
>| **VRAM Behavior** | Flat plateau within `23.6 GiB` | No leaks, no active `SysMem` paging during steps |
>
>👉 **[Folder Proof (Nsight Systems Screenshots, CSV Telemetry & Training Log)](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/tree/main/logs/Proof-Moss-11.12.2026)**
>
>| | | |
>|---|---|---|
>Nsight Systems Screenshots
>![1](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/Proof-Moss-11.12.2026/moss1.png) | ![2](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/Proof-Moss-11.12.2026/moss3.png) | ![3](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/Proof-Moss-11.12.2026/moss5.png) |
>
>
></details>


> [!TIP]
>
> <details>
> <summary> <b> Viking Train Hub - Interactive CLI (No Manual YAML Editing) (Update: 3/12/2026)</b></summary> 
>
>Для тех, кто не хочет каждый раз вручную копаться в `.yaml` конфигах, в тулкит встроен чистый консольный интерфейс (TUI) на русском и английском языках.
>
>**Запуск:**
>* `start_viking_ru.bat` - русская версия
>* `start_viking_hand.bat` - английская версия
>
>**Как это работает:**
>1. Внутри папки `viking_train` находится каталог `Template` с готовыми шаблонами под **все поддерживаемые модели** (21 архитектура: FLUX.1/2/3, Klein, Qwen-Image, Wan 2.2, HiDream, Chroma, Moss, Z-Image, LTX-2, OmniGen2 и др.).
>2. Выбираете нужный шаблон в пункте **[1]** - и сразу настраиваете обучение через **[2] Быстрая настройка** (имя, drag-and-drop папки датасета, разрешение, ранг, LR, квантование и выгрузка слоёв).
>3. Все параметры можно точечно подкрутить в пункте **[3]**, сохранить готовый конфиг в `viking_train` или сразу запустить обучение (**[5]**) с автоматическим сохранением лога.
>4. Пункт **[7] Загрузить сохранённый конфиг** позволяет в пару кликов выбрать любой ранее созданный `.yaml`, отредактировать параметры и сразу продолжить обучение.
>
>---
>
>## Viking Train Hub - Interactive CLI (No Manual YAML Editing)
>
>If you don't want to edit `.yaml` configuration files manually every time, the toolkit includes a clean interactive terminal interface (TUI) available in English and Russian.
>
>**Launch:**
>* `start_viking_hand.bat` - English version
>* `start_viking_ru.bat` - Russian version
>
>**Features:**
>1. Inside `viking_train`, the `Template` folder contains ready-to-use presets for **all supported models** (21 architectures: FLUX.1/2/3, Klein, Qwen-Image, Wan 2.2, HiDream, Chroma, Moss, Z-Image, LTX-2, OmniGen2, etc.).
>2. Pick a template via **[1] Select Template** and configure your run in **[2] Quick Setup** (model name, dataset folder drag-and-drop, resolution, rank, LR, quantization, and layer offloading).
>3. Fine-tune any parameter in **[3]**, export the YAML, or launch training directly (**[5]**) with automatic log saving.
>4. Use **[7] Load Saved Config** to pick any existing `.yaml` from `viking_train`, edit its parameters on the fly, and resume training immediately.
>
>
>| | | |
>|---|---|---|
>Viking Launcher
>![1](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/orakul_report/Viking%20Launcher1.png) | ![2](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/orakul_report/Viking%20Launcher2.png) | ![3](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/orakul_report/Viking%20Launcher3.png) |
>
>
></details>


> [!TIP]
> 
> > <details>
> > <summary> <b> MOSS Image (`moss_image`): Native BF8 Quantization & Viking Async Offload (Update: 29/11/2026)</b></summary>
> >
> >Full hardware-level memory management and quantization support has been integrated into the **MOSS-Image** (`OpenMOSS-Team/MOSS-Image-Base`) training pipeline, enabling zero-OOM LoRA/LoKr training across GPUs from **8 GB to 24+ GB VRAM**.
> >
> > ### Key Improvements
> >* **Viking Engine Double-Buffered Offloading (`layer_offloading`):** Pins a configurable percentage of transformer and text encoder layers into CPU RAM and streams them asynchronously via dual CUDA buffers (`_BouncingLinearFn`) without requiring quantization.
> >* **Native E5M2 (`bf8`) Quantization (`quantize` / `quantize_te`):** Compresses all 42 `MossImageTransformer` blocks and the `Qwen3.5-9B` text encoder in ~3 seconds on CPU/GPU, cutting VRAM footprint nearly in half while boosting iteration speed on Ada Lovelace Tensor Cores.
> >* **Hybrid Mode Support:** Quantization and layer offloading can be used independently or stacked together for entry-level 6–8 GB GPUs.
> >
> >---
> >
> > ### Recommended YAML Presets (`model:` section)
> >
> >| Target Hardware | `quantize` | `qtype` | `layer_offloading` | `offload_percent` | Peak VRAM (1024×1024, Rank 64) |
> >| :--- | :---: | :---: | :---: | :---: | :---: |
> >| **24 GB+ (RTX 3090 / 4090) - Pure Quality** | `false` | — | `false` | `1` | ~15.0 GB (`bf16` Uncompressed) |
> >| **12-16 GB (RTX 3060 12G / 4060 Ti / 4080) - Fast** | `true` | `bf8` | `false` | `1` | ~10.5 GB (~2.32 s/it on 4090) |
> >| **8-12 GB - Pure `bf16` (No Quantization)** | `false` | — | `true` | `0.75` | ~8.1 GB (~3.21 s/it on 4090) |
> >| **6-8 GB - Ultra-Low VRAM Combo** | `true` | `bf8` | `true` | `0.75` | ~5.0 GB |
> >
> > ### 📄 Example Configuration Snippet
> >
> >```yaml
> >    model:
> >      name_or_path: OpenMOSS-Team/MOSS-Image-Base
> >      arch: moss_image
> >      quantize: true
> >      qtype: bf8
> >      quantize_te: true
> >      qtype_te: bf8
> >      low_vram: false
> >      layer_offloading: false
> >      layer_offloading_text_encoder_percent: 0.75
> >      layer_offloading_transformer_percent: 0.75
> >      model_kwargs:
> >        match_target_res: false
> >
> >
> >```
> >Tip: Set quantize: false and layer_offloading: true (0.75) if you want 100% uncompressed bf16 precision on 8-12 GB GPUs. Set quantize: true and layer_offloading: false for maximum training throughput on 12+ GB GPUs.
> >
> </details>
>


> [!TIP]
> > <details>
> > <summary><b>Z-Image Base & Turbo (<code>zimage</code>): Native BF8 Quantization & Viking Async Offload (Update: 29/11/2026)</b></summary>
> >
> > Native **BF8 (E5M2)** quantization and **Viking Engine** double-buffered async layer offloading are now fully supported for the **Z-Image** 6B S³-DiT family (**Tongyi-MAI/Z-Image** & **Z-Image-Turbo** + **Qwen3** Text Encoder) under unified `arch: zimage`.
> >
> > ### Verified Benchmarks & VRAM Presets (1024×1024, Rank 64)
> >
> > | GPU Tier / Mode | `quantize` (`qtype`) | `quantize_te` (`qtype_te`) | `layer_offloading` | Peak VRAM | Speed (1024×1024) |
> > | :--- | :--- | :--- | :--- | :--- | :--- |
> > | **24 GB+ (RTX 3090 / 4090) - Pure BF16** | `false` | `false` | `false` | **18.4 GB** | Max Native |
> > | **16 GB (RTX 4060 Ti 16G / 4080) - Fast BF8** | `true` (`bf8`) | `true` (`bf8`) | `false` | **13.0 GB** | **2.64 s/it** |
> > | **12 GB (RTX 3060 12G / 4070) - Viking Offload** | `false` (`bf16`) | `false` (`bf16`) | `true` (`0.75`) | **10.5 GB** | **3.73 s/it** |
> > | **8 GB (Entry-Level Combo)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.75`) | **~6.5 GB** | Stable (No OOM) |
> >
> > *Note: Both **Z-Image (Base)** and **Z-Image-Turbo** use `arch: zimage` (specify `Tongyi-MAI/Z-Image` or `Tongyi-MAI/Z-Image-Turbo` in `name_or_path`). LoRA weights are automatically exported with ComfyUI-compatible `diffusion_model.` prefixes.*
> > </details>


> [!TIP]
> > <details>
> > <summary><b>HiDream-I1 & HiDream-E1 (<code>hidream</code> / <code>hidream_e1</code>): Native BF8 Quantization & Viking Async Offload (Update: 29/11/2026)</b></summary>
> >
> > Native **BF8 (E5M2)** CPU pre-quantization and **Viking Engine** double-buffered async layer offloading are now fully supported for the **HiDream** 17B MoE family (**HiDream-I1-Full/Dev/Fast** & **HiDream-E1** + **Llama-3.1-8B**, **T5-XXL**, **CLIP-L/G**) under `arch: hidream` and `arch: hidream_e1`.
> >
> > ### Verified Benchmarks & VRAM Presets (1024×1024, Rank 64)
> >
> > | Mode / Preset | `quantize` (`qtype`) | `quantize_te` (`qtype_te`) | `layer_offloading` | Peak VRAM | Shared GPU Swap | Speed (1024×1024) |
> > | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
> > | **Standard BF8 (No Offload - Upstream Behavior)** | `true` (`bf8`) | `true` (`bf8`) | `false` | **23.5 GB** (Ceiling) | 2.0 GB (WDDM Bottleneck) | 28.94 s/it |
> > | **16 GB+ GPUs - BF8 + Viking Async Offload (75%)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.75`) | **~13.5-14.5 GB** | **~0.2 GB (Zero Swap)** | **7.13 s/it (4.06× Faster!)** |
> > | **12 GB GPUs - BF8 + Maximum Viking Offload (90%)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.90`) | **~10.5-11.5 GB** | **~0.2 GB (Zero Swap)** | ~9-11 s/it |
> >
> > *Why is Viking Offload 4× faster than no offload on 24 GB cards? Without layer offloading, the 17B MoE transformer + 4 text encoders hit the 24 GB VRAM ceiling and spill 2 GB into slow Windows WDDM Shared GPU Memory. Viking Engine streams layers asynchronously through pinned CPU RAM, eliminating driver swap and unlocking full Tensor Core throughput on 12 GB – 24 GB consumer GPUs.*
> > </details>


> [!TIP]
> > <details>
> > <summary><b>Qwen-Image, Qwen-Image-Edit & EditPlus (<code>qwen_image</code> / <code>qwen_image_edit</code> / <code>qwen_image_edit_plus</code>): Native BF8 & Viking Async Offload (Update: 29/11/2026)</b></summary>
> >
> > Native **BF8 (E5M2)** CPU pre-quantization and **Viking Engine** double-buffered async layer offloading are now fully supported for the **Qwen-Image** family (**Qwen-Image 20B MMDiT**, **Qwen-Image-Edit**, **Qwen-Image-Edit-Plus**, and **Qwen2.5-VL**) under `arch: qwen_image`, `arch: qwen_image_edit`, and `arch: qwen_image_edit_plus`.
> >
> > ### Verified Benchmarks & VRAM Presets (1024×1024, Rank 64)
> >
> > | Preset / Target Hardware | `quantize` (`qtype`) | `quantize_te` (`qtype_te`) | `layer_offloading` | Peak VRAM | Shared GPU Swap | Speed (1024×1024) |
> > | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
> > | **16 GB+ GPUs - BF8 + Viking Async Offload (75%)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.75`) | **14.3 GB** | **0.1 GB (Zero Swap)** | **6.99 s/it** |
> > | **12 GB GPUs - BF8 + Maximum Viking Offload (90%)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.90`) | **~11.0-11.5 GB** | **0.1 GB (Zero Swap)** | ~8–10 s/it |
> >
> > *Why Viking Offload matters here: Upstream implementations overwrite `MemoryManager` hooks with explicit `.to(device)` calls on both the 20B transformer and Qwen2.5-VL encoder, forcing the full 40+ GB checkpoint into VRAM and causing WDDM swap or OOM on consumer cards. Viking Engine keeps tensors streaming asynchronously via pinned CPU RAM at full GPU power draw.*
> > </details>


> [!TIP]
> > <details>
> > <summary><b>FLUX.3 Image Klein (<code>flux3</code>): Native BF8 Quantization & Viking Async Offload (Update: 30/11/2026)</b></summary>
> >
> > Native **BF8 (E5M2)** CPU pre-quantization and **Viking Engine** double-buffered async layer offloading are now fully supported for **FLUX.3 Image Klein** (`black-forest-labs/flux-3-image-klein-base` + **Qwen3-VL-4B**) under `arch: flux3`.
> >
> > ### Verified Benchmarks & VRAM Presets (1024×1024, Rank 64)
> >
> > | Preset / Target Hardware | `quantize` (`qtype`) | `quantize_te` (`qtype_te`) | `layer_offloading` | Peak VRAM | Shared GPU Swap | Speed (1024×1024) |
> > | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
> > | **24 GB GPUs - Native BF16 (Baseline)** | `false` | `false` | `false` | ~19.5 GB | **0.1 GB (Zero Swap)** | **1.61 s/it** |
> > | **12 GB+ GPUs - Native BF8 (Zero Offload)** | `true` (`bf8`) | `true` (`bf8`) | `false` | **10.6 GB** | **0.1 GB (Zero Swap)** | **~1.63-1.73 s/it** |
> > | **8 GB GPUs - BF8 + Viking Async Offload (100%)** | `true` (`bf8`) | `true` (`bf8`) | `true` (`1.0`) | **~8.0 GB** | **0.1 GB (Zero Swap)** | **~2.6-2.7 s/it** |
> >
> > *Why this matters here: Quantizing all 33 core transformer blocks to native BF8 (E5M2) while preserving boundary layers (`final_layer`, `img_in`, `txt_in`, `time_in`, `vector_in`, `guidance_in`) and `Qwen3-VL-4B` `embed_tokens` in native `bf16` prevents `torchao` `AffineQuantizedTensor` dispatch errors on `adaLN_modulation` weight chunking and stops `.to(device)` calls from overriding Viking `MemoryManager` hooks. On 12 GB+ cards, BF8 runs with zero offloading at full native BF16 iteration speed; on 8 GB cards, Viking Async Offload eliminates WDDM Shared GPU Memory swap.*
> > </details>


> [!TIP]
> > <details>
> > <summary><b>Qwen-Image-2.1 (<code>qwen_image_2</code>): Native BF8 Quantization & Viking Async Offload (Update: 30/11/2026)</b></summary>
> >
> > Native **BF8 (E5M2)** quantization and **Viking Engine** async layer offloading are supported for **Qwen-Image-2.1** (7B Single-Stream DiT, 32 layers + **Qwen3-VL-8B** + VAE) under `arch: qwen_image_2`.
> >
> > ### VRAM Presets & Measured Speed (1024×1024, Rank 64)
> >
> > | Mode / Preset | `quantize` (`qtype`) | `quantize_te` (`qtype_te`) | `layer_offloading` | Notes | Measured Speed (1024×1024) |
> > | :--- | :--- | :--- | :--- | :--- | :--- |
> > | **24 GB (RTX 4090) - Fast BF8** | `true` (`bf8`) | `true` (`bf8`) | `false` (`0.0`) | Max throughput on 24 GB VRAM | **~2.84 s/it** |
> > | **24 GB (RTX 4090) - Viking Offload** | `true` (`bf8`) | `true` (`bf8`) | `true` (`0.75`) | Extra headroom for larger batches/res | **~3.21 s/it** |
> >
> > *Note: Specify `Qwen/Qwen-Image-2.1` in `name_or_path` and `arch: qwen_image_2`. LoRA weights export with ComfyUI-compatible prefixes.*
> > </details>


> [!NOTE]
>  
> <details>
> <summary><img src="https://flagcdn.com/w40/us.png" width="22" alt="US" /> <b> Hardware Compatibility: Not Just for RTX 4090!(RTX 30-Series, 40-Series & 50-Series Ready) </b></summary>
> 
> > Although **Viking Engine** was benchmarked and pushed to extreme ranks on an **RTX 4090 (24 GB)**, **any user with an NVIDIA RTX 30-series, 40-series, or 50-series GPU (from 8 GB to 24+ GB VRAM)** can clone this repository and train models right out of the box.
> >
> > ### GPU Architecture Breakdown
> > * **RTX 40-Series & 50-Series (Ada Lovelace `sm_89` / Blackwell - RTX 4060, 4060 Ti 8/16GB, 4070, 4080, 4090, 5070–5090):**
> >   * **100% Full Support.** Hardware FP8 (`E5M2` / `qtype: bf8`), native `bfloat16`, and double-buffered `Viking Engine` async offloading work at maximum efficiency.
> > * **RTX 30-Series (Ampere `sm_86` - RTX 3060 12GB, 3070, 3080, 3090):**
> >   * **Full `bf16` + Viking Offload Support.** Ampere natively supports `bfloat16` Tensor Cores. Use `quantize: false` with `layer_offloading: true` (`0.75`) to train heavy models like FLUX.2 or MOSS-Image in pure uncompressed `bf16` even on a 12 GB RTX 3060. *(Note: 30-series lacks hardware FP8 cores, so `qtype: bf8` falls back to software dequantization).*
> > * **RTX 20-Series / GTX 10-Series (Turing / Pascal `sm_75` and older - RTX 2060–2080 Ti, GTX 1080 Ti):**
> >   * **Not Supported.** Because the Viking Engine core enforces strict hardware `bfloat16` (`torch.bfloat16`) across all LoRA layers and training loops for zero-conversion speed, GPUs older than the RTX 30-series (which lack native `bf16` hardware support) are incompatible.
> >
> > ### Quick Setup Tip for 8–16 GB GPUs & 32 GB System RAM
> > * **8-12 GB VRAM:** Set `layer_offloading: true` (`0.75`) and `low_vram: false`.
> > * **32 GB System RAM:** Keep `layer_offloading_transformer_percent` between `0.50` and `0.75` and ensure you have a **32–64 GB Windows Pagefile** configured on your NVMe SSD to prevent host memory limits.
> 
> </details>
 
 
> <details>
> <summary><img src="https://flagcdn.com/w40/ua.png" width="22" alt="UA" /> <b> Сумісність із обладнанням: не лише для RTX 4090!(Підтримка серій RTX 30, 40 та 50) </b></summary>
>  
> > Хоча тестування **Viking Engine** та досягнення екстремальних показників продуктивності проводилися на відеокарті **RTX 4090 (24 ГБ)**, будь-який користувач із графічним процесором NVIDIA серії 30, 40 або 50 (з обсягом відеопам'яті від 8 ГБ до 24+ ГБ) може клонувати цей репозиторій і навчати моделі без додаткових налаштувань.
> >
> > ### Огляд архітектур графічних процесорів (GPU)
> > * **Серії RTX 40 та 50 (Ada Lovelace `sm_89` / Blackwell - RTX 4060, 4060 Ti 8/16 ГБ, 4070, 4080, 4090, 5070–5090):**
> >   * **Повна підтримка (100%).** Апаратна підтримка FP8 (`E5M2` / `qtype: bf8`), нативна підтримка `bfloat16`, а також асинхронне вивантаження даних (async offloading) у **Viking Engine** із використанням подвійної буферизації забезпечують максимальну ефективність.
> > * **Серія RTX 30 (Ampere `sm_86` - RTX 3060 12 ГБ, 3070, 3080, 3090):**
> >   * **Повна підтримка `bf16` та технології Viking Offload.** Архітектура Ampere має нативну підтримку формату `bfloat16` на тензорних ядрах (Tensor Cores). Використовуйте `quantize: false` разом із `layer_offloading: true` (`0.75`) для навчання «важких» моделей, таких як FLUX.2 або MOSS-Image, у форматі `bf16` без стиснення - навіть на відеокарті RTX 3060 із 12 ГБ пам’яті. *(Примітка: серія RTX 30 не має апаратних ядер для роботи з FP8, тому при виборі `qtype: bf8` виконуватиметься програмна деквантизація).*
> > * **Серії RTX 20 / GTX 10 (архітектури Turing / Pascal `sm_75` і старіші - наприклад, RTX 2060–2080 Ti, GTX 1080 Ti):**
> >   * **Не підтримуються.** Оскільки ядро ​​Viking Engine вимагає обов’язкової апаратної підтримки `bfloat16` (`torch.bfloat16`) для всіх шарів LoRA та циклів навчання (для забезпечення максимальної швидкості без необхідності перетворення даних), відеокарти старіших поколінь (до серії RTX 30), які не мають нативної апаратної підтримки `bf16`, є несумісними.
> >
> > ### Поради щодо швидкого налаштування для відеокарт із 8–16 ГБ пам’яті та 32 ГБ оперативної пам’яті (RAM)
> > * **8–12 ГБ відеопам’яті (VRAM):** Встановіть `layer_offloading: true` (`0.75`) та `low_vram: false`.
> > * **32 ГБ оперативної пам’яті (RAM):** Встановіть параметр `layer_offloading_transformer_percent` у діапазоні від `0.50` до `0.75`. Також переконайтеся, що у Windows налаштовано файл підкачки (pagefile) обсягом **32–64 ГБ** на вашому NVMe SSD - це допоможе уникнути проблем, пов’язаних з обмеженням обсягу системної пам’яті.
> 
> </details>
 
 
> <details>
> <summary><img src="https://flagcdn.com/w40/ru.png" width="22" alt="RU" /> <b> Совместимость с оборудованием: не только для RTX 4090!(Поддержка серий RTX 30, 40 и 50) </b></summary>
> 
> >
> > Хотя тестирование и проверка работы **Viking Engine** в экстремальных режимах проводились на видеокарте **RTX 4090 (24 ГБ)**, любой пользователь с графическим процессором NVIDIA серии **RTX 30, 40 или 50** (с объемом видеопамяти от 8 ГБ до 24+ ГБ) может клонировать этот репозиторий и сразу же приступить к обучению моделей.
> >
> > ### Обзор архитектур GPU
> > * **Серии RTX 40 и 50 (архитектуры Ada Lovelace `sm_89` / Blackwell  модели RTX 4060, 4060 Ti 8/16 ГБ, 4070, 4080, 4090, 5070–5090):**
> >   * **Полная поддержка.** Аппаратная реализация FP8 (`E5M2` / `qtype: bf8`), нативная поддержка `bfloat16` и технология асинхронной выгрузки данных (async offloading) в **Viking Engine** обеспечивают максимальную эффективность работы.
> > * **Серия RTX 30 (архитектура Ampere `sm_86` - модели RTX 3060 12 ГБ, 3070, 3080, 3090):**
> >   * **Полная поддержка `bf16` и технологии Viking Offload.** Архитектура Ampere обладает нативной поддержкой формата `bfloat16` в тензорных ядрах (Tensor Cores). Используйте `quantize: false` вместе с `layer_offloading: true` (`0.75`) для обучения тяжелых моделей (например, FLUX.2 или MOSS-Image) в исходном формате `bf16` без сжатия - даже на видеокарте RTX 3060 с 12 ГБ видеопамяти. *(Примечание: в серии RTX 30 отсутствуют аппаратные ядра для работы с FP8, поэтому при выборе `qtype: bf8` будет задействована программная деквантование).*
> > * **Серии RTX 20 / GTX 10 (архитектуры Turing / Pascal, `sm_75` и более старые — например, RTX 2060-2080 Ti, GTX 1080 Ti):**
> >   * **Не поддерживаются.** Поскольку ядро ​​Viking Engine требует обязательной аппаратной поддержки `bfloat16` (`torch.bfloat16`) для всех слоев LoRA и циклов обучения (чтобы избежать затрат времени на конвертацию данных), видеокарты старше серии RTX 30 (не имеющие нативной аппаратной поддержки `bf16`) несовместимы.
> >
> > ### Рекомендации по быстрой настройке для GPU с 8–16 ГБ видеопамяти и 32 ГБ оперативной памяти
> > * **8–12 ГБ видеопамяти (VRAM):** установите `layer_offloading: true` (`0.75`) и `low_vram: false`.
> > * **32 ГБ оперативной памяти (RAM):** установите параметр `layer_offloading_transformer_percent` в диапазоне от `0.50` до `0.75`. Также убедитесь, что в Windows настроен файл подкачки (pagefile) объемом **32–64 ГБ** на SSD-накопителе (NVMe) — это позволит избежать проблем, связанных с нехваткой системной памяти.
> 
> </details>
 
> [!IMPORTANT]
> > <details>
> > <summary><b>Fix for LoRA keys for MOSS-Image (ComfyUI) (<code>MOSS-Image</code>)</b></summary>
> >
> > In the initial commit adding support for **MOSS-Image (Base)**, LoRA weights were saved with the prefix `transformer.` instead of `diffusion_model.`. As a result, ComfyUI would skip these layers during loading (triggering a `[WARNING] lora key not loaded` message).
> >
> > This issue in `moss_image.py` has now been resolved; all new training runs will save the weights correctly. If you have already trained a LoRA using an earlier commit, there is **no need** to retrain the model. Simply create a file named `fix_moss_lora.py` locally, paste the code below into it, run the script (`python fix_moss_lora.py`), and drag your `.safetensors` file into the terminal window. A corrected version, named `*_fixed.safetensors`, will be generated in the same directory. >
> > ```python
> >import os
> > import sys
> > import safetensors.torch as st
> > from safetensors import safe_open
> >
> > src = sys.argv[1].strip('"') if len(sys.argv) > 1 else input("Drag & drop .safetensors file and press Enter: ").strip().strip('"')
> > dst = os.path.splitext(src)[0] + "_fixed.safetensors"
> >
> > with safe_open(src, framework="pt", device="cpu") as f:
> > metadata = f.metadata() or {}
> >
> > tensors = st.load_file(src, device="cpu")
> > fixed_tensors = {
> > ("diffusion_model." + k[len("transformer."):] if k.startswith("transformer.") else k): v
> > for k, v in tensors.items()
> > }
> >
> > st.save_file(fixed_tensors, dst, metadata=metadata)
> > print(f"\nDone! Saved fixed LoRA to:\n{dst}")
> > ```
>
> </details>

 
> [!TIP]
> **Wat is SVD monitor and why I implemented it**
>

## 📊 SVD Health Monitor  Как читать вывод в консоли / How to Read Console Output

Монитор в реальном времени показывает **эффективный ранг**  сколько выделенных осей (векторов внимания) нейросеть реально задействует под ваш датасет, а не просто «на бумаге» в конфиге.

### Расшифровка строк / Line-by-Line Breakdown

* **`-> Layer [lora_down]` (Строка 1 / Блок 1  Входная проекция / Input Projection)**
  * **RU:** Сжатие входных признаков в пространство заданного ранга. На старте заполнено шумом, поэтому обычно показывает максимум (`128/128`).
  * **EN:** Compresses input features into the target rank space. Initialized with noise, so it typically shows full capacity (`128/128`) from step 0.

* **`-> Layer [lora_up]` (Строка 2 / Блок 1  Обучаемые векторы внимания / Trainable Attention Vectors)**
  * **RU:** **Главный индикатор.** Показывает, сколько векторов внимания реально обучается и записывает стиль/персонажа в первом блоке сети. Если вы задали ранг `128`, а здесь потолок `35/128`  архитектура или датасет больше не требуют, повышать ранг выше `64` нет смысла.
  * **EN:** **Primary metric.** Shows how many attention vectors are actively learning and writing style/character features in the first block. If you set rank `128` and this caps at `35/128`, the architecture/dataset has reached its intrinsic limit  raising the rank further won't add detail.

* **`-> Layer [lora_down]` (Строка 3 / Блок 2  Входная проекция глубокого слоя / Deep Block Input)**
  * **RU:** Входной захват признаков в более глубоком слое трансформера.
  * **EN:** Input feature capture in a deeper transformer block.

* **`-> Layer [lora_up]` (Строка 4 / Блок 2  Обучаемые векторы глубокого слоя / Deep Block Trainable Vectors)**
  * **RU:** Количество обучаемых векторов внимания на глубоком уровне (отвечает за сложную композицию и тонкие детали). Часто раскрывается медленнее второго пункта (например, `99/128` → `104/128` по ходу обучения).
  * **EN:** Number of active trainable vectors in the deeper layer (responsible for complex composition and fine details). Typically wakes up more gradually than line 2 during training.

### Ключевые метрики / Key Metrics

* **`Active Axes = X/Y`** — сколько сингулярных осей (`X`) из заданного в конфиге ранга (`Y`) реально работают.
* **`Dominant Feature (Max SVD)`**  сила главного вектора (насколько плотно модель впитала основной стиль). Здоровый рабочий диапазон: **`0.5 – 1.5`**. Резкий скачок выше `2.0–2.5` сигнализирует о риске переобучения (пережатые цвета/артефакты).



> [!IMPORTANT]
> ## Update v2.2  Python 3.12 (`venv_312`) & MOSS-Image Support
> 
> ### What's New
> - **Single Python 3.12 Environment (`venv_312`)**: Standardized training setup on `venv_312` using `uv`, keeping your system Python (such as 3.10) untouched.
> - **MOSS-Image & Transformers 5.x**: Added full LoRA training support for MOSS-Image (`transformers==5.24.0`).
> - **Compatibility & Stability Fixes**: Updated import handling and fallbacks across model modules (`ltx2`, `moss_image`, Flux / Klein, and related files) so new and existing workflows coexist cleanly.
> - **Updater & Launcher Sync**: Updated `update_toolkit.bat` and `updater.py` (`exclude_items` and changelog) to target `venv_312`.

### Upgrading from Previous Versions
If you previously used an older `venv` (for example on Python 3.10):

1. Remove the old `venv` folder if no longer needed (or keep your system Python as-is).
2. Create a fresh `venv_312` environment on Python 3.12 using `uv`:

```bash
uv venv venv_312 --python 3.12
```

3. Activate `venv_312`, install PyTorch for your GPU/CUDA setup, and install dependencies from `requirements.txt`:

```bash
# Windows (PowerShell / CMD)
.\venv_312\Scripts\activate
# or Git Bash
source venv_312/Scripts/activate

uv pip install --no-cache-dir -r requirements.txt
```

4. Run `update_toolkit.bat` or `updater.py`  `venv_312`, `output`, `dataset`/`datasets`, `viking_train`, and `config.json` are excluded from overwrite during updates.



> [!IMPORTANT]
> #  ORAKUL STUDIO V2.1 MAJOR UPDATE
> ### Complete Architectural Overhaul | Maximum Speed ​​| Clean Terminal
>
> **Orakul Studio Toolkit** has transitioned to an entirely new, custom-built training core! We have unlocked peak performance on GPUs like the **RTX 4090 (24GB)** and higher.
>
> ⚡ **Training speed for Flux.3 image-klein-base:** up to **~1.5 seconds per iteration** (`1.5s/it`) using full weights with no latency or VRAM leaks!

---

## ⚠️ CRITICAL YAML SETTINGS

To achieve maximum speed on 24GB+ GPUs (RTX 4090 and more powerful), you **MUST** disable all legacy memory-saving workarounds in your `.yaml` configuration file:

```yaml
# ========================================================
# ORAKUL STUDIO v2.1 - OPTIMAL FLUX.3 CONFIGURATION
# ========================================================
engine:
offload: false   # DISABLED: Model stays entirely in VRAM; no offloading to CPU
low_vram: false  # DISABLED: Low-VRAM mode turned off for maximum FPS

###  Step-by-step guide to starting training

All commands should be executed sequentially from the repository's root directory.

Step 1. Activate the virtual environment
```bash
source venv/Scripts/activate

Step 2. Starting the training process with logs output to a file
python run.py viking_train/r128f3kleintest.yaml 2>&1 | tee "Log_r128f3kleintest.txt"

[!NOTE]

`source venv/Scripts/activate` activates an isolated Python environment.

`python run.py ...` initiates training based on the specified `.yaml` configuration file.

`2>&1 | tee "Log_....txt"` duplicates all console output into a text log file in real time.
=========================================================================================================
Note for Windows Users:
Do not use 2>&1 | tee inside native PowerShell or CMD. PowerShell's Tee-Object mutates \r carriage returns into newlines, ruining tqdm progress bars.

Recommended Launch Methods:

Git Bash / WSL2: python run.py ... 2>&1 | tee Log.txt (works correctly)

PowerShell (Direct): Run python run.py ... without shell redirection, or pass logging via Python/YAML config.
============================================================================================================
git clone https://github.com/OrakulStudio/ai-toolkit.git
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

If you encounter numpy.dtype errors or CUDA/Triton warnings, use the following commands to ensure your environment is set up correctly for high-performance training:

Fix NumPy/SciPy version conflicts:
pip install "numpy<2.0.0" scipy --force-reinstall
---

Configs go in viking_train/ folder.
---
training:
# Ready-to-use configuration templates with the correct flags are available in the /viking_train folder
```

> **Note for lower-end GPUs:** This configuration has been tested and optimized for the RTX 4090. For GPUs with less VRAM, these parameters will require individual testing. ---

## 🛠️ WHAT’S NEW IN V2.1?

### 1. 🚫 Complete Removal of Web-UI (Gradio / Streamlit)
We have **completely stripped out the web interface**. Say goodbye to memory-hungry browser UIs, freezing, and unnecessary CPU/VRAM overhead. The system now operates 100% autonomously, running locally and at maximum speed directly from the console.

### 2. 📊 Full Telemetry in the Progress Bar
Essential technical data is now displayed in real-time within the progress bar:
* **Current GPU voltage** and **operating frequency (MHz)**.
* Instantaneous **Loss** value.
* **System announcements:** Get notifications about system updates directly in your terminal perfect for those who don’t check GitHub often.

### 3. 📈 Orakul Viking Monitor (`MONITOR.py`)
If a digital Loss readout in the console isn’t enough for you, launch the visual monitor!
* A graph with **EMA (Exponential Moving Average) smoothing** lets you track convergence phases and stop the training process before overfitting occurs.
* Launch it with a **single click** using the `MONITOR.py` file no need to manually type commands into the CLI.

### 4. ⚡ Custom-Built Core
The entire logic for memory management and file streaming has been rewritten from scratch. The code is proprietary and optimized to achieve record-breaking speeds.

### 5. 🧬 SVD Health Monitor & Critical Alert System

A universal, real-time matrix diagnostic engine that inspects the internal structural geometry ($W = U \Sigma V^T$) of LoRA weights live during training. Compatible with **all ranks** (from Rank 8 up to Rank 2048+) and **any model architecture** (FLUX.1/2/3, Z-Image, HighDream, Video models, etc.).

---

### 📊 Diagnostic Parameters & Live Indicators

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`Layer [lora_down / lora_up]`** | Core Target | Separately evaluates the down-projection ($A$) and up-projection ($B$) weight matrices. |
| **`Active Axes`** | Health Status | Measures live rank utilization. Displays `(STABLE)` when feature dimensions remain healthy and active. |
| **`Dominant Feature (Max SVD)`** | Capacity Value | Tracks the maximum singular value ($\sigma_{\max}$) to monitor weight saturation and structural balance. |
| **`[!] SVD ALERT`** | **Critical Warning** | **Automated Early Warning System.** Triggers high-priority visual alerts (`critical changes at step X!`) instantly upon detecting gradient spikes, rank degradation, or structural shifts. |

---
![SVD Health Monitor](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/SVD%20Health%20Monitor/33.png)
![SVD Health Monitor](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/SVD%20Health%20Monitor/11.png)

### ⚡ Why It Matters

1. **Automated Gradient Explosion Prevention:** The `[!] SVD ALERT` system immediately flags weight instabilities and gradient spikes at the exact step they occur, preventing hours of wasted GPU compute before the loss graph even reflects the issue.
2. **Universal Compatibility:** Operates identically across all rank configurations (from lightweight Rank 16 to extreme Rank 2048) and any generative architecture (Image, Video, Multimodal).
3. **Beyond Standard Loss Curves:** Captures internal weight collapse, rank degradation, and overtraining long before visual artifacts appear in samples.

---
![SVD ALERT](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/SVD%20Health%20Monitor/22.png)

### 📊 Understanding the SVD Health Monitor (How to read the logs)

At startup and during training, the console displays 4 lines showing the status of the LoRA matrices:

```text
[SVD HEALTH MONITOR | Initial Baseline]
-> Layer [lora_down]: Active Axes = 128/128 | Dominant Feature (Max SVD) = 0.6617
-> Layer [lora_up]:   Active Axes = 128/128 | Dominant Feature (Max SVD) = 0.5185  <-- IMPORTANT POINT
-> Layer [lora_down]: Active Axes = 128/128 | Dominant Feature (Max SVD) = 0.6562
-> Layer [lora_up]:   Active Axes = 128/128 | Dominant Feature (Max SVD) = 0.3558
```
## 🔑 Key information for the user: 
The "Layer [lora_up]" line (the second line) is your primary indicator of efficiency. 
Regarding "Active Axes = X/Y": If your rank is set to 128 and it shows "128/128," the model is utilizing 100% of the vectors. 
If your rank is set to 128 but it shows "20/128," this is NOT an error. 
It simply means that, for the given task, the model only requires 20 vectors. 
The training is proceeding correctly; the remaining "excess" vectors are simply not being utilized. 
## 🚨 What should you do if an "[!] SVD ALERT" appears? 
If a red warning appears in the console "[!] SVD ALERT: 
critical changes at the step X!" do not panic, and do not immediately cancel the training. 
1. Open the `monitor.py` file.
2. On **line 13**, specify the name of your `.txt` log file:
LOG_FILE = "your_log.txt"
and examine the Loss graph: 
If the Loss value is trending steadily downward, everything is fine; the model has simply reorganized its vectors to accommodate a new element in the dataset. 
If the Loss value spikes toward infinity, a "gradient explosion" has occurred, and you should stop the training.


## 🔄 One-Click Auto-Updater & Synchronization

We have integrated a zero-config, fool-proof synchronization module (`updater.py` + `update_toolkit.bat`) that keeps your local environment up to date with the main branch without requiring manual Git operations or risk of merge conflicts.

### ⚡ Key Features:
* **One-Click Execution (`update_toolkit.bat`)**: Double-click to instantly activate your local environment, fetch the latest release commit from GitHub API, and run the update engine.
* **Safe-Update Core**: Automatically locks and preserves user-critical directories:
  * `viking_train/` (Custom YAML configurations)
  * `dataset/` (Training datasets & images)
  * `output/` (Checkpoints, LoRA weights & logs)
  * `venv/` (Python virtual environment)
  * `__pycache__/` (Python bytecode execution cache)
* **Real-Time Terminal Interface**: Displays formatted changelogs, commit hashes, and real-time unpack progress directly in the console.

---

### 🛠️ How It Works Under the Hood:
1. **API Handshake**: Performs a lightweight 2-second commit hash check against `OrakulStudio/AI-Toolkit-Windows11`.
2. **Version Diff & Changelog**: If an update is detected, it renders an ASCII banner and changelog panel before asking for user confirmation (`y/n`).
3. **Isolated Extraction**: Downloads the fresh repository archive to a temporary system directory, safely swapping core engine files while leaving all isolated user directories completely untouched.



## 🛣️ ROADMAP

Over the coming month, this new, high-speed custom core will be progressively integrated into all other supported model architectures (including **Flux.2**, **SDXL**, and more). *Screenshots of actual logs and confirmation of a speed of 1.5s/it are included in the release materials on GitHub.*


## 

| | | |
|---|---|---|
Metrics in screenshots
![1](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/Flux2-klein-base-logs-images/1.png) | ![2](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/Flux2-klein-base-logs-images/2.png) | ![3](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/Flux2-klein-base-logs-images/3.png) |

---


## Supported Models
**Image**

- [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) **(FLUX.3 Image Klein)**
- [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) **(FLUX.1)**
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) **(FLUX.2)**
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) **(FLUX.2-klein-base-4B)**
- [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) **(FLUX.2-klein-base-9B)**
- [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) **(SDXL)**
- [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) **(HiDream I1)**
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) **(Qwen-Image)**
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) **(Qwen-Image-2.1)**
- [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) **(Z-Image)**
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) **(Z-Image Turbo)**
- [lodestones/Chroma1-Base](https://huggingface.co/lodestones/Chroma1-Base/tree/main/transformer) **(Chroma)**
- [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) **(OmniGen2)**
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) **(MOSS-Image Base)**

**Instruction / Edit**

- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) **(FLUX.1-Kontext-dev)**
- [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) **(Qwen-Image-Edit)**
- [HiDream-ai/HiDream-E1-1](https://huggingface.co/HiDream-ai/HiDream-E1-1) **(HiDream E1)**



**Video**
- [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) **(Wan 2.2 14B)**
- [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) **(Wan 2.2 I2V 14B)**
- [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) **(Wan 2.2 TI2V 5B)**
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) **(LTX-2)**
 
---



---


# 🚨 IMPORTANT UPDATE: RANK 2048 BREAKTHROUGH FOR FLUX.2 (32B) ON CONSUMER GPU (16.10.2026)

> **Update Date:** October 2026 (Follow-up to the September 21 post)  
> **Target Hardware:** RTX 4090 (24GB VRAM) + 128GB RAM + Intel i9-13900K  
> **Status:** ⚡ Full Stability, Zero OOM, Maximum Tensor Core Occupancy  

---

## 🚀 Executive Summary & Critical Findings

In our previous update (21.09), we successfully ran extra-high **Rank 2048** training on a 32-billion parameter FLUX.2 model using `offload: 0.91`. 

However, after deep-dive profiling via **NVIDIA Nsight Systems** (`nsys`) and driver-level benchmarking, we identified a **critical architectural conflict**:

When the framework's default `low_vram` mode is enabled alongside **Viking Engine** (our custom Asynchronous CUDA Memory Manager), the two engines compete for memory control and CUDA streams at the WDDM / pinned-memory layer. This competition induces severe latency spikes (up to 750ms kernel launch delays) and suboptimal GPU occupancy.

By disabling `low_vram` and letting Viking Engine take full control, we eliminated stream contention, resulting in smooth asynchronous memory transfers and maximum compute throughput.

---

## 🛠 Recommended Configuration (YAML)

To achieve maximum training speed and zero OOM errors on a single 24GB GPU at Rank 2048:

```yaml
job: extension
config:
  name: r2048ftranspskin
  process:
  - type: diffusion_trainer
    training_folder: D:\AI_Models\ai-toolkit\output
    sqlite_db_path: D:\AI_Models\ai-toolkit\aitk_db.db
    device: cuda
    trigger_word: r2048ftranspskin
    performance_log_every: 10
    network:
      type: lora
      linear: 2048
      linear_alpha: 64    
      conv: 32            
      conv_alpha: 64      
      lokr_full_rank: true
      lokr_factor: -1
      network_kwargs:
        ignore_if_contains: []
    save:
      dtype: bf16
      save_every: 50
      max_step_saves_to_keep: 2
      save_format: diffusers
      push_to_hub: false
    datasets:
    - folder_path:  D:\AI_Models\datasets\modeldata\transporen
      mask_path: null
      mask_min_value: 0.1
      default_caption: ''
      caption_ext: txt
      caption_dropout_rate: 0.05
      cache_latents_to_disk: true
      is_reg: false
      network_weight: 1
      resolution:
      - 512
      controls: []
      shrink_video_to_frames: true
      num_frames: 1
      flip_x: false
      flip_y: false
      num_repeats: 1
      control_path_1: null
      control_path_2: null
      control_path_3: null
    train:
      batch_size: 1
      bypass_guidance_embedding: false
      steps: 100
      gradient_accumulation: 1
      train_unet: true
      train_text_encoder: false
      gradient_checkpointing: true
      noise_scheduler: flowmatch
      optimizer: adamw8bit
      timestep_type: weighted
      content_or_style: balanced
      optimizer_params:
        weight_decay: 0.0001
      unload_text_encoder: true
      cache_text_embeddings: false
      lr: 0.0001
      ema_config:
        use_ema: false
        ema_decay: 0.99
      skip_first_sample: true
      force_first_sample: false
      disable_sampling: true
      dtype: bf16
      diff_output_preservation: false
      diff_output_preservation_multiplier: 1
      diff_output_preservation_class: person
      switch_boundary_every: 1
      loss_type: mse
    logging:
      log_every: 1
      use_ui_logger: false
    model:
      name_or_path: black-forest-labs/FLUX.2-dev
      quantize: true
      qtype: bf8
      quantize_te: true
      qtype_te: bf8
      arch: flux2
      low_vram: false
      model_kwargs:
        match_target_res: false
      layer_offloading: true
      layer_offloading_text_encoder_percent: 0.71
      layer_offloading_transformer_percent: 0.71
    
meta:
  name: r2048ftranspskin
  version: '1.0'

```

### Why `offload: 0.71` + `low_vram: false`?
1. **`low_vram: false`**: Hands total memory control to Viking Engine's double-buffered async pipeline, removing framework overhead.
2. **`offload: 0.71`**: Frees PCIe bandwidth, ensuring high-speed pre-staging of weights in host RAM without choking CUDA execution streams.

---

## 📊 Nsight Systems Profiling Metrics

Our profiling session (`orakul_report2048.nsys-rep`) validates complete decoupling of compute and memory transfers:

* **Stream 7 (Default Compute Stream):**
  * **83.2%** of active execution time saturated with heavy `cutlass` and `ampere_bf16` GEMM operations.
* **Stream 13 (Dedicated Async Memory Stream):**
  * **90.2%** of stream time executing asynchronous Host-to-Device transfers.
  * Over **1.07 TB (Terabyte!)** of memory transferred H2D seamlessly across the session without stalling GPU compute kernels.

---

## 📁 Attached Artifacts & Benchmarks

* 📄 [r2048ftranspskin.yaml](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/r2048ftranspskin.yaml)` — Complete training configuration file.
* 📈 [orakul_report2048.nsys-rep](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/orakul_report2048.nsys-rep) — Raw Nsight Systems trace report.
* 📋 [ORAKUL_stats_output.txt](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/ORAKUL_stats_output.txt) — Summary of CUDA API and Kernel execution statistics.

---

---

## Nsight Systems trace report

| | | |
|---|---|---|
Metrics in screenshots
![1](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/%D0%A1%D0%BD%D0%B8%D0%BC%D0%BE%D0%BA%20%D1%8D%D0%BA%D1%80%D0%B0%D0%BD%D0%B0%20(1210).png) | ![2](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/%D0%A1%D0%BD%D0%B8%D0%BC%D0%BE%D0%BA%20%D1%8D%D0%BA%D1%80%D0%B0%D0%BD%D0%B0%20(1211).png) | ![3](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/%D0%A1%D0%BD%D0%B8%D0%BC%D0%BE%D0%BA%20%D1%8D%D0%BA%D1%80%D0%B0%D0%BD%D0%B0%20(1210).png) |

---

---

## Test

| | 
|---|
![R2048](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Report-Flux2D(32B)-Rank2048-ofload-0.71-Low-Ram-False-dataset-512x512/photo_2026-10-16_02-34-32.jpg) |

---


### 📊 FLUX.2 (32B BF8) VRAM & Offload Benchmarks (RTX 4090 24GB)

> **Hardware Context:** RTX 4090 (24GB GDDR6X) | Windows 11 WDDM Driver | Viking Async CUDA Memory Manager

---

#### 🎯 Quick Decision Matrix (Mode Selection)

| Mode | `offload` | Resolution | Rank | Cruising Speed ​​| Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stability Mode** *(Set & Forget)* | **`0.71`** | **512×512 / 1024×1024** | **16 – 2048** | **~8 s/it** (512×512)<br>**~16–20 s/it** (1024×1024)<br>**~100 s/it** (Rank 2048) | **Universal preset.** Overcomes memory fragmentation after frequent restarts, prevents WDDM spinlocks, and completely eliminates OOM (Out of Memory) errors at any rank. |
| **Performance Mode** *(Clean Boot)* | **`0.65`** | **1024×1024** | **16 – 128** | **~12–15 s/it** | **Maximum speed.** Requires high computational density (4096 tokens) within a "fresh" CUDA context to overlap weight transfers over the PCIe bus. | ---

#### 💡 Operational Mechanics and WDDM Behavior

1. **`offload: 0.71` (Absolute Stability Mode):**
* Frees up an additional **~2 GB of VRAM**, preventing the Windows WDDM driver from needing to defragment video memory during the micro-pauses between asynchronous CUDA streams. 
* Allows the asynchronous buffer to clear itself instantly: even if the initial step is delayed due to a heavily loaded system, the timing stabilizes to optimal, sustained values ​​by the second or third step.

2. **`offload: 0.65` (Maximum Compression Mode):**
* The hard limit for a native resolution of 1024×1024. 
* At resolutions below 1024×1024 (e.g., 512×512) or during frequent restarts, computations may execute too rapidly, triggering an **Async Stream Underflow**. With no available VRAM headroom, the WDDM driver enters a spinlock state (90+ s/it). In such scenarios, `offload: 0.71` must be used instead.

---

## Logs

**Rank 128 @ 512x512 / 1024x1024 Recovery Log (`offload: 0.71`):**

Set offload to 0.65 | Rank 128 at 1024x1024
[Log](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/1024x1024/Rank128-dataset1024x1024-ofload-0.65.txt)
## 1024x1024

| | 
|---|
![R128 1204x1024](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/1024x1024/1024x1024.png) |


Set offload to 0.71 | Rank 128 at 512x512
[Log](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/512x512/Log_Rank128-dataset512x512-ofload-0.71.txt)
### 512x512

| | 
|---|
![R128 512x512](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/512x512/512x512.png) |


> **TL;DR:** Do not run `low_vram` alongside custom asynchronous offloaders. Set `low_vram: false` and `offload: 0.71` in Viking Engine to train 12B FLUX2 models at Rank 2048 on consumer hardware with zero bottlenecks.


---
---

**High-performance LoRA training on RTX 4090** 

# AI-Toolkit (Windows 11 & Viking Engine Edition)

> ### ⚡ HYPER-SPEED BREAKTHROUGH BENCHMARK (17.09.2026)
> **Proved impossible: FLUX.2 Dev (~8B) Rank 1280 @ ~39s/it on a single RTX 4090 (24GB VRAM).**
> Fully resolved PCIe bandwidth bottlenecks and VRAM overflows during extreme-rank LoRA training.

| Parameter | Standard / Default | Orakul Optimized |
| :--- | :--- | :--- |
| **LoRA Rank** | 128 / 256 | **1280 (Extreme Density)** |
| **Iteration Speed** | ~65–70s / step | **~39–40s / step** |
| **Transformer Offload** | 0.75 – 0.85 | **0.65 (PCIe Bottleneck Bypass)** |
| **Power Consumption** | ~280–350W | **~136W (FP8 E5M2 Efficiency)** |
| **VRAM Stability** | High Risk / OOM on Checkpoints | **Zero OOM (Manual Latent Cache Eviction)** |

> [!IMPORTANT]
> **EN**
> ⚡ **CRITICAL PERFORMANCE NOTE: TRANSFORMER OFFLOAD RATIO**
>
> * **Ranks from 32 to 1024 (Standard & High-Rank):** Always set `offload = 0.75` *(Golden Ratio)*. This provides the ultimate balance between VRAM utilization and PCIe bus throughput (~6.5s/it).
> * **Rank 1280 (Extreme 8B Parameter LoRA):** Switch `offload = 0.65`. Keeping an extra 10% of transformer blocks directly in VRAM circumvents the severe PCIe bus bottleneck for massive adapter matrices, unlocking peak training speed (~39s/it).
> 
> *Do not use `0.65` for low/medium ranks, as it causes VRAM fragmentation and PCIe queueing.*


> [!IMPORTANT]
> **RU**
> ⚡ **КРИТИЧЕСКИ ВАЖНО: НАСТРОЙКА TRANSFORMER OFFLOAD RATIO**
>
> * **Ранги от 32 до 1024 (Стандарт):** Строго **`0.75`** *(Golden Ratio)*. Обеспечивает идеальный баланс VRAM и шины PCIe, отдавая стабильные **~6.5s на шаг**.
> * **Ранг 1280 (Экстремальный 8B LoRA):** Переключайте на **`0.65`**. Удержание ключевых слоёв базовой модели в VRAM полностью снимает пробки на шине PCIe при вычислении гигантских матриц адаптера, выбивая скорость **~39s на шаг**.
> 
> *Внимание: Не используйте `0.65` для стандартных рангов (128–512)  это вызовет фрагментацию VRAM и лишние микропростои шины.*

#### 🔑 Key Engineering Highlights:
* **PCIe Bottleneck Bypass:** Lowering `layer_offloading_transformer_percent` to `0.65` kept critical matrices inside GDDR6X, removing GPU stall states.
* **Zero-OOM Latent Cache Clearing:** Async RAM/VRAM cache clearing prevents memory leak spikes during step checkpoint saves.

## Logs: [HYPER-SPEED 17.09.2026](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/Flux2D_Logs_yaml_17.09.2026/r1280f2aivazovsky.txt)

## Configuration file: [yaml](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/Flux2D_Logs_yaml_17.09.2026/r1280f2aivazovsky.yaml)

**AI-Toolkit (Windows 11)** is a user-friendly, high-performance toolkit designed for training diffusion models on consumer-grade hardware. 

Built upon the  AI-Toolkit framework, this version has been extensively re-engineered to deliver server-grade training speeds and exceptional VRAM efficiency within the Windows 11 environment.
*Server-class speed on consumer hardware*

We don't compromise.

Hardware Performance: The Viking Engine is optimized for Windows not out of laziness, but because it provides direct, low level access to the RTX 4090's resources without any slowdowns.

Death to workarounds: Linux is beautiful when you're browsing the web. But when it comes to working with heavyweights, asynchronous memory streaming, and real computing resources, it turns into a patchwork of patches. We value our time and studio resources more than "pretty" fonts in the terminal.

Unique Architecture: Our optimizations are the result of extensive work with the Ada Lovelace architecture. It works where it's supposed to fast, predictable, and without surprises like broken drivers or incompatible libraries.

Orakul Studio is designed for those who want to get things done, not just "administer" systems. Our base is Windows. Our goal is results. Anything else is just a waste of time.
Linux is great for servers and clean code. But when you have two hours of daylight and need to run 200 steps to rank 1280, you don't care about a "proper kernel contract." You just want it to work.

So yes, my code is written for Windows. And it runs. If anyone wants to port the Viking Engine to Linux, they're welcome, I'm not opposed. But for now, I'll stick with where it's less of a hassle and more rewarding.

⚠️ Nevertheless, Linux support for the specialized Viking Engine is under active development.



**Contact and Support:**

For questions regarding the proprietary memory management layer, integration nuances, or non-standard configurations, please email me at   [orakulstorm@gmail.com](https://mail.google.com/mail/u/0/#inbox)

*Orakul Studio - Chernihiv, Ukraine 🇺🇦*

---

## ⚠️ STRICTLY FOR TERMINAL / CLI RUNNING ONLY

If you're one of the 400+ people who cloned this repository, forget about any web UIs for this pipeline.

This code was designed, rewritten, and optimized exclusively for directly running configuration files (.yaml) via the console.

### What breaks when running via the Web UI:

1. Dynamic Alpha  DOESN'T WORK AT ALL**
* This repository implements dynamic Alpha recalculation logic for correct weight scaling (Scale = Alpha / Rank). For example, when working with high ranks (Rank 128, Rank 512, Rank 1024), the system automatically calculates a fair scale (down to Scale = 0.5000), allowing the model to deeply learn the structure and physics of the material.
* **The web UI completely ignores this logic.** Almost all web wrappers under the hood forcibly overwrite this parameter and force a fixed Alpha = 16. At high ranks, this turns training into a dud: weight changes are suppressed, gradients tend to zero, the model visually "learns" without errors, but produces default output.

2. **Asynchronous Memory Manager (Async CUDA Memory Manager)  CRASHED**
* The logic for memory retention and low-level logging is optimized for the terminal's stdout.
* Web interfaces attempt to intercept and parse the string stream for their browser consoles. At best, this leads to a crash of the backend interface due to custom security prints; at worst, to a hidden downcast of tensor precision and gradient castration, so that a casual user doesn't simply "get a memory error."

### How to use the repository correctly:
* Run strictly through the console, directly from your virtual environment.
* If your process crashes while working with high ranks and dynamic alpha, **don't look for compromises in the code; instead, increase the system swap/pagefile**. The terminal works with your hardware without censorship or hidden precision reductions.

## What This Is

The original ai-toolkit is an excellent, flexible framework. This fork takes it in one specific direction: **maximum performance on RTX 4090 (Ada Lovelace, sm_89)**.

Not about making weak hardware work. About making strong hardware **fly**.


### ⚡ Benchmark & Performance Verification (FLUX.2-Dev / RTX 4090)

| LoRA Configuration | Speed (s/it) | VRAM Memory Status ||
| :--- | :--- | :--- | :--- |
| **Rank 128 (Optimized)** | **6.70s / 6.50s** | 24 GB (Zero OOM / Stable) | 
| **Rank 512 (Deep Gesture)** | **8.97s** | 24 GB (Double Buffered) | 
| **Rank 1024 (Extreme)** | **22.45s** | 24 GB (Full 8-bit Stack Forced) |
| **Rank 1280 (Extreme)** | **65.80s** | 24 GB (Full 8-bit Stack Forced) | 

---
---
## Benchmark - Flux2-dev, RTX 4090, Rank 128
[orakul_report_folder_logs](https://github.com/OrakulStudio/FLUX2-RANK-2048/tree/main/Offload%20Benchmarks/orakul_report)

<img width="3840" height="2160" alt="10" src="https://github.com/OrakulStudio/FLUX2-RANK-2048/raw/main/Offload%20Benchmarks/orakul_report/10.png" />
<img width="3840" height="2160" alt="3" src="https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/orakul_report/3.png" />
<img width="3840" height="2160" alt="8" src="https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/orakul_report/8.png" />

[orakul_report.txt](https://github.com/OrakulStudio/FLUX2-RANK-2048/blob/main/Offload%20Benchmarks/orakul_report/orakul_report.txt)


## Benchmark - Flux2-dev, RTX 4090, Rank 512

| Version | Speed | What Changed |
|---------|-------|-------------|
| Baseline (original) | 179 s/it | — |
| Viking v1 | 37 s/it | Double-buffer async CUDA |
| Viking v2 | 14 s/it | + bf16 weight forcing |
| Oracle-60 | 8.7 s/it | + Hardware FP8 + CPU prequant |
| **LEGEND** | **7.3 s/it** | **+ Full 8-bit stack (AdamW 8-bit)** |

**24.5× faster than baseline. Same hardware. Zero OOM at rank 1280 (7.8B trainable params).**

---

## Modified Files

### [toolkit/manager_modules.pyd](https://github.com/OrakulStudio/AI-Toolkit-Windows11/blob/main/toolkit/memory_management/manager_modules.pyd) — Viking Engine
**Double-buffered async weight streaming.**

While GPU computes layer N, weights for layer N+1 transfer in a parallel CUDA stream. Transfer disappears from the profiler entirely.

```python
> 🔒 **Orakul Studio Proprietary Tech**  
> Core architecture and high-performance memory optimization layers are closed-source. Distributed exclusively via compiled binary module. The repository is open, and the pipeline is fully functional and stable..
```

Also: CPU pinned memory for direct DMA from DRAM without CPU cache copy.

---

### [toolkit/quantize.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/toolkit/util/quantize.py)  Protocol Orakul-60
**Native FP8 (E5M2) for Ada Lovelace + CPU pre-quantization.**

RTX 4090 has native FP8 Tensor Cores. This activates them.  
CPU pre-quantizes transformer blocks before GPU load  PCIe bus freed.

```python
"bf8": Float8WeightOnlyConfig(weight_dtype=torch.float8_e5m2)
```

```
>>> [ORACLE-60] BF8 NATIVE (E5M2) DETECTED - CPU PRE-QUANT MODE
```

**Why E5M2:** preserves dynamic range like BF16. No "muddy faces" from aggressive quantization. Skin texture survives.

---

### [toolkit/lora_special.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/toolkit/lora_special.py)  Viking Override
**LoRA matrices born in bfloat16, not converted later.**

```python
# === VIKING OVERRIDE: ЖЕСТКИЙ BFLOAT16 ДЛЯ ВЕСОВ ===
dtype = torch.bfloat16
```

All Linear and Conv2d LoRA layers initialized directly in bf16. Half the memory at birth. PCIe transfer halved from step one.

**Also fixed:** Alpha/scale calculation for rank 1024.  
Original code skipped `.alpha` keys during save, causing **64× signal drop** at rank 1024 with alpha 64. Fixed and locked:

```python
# === ORAkul STANDART PASS (FIXED) ===
alpha_val = alpha if alpha is not None and alpha != 0 else lora_dim
self.scale = alpha_val / self.lora_dim
```

---

### [toolkit/network_mixins.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/toolkit/network_mixins.py)  Orakul-60 Alpha Fix
**The alpha skip bug that corrupted high-rank training.**

Lines that skipped `.alpha` keys for non-LoKR networks are permanently commented with explanation. The `lora_special.py` autopilot handles scale correctly now.

```python
# === [ORAkul-60] BLOCK: ЗАЩИТА ОТ МЫЛА ===
# These lines skipped Alpha for all types except LoKR.
# At Rank 1024, signal dropped 64x (Scale 16/1024 instead of 64/1024).
# KEEP DISABLED  lora_special.py autopilot handles this correctly.
```

---

### [toolkit/style.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/toolkit/style.py) — Perceptual Loss (Rewritten)
**VGG19 perceptual loss without the VRAM leak.**

Original had a critical bug: VGG19 was computing gradients for itself during perceptual loss calculation  wasting gigabytes of VRAM on a frozen reference network.

Fixed:
```python
# Freeze VGG19 completely — it's a reference, not a trainee
for param in cnn.parameters():
    param.requires_grad = False
```

Also: Gram matrix calculation replaced with hardware `torch.bmm` (Batch Matrix Multiply)  faster, cleaner, no nested function overhead.

**Use perceptual loss for:** Aivazovsky, watercolor, oil painting, charcoal, any artistic style where brushstroke texture matters more than pixel accuracy.

**Use MSE for:** portraits, photorealism, identity training.

---

### [toolkit/timer.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/toolkit/timer.py)  Timer Silenced
**CPU overhead from time polling eliminated.**

Original timer called `time.time()` on every micro-step of the pipeline — `predict_unet`, `backward`, `optimizer_step`, etc. Parasitic CPU load, log spam, potential micro-freeze points on PCIe bus under heavy load.

```python
def start(self, timer_name):
    return  # CPU freed

def stop(self, timer_name):
    return  # bus cleared

def print(self):
    for hook in self._after_print_hooks:
        hook({})  # engine hooks get empty dict, nothing breaks
    return
```

Result: cleaner logs, lower CPU load, stable PCIe bus under sustained training.

---

### [jobs/process/BaseSDTrainProcess.py](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/jobs/process/BaseSDTrainProcess.py)  bf16 Forcing
**Network forced to bfloat16 before training starts.**

```python
# Viking method  before network.apply_to()
# todo switch everything to proper mixed precision like this  ← ostris left this todo
self.network.force_to(self.device_torch, dtype=torch.bfloat16)
```

The `# todo` comment was already in the original source. We read it and implemented it.

---

## Two Training Modes

### Mode 1: Photorealism (Maximum Speed)
For portraits, faces, identity training. Pixel-accurate, fast.

```yaml
content_or_style: balanced
loss_type: mse
```

### Mode 2: Art Styles (Perceptual)
For Aivazovsky, watercolor, oil, charcoal. Learns brushstroke, not pixels.  
Uses ~1-2 GB more VRAM, ~20-30% slower, higher GPU voltage.

```yaml
content_or_style: style
loss_type: perceptual
```

Switch between modes by commenting/uncommenting  no config rewrite needed.

---

## Recommended Config

```yaml
network:
  type: lora
  linear: 1280          # rank 1280 = 7.8B trainable params
  linear_alpha: 64
  conv: 32
  conv_alpha: 64
  lokr_full_rank: true
  lokr_factor: -1

model:
  qtype: bf8            # Orakul-60 native FP8
  quantize_te: true
  qtype_te: bf8
  layer_offloading: true
  layer_offloading_transformer_percent: 0.91
```

---

## Launch

Web UI works but **sampling is disabled for maximum speed**.  
For real performance  terminal only:

```bash
# Activate environment
source venv/Scripts/activate

# Run training with full log capture
python run.py viking_train/your_config.yaml 2>&1 | tee "log_training.txt"
```

Configs go in `viking_train/` folder.

---

## Installation & Requirements

- RTX 4090 (24 GB)  optimized for Ada Lovelace sm_89
- 64+ GB RAM recommended (128 GB for rank 1280)
- Python 3.10+ / Linux or Windows 11

```bash
git clone https://github.com/OrakulStudio/ai-toolkit.git
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

If you encounter numpy.dtype errors or CUDA/Triton warnings, use the following commands to ensure your environment is set up correctly for high-performance training:

Fix NumPy/SciPy version conflicts:
pip install "numpy<2.0.0" scipy --force-reinstall
---

Configs go in viking_train/ folder.
---

```

## Supported Models
**Image**

- [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) **(FLUX.3 Image Klein)**
- [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) **(FLUX.1)**
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) **(FLUX.2)**
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) **(FLUX.2-klein-base-4B)**
- [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) **(FLUX.2-klein-base-9B)**
- [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) **(SDXL)**
- [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) **(HiDream I1)**
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) **(Qwen-Image)**
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) **(Qwen-Image-2.1)**
- [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) **(Z-Image)**
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) **(Z-Image Turbo)**
- [lodestones/Chroma1-Base](https://huggingface.co/lodestones/Chroma1-Base/tree/main/transformer) **(Chroma)**
- [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) **(OmniGen2)**
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) **(MOSS-Image Base)**

**Instruction / Edit**

- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) **(FLUX.1-Kontext-dev)**
- [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) **(Qwen-Image-Edit)**
- [HiDream-ai/HiDream-E1-1](https://huggingface.co/HiDream-ai/HiDream-E1-1) **(HiDream E1)**



**Video**
- [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) **(Wan 2.2 14B)**
- [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) **(Wan 2.2 I2V 14B)**
- [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) **(Wan 2.2 TI2V 5B)**
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) **(LTX-2)**
 
---


## Links

- 🐙 [github.com/OrakulStudio](https://github.com/OrakulStudio)
- 🤗 [huggingface.co/OrakulStorm](https://huggingface.co/OrakulStorm)
- 🎨 [civitai.com/user/orakul_studio](https://civitai.com/user/ORAKUL_STUDIO)

 ## 📜 License

This project is licensed under the **MIT License**  free for personal and commercial use. See the [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://members.opensource.org/user/roman-nykonov) file for details.

```

*The smell of the iron is stable. 🦊⚡*

*Chernihiv, Ukraine 🇺🇦 · Orakul Studio · 2026*
