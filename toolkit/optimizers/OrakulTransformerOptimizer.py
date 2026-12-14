import math
import os
from typing import Optional, Union
import torch
import torch.nn as nn
from torch.optim import Optimizer
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
from toolkit.optimizers.optimizer_utils import copy_stochastic, stochastic_grad_accummulation


class TimestepEmbedding(nn.Module):
    """Синусоидальный эмбеддинг таймстепа диффузии t -> d_model."""
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / half_dim
        )
        args = t.float().view(-1, 1) * freqs.view(1, -1)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.proj(emb)  # [1, d_model]


class OrakulMetaController(nn.Module):
    """
    Компактный Cross-Layer + Temporal Transformer-контроллер (съёмный мозг ~150 КБ).
    Принимает сжатую статистику по всем слоям и выдаёт:
      1. lr_scale: мультипликатор шага для каждого слоя (балансировка ранних/поздних блоков)
      2. beta1_mod: динамическую коррекцию момента (фильтрация шума ракурсов)
      3. rank_sharpness: коэффициент отсечения слабых рангов LoRA
    """
    def __init__(self, feature_dim: int = 6, d_model: int = 128, n_heads: int = 4, n_layers: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, d_model)
        self.t_embed = TimestepEmbedding(d_model)

        self.depth_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 3)

        # Нулевая инициализация головы: на старте оптимизатор ведёт себя плавно и стабильно
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, layer_stats: torch.Tensor, layer_depths: torch.Tensor, timestep: torch.Tensor):
        x = self.in_proj(layer_stats) + self.depth_mlp(layer_depths) + self.t_embed(timestep)
        x = x.unsqueeze(0)  # [1, N_layers, d_model]
        h = self.transformer(x).squeeze(0)  # [N_layers, d_model]
        out = self.head(h)  # [N_layers, 3]

        # При out == 0: sigmoid(1.0986123) = 0.75 -> lr_scale = 0.25 + 0.75 = 1.00 (строго заданный LR)
        # Диапазон [0.25 .. 1.25] — не даёт контроллеру самовольно удваивать шаг
        lr_scale = 0.25 + 1.0 * torch.sigmoid(out[:, 0] + 1.0986123)
        beta1_mod = 0.75 + 0.23 * torch.sigmoid(out[:, 1])       # [0.75 .. 0.98]
        rank_sharpness = 2.0 * torch.sigmoid(out[:, 2])          # [0.0 .. 2.0]

        return lr_scale, beta1_mod, rank_sharpness


class OrakulTransformerOptimizer(Optimizer):
    """
    Нативный BF16 контекстный оптимизатор для ai-toolkit (Orakul Studio).
    - Cross-Layer Attention между всеми слоями адаптера
    - Timestep-Aware модуляция по уровню шума t
    - Энергосбалансированный Dynamic Rank Gating для 2D (linear) и 4D (conv) матриц LoRA
    - Спящий Trust-Region и спектральный soft-ceiling против взрыва амплитуды
    - Self-Evolving MetaController с сохранением картриджей в .safetensors
    """
    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        meta_controller: Optional[nn.Module] = None,
        meta_controller_path: Optional[str] = None,
        meta_train: bool = False,
        meta_lr: float = 1e-4,
        meta_eps: float = 2e-3,
        meta_warmup_steps: int = 100,
        meta_save_every: int = 250,
        rank_gating: bool = True,
        max_peak_signal: float = 3.2,
        max_rel_step: float = 0.02,
        **kwargs,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

        self.meta_controller = meta_controller if meta_controller is not None else OrakulMetaController()
        self.meta_controller_path = meta_controller_path
        self.meta_train = bool(meta_train)
        self.meta_lr = float(meta_lr)
        self.meta_eps = float(meta_eps)
        self.meta_warmup_steps = int(meta_warmup_steps)
        self.meta_save_every = int(meta_save_every)

        # Параметры спящей защиты от разгона амплитуды и выбросов градиента
        self.max_peak_signal = float(max_peak_signal)
        self.max_rel_step = float(max_rel_step)

        if self.meta_controller_path is not None and os.path.isfile(self.meta_controller_path):
            if self.meta_controller_path.endswith(".safetensors"):
                ckpt = load_safetensors(self.meta_controller_path, device="cpu")
            else:
                ckpt = torch.load(self.meta_controller_path, map_location="cpu", weights_only=True)
            self.meta_controller.load_state_dict(ckpt)
            print(f"[Orakul] Загружен картридж мета-контроллера: {self.meta_controller_path}")
        elif self.meta_controller_path is not None and self.meta_train:
            print(f"[Orakul] Картридж не найден — инициализирован новый мозг (будет сохранён в {self.meta_controller_path})")

        self.meta_controller.eval()

        # Состояние для SPSA онлайн-эволюции мета-контроллера с бакетами по таймстепам
        self._global_step = 0
        self._num_t_buckets = 10
        self._bucket_loss_ema = [None] * self._num_t_buckets
        self._last_perturbation = None
        self._last_bucket_idx = None
        self._last_rel_loss = None

        self.rank_gating = rank_gating
        self.current_timestep = 500.0
        self.is_stochastic_rounding_accumulation = False

        # Регистрируем хуки стохастической аккумуляции градиентов для bf16
        self._all_params = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    self._all_params.append(p)
                    if p.dtype != torch.float32:
                        self.is_stochastic_rounding_accumulation = True
                        p.register_post_accumulate_grad_hook(
                            stochastic_grad_accummulation
                        )

        total = max(len(self._all_params) - 1, 1)
        self._param_depths = {
            p: idx / total for idx, p in enumerate(self._all_params)
        }

    def save_meta_controller(self, path: Optional[str] = None):
        """Сохраняет веса мета-контроллера в компактный .safetensors картридж."""
        target_path = path or self.meta_controller_path
        if not target_path:
            return
        parent_dir = os.path.dirname(os.path.abspath(target_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        cpu_state = {k: v.detach().cpu().contiguous() for k, v in self.meta_controller.state_dict().items()}
        if target_path.endswith(".safetensors"):
            save_safetensors(cpu_state, target_path)
        else:
            torch.save(cpu_state, target_path)

    def step_hook(self):
        """Переносит накопленные в _accum_grad градиенты перед шагом."""
        if not self.is_stochastic_rounding_accumulation:
            return
        for group in self.param_groups:
            for param in group["params"]:
                if param.requires_grad and hasattr(param, "_accum_grad"):
                    param.grad = param._accum_grad
                    del param._accum_grad

    def set_timestep(self, t: Union[float, torch.Tensor]):
        """Вызывается перед optimizer.step() в тренировочном цикле."""
        if isinstance(t, torch.Tensor):
            self.current_timestep = float(t.detach().mean().item())
        else:
            self.current_timestep = float(t)

    @torch.no_grad()
    def observe_loss(self, loss: Union[float, torch.Tensor]):
        """
        Вызывается из SDTrainer с текущим скалярным loss батча.
        Нормализует лосс по бакету таймстепа t и обновляет веса OrakulMetaController через SPSA.
        """
        if not self.meta_train:
            return

        loss_val = float(loss.detach().mean().item()) if isinstance(loss, torch.Tensor) else float(loss)
        if not math.isfinite(loss_val) or loss_val <= 0.0:
            return

        bucket = min(max(int(self.current_timestep / 1000.0 * self._num_t_buckets), 0), self._num_t_buckets - 1)
        ema = self._bucket_loss_ema[bucket]
        if ema is None:
            self._bucket_loss_ema[bucket] = loss_val
            rel_loss = 0.0
        else:
            rel_loss = (loss_val - ema) / (ema + 1e-8)
            self._bucket_loss_ema[bucket] = 0.95 * ema + 0.05 * loss_val

        if (
            self._global_step >= self.meta_warmup_steps
            and self._last_perturbation is not None
            and self._last_rel_loss is not None
        ):
            delta_perf = max(-0.25, min(0.25, rel_loss - self._last_rel_loss))
            # Демпфируем grad_scale, чтобы случайный шум батча не дёргал lr_scale
            grad_scale = max(-5.0, min(5.0, -delta_perf / (self.meta_eps + 1e-8)))
            decay = 1.0 / (1.0 + 0.0005 * max(0, self._global_step - self.meta_warmup_steps))
            eff_meta_lr = self.meta_lr * decay

            for p_mc, delta in zip(self.meta_controller.parameters(), self._last_perturbation):
                p_mc.data.add_(delta, alpha=eff_meta_lr * grad_scale)

            self.meta_controller.head.weight.data.clamp_(-1.0, 1.0)
            self.meta_controller.head.bias.data.clamp_(-1.0, 1.0)

        self._last_bucket_idx = bucket
        self._last_rel_loss = rel_loss

        if self.meta_controller_path and self._global_step > 0 and (self._global_step % self.meta_save_every == 0):
            self.save_meta_controller()

    def _apply_spsa_perturbation(self, sign: float):
        """Добавляет/убирает случайное Радемахеровское возмущение весов контроллера."""
        if self._last_perturbation is None:
            return
        for p_mc, delta in zip(self.meta_controller.parameters(), self._last_perturbation):
            p_mc.data.add_(delta, alpha=sign * self.meta_eps)

    def _compute_dynamic_rank_mask(self, grad: torch.Tensor, sharpness: float) -> torch.Tensor:
        """
        Энергосбалансированный Dynamic Rank Gating для 2D (linear) и 4D (conv) LoRA-матриц:
        перераспределяет вес между каналами ранга с сохранением средней энергии (mean == 1.0),
        не накачивая искусственно верхнее сингулярное значение.
        """
        if not self.rank_gating or grad.ndim not in (2, 4) or sharpness < 1e-3:
            return grad
        if grad.shape[0] == grad.shape[1]:
            return grad

        r_dim = 0 if grad.shape[0] < grad.shape[1] else 1
        reduce_dims = tuple(d for d in range(grad.ndim) if d != r_dim)

        channel_energy = grad.norm(dim=reduce_dims, keepdim=True) + 1e-8
        mean_energy = channel_energy.mean()
        rel_importance = channel_energy / mean_energy

        gate = torch.sigmoid(sharpness * (rel_importance - 1.0))
        gate = gate / (gate.mean() + 1e-8)
        return grad * gate

    def _apply_spectral_soft_ceiling(self, p_fp32: torch.Tensor, state: dict):
        """
        Спящий спектральный барьер (1 шаг power iteration):
        пока максимальное сингулярное значение (Peak Signal) <= max_peak_signal, не делает ничего.
        При превышении порога мягко стравливает излишек ТОЛЬКО с первой главной компоненты,
        не затрагивая тонкие детали остальных 127 векторов.
        """
        if self.max_peak_signal <= 0.0 or p_fp32.ndim not in (2, 4):
            return
        if min(p_fp32.shape[0], p_fp32.shape[1]) <= 1:
            return

        w_mat = p_fp32.view(p_fp32.shape[0], -1)
        u_bf16 = state.get("svd_u")
        if u_bf16 is None or u_bf16.shape[0] != w_mat.shape[0]:
            u = torch.randn(w_mat.shape[0], device=w_mat.device, dtype=torch.float32)
            u.div_(u.norm() + 1e-8)
        else:
            u = u_bf16.to(torch.float32)

        v = torch.mv(w_mat.t(), u)
        v_norm = v.norm()
        if v_norm <= 1e-8:
            return
        v.div_(v_norm)

        u_new = torch.mv(w_mat, v)
        sigma1 = u_new.norm()
        if sigma1 <= 1e-8:
            return
        u = u_new / sigma1
        state["svd_u"] = u.to(torch.bfloat16)

        if sigma1 > self.max_peak_signal:
            excess_ratio = float(((sigma1 - self.max_peak_signal) / sigma1).item())
            damping = min(excess_ratio * 0.25, 0.05)
            w_mat.sub_(torch.outer(u, v), alpha=damping * float(sigma1.item()))

    @torch.no_grad()
    def step(self, closure=None):
        self.step_hook()
        self._global_step += 1

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        active_params = []
        stats_list = []
        depths_list = []
        device = None

        # 1. Сбор сжатой статистики по всем слоям
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if device is None:
                    device = p.device

                grad = p.grad.detach().to(torch.float32)
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["prev_grad_dir"] = torch.zeros_like(p, dtype=torch.bfloat16)

                g_norm = grad.norm()
                w_norm = p.detach().to(torch.float32).norm() + 1e-8
                ratio = g_norm / w_norm

                prev_dir = state["prev_grad_dir"].to(torch.float32)
                prev_norm = prev_dir.norm()
                if prev_norm > 1e-8 and g_norm > 1e-8:
                    cos_sim = torch.sum(grad * prev_dir) / (g_norm * prev_norm)
                else:
                    cos_sim = torch.tensor(0.0, device=device)

                feat = torch.stack([
                    torch.log1p(g_norm),
                    torch.log1p(w_norm),
                    torch.clamp(ratio * 100.0, 0.0, 10.0),
                    cos_sim,
                    torch.tensor(float(p.ndim in (2, 4)), device=device),
                    torch.tensor(self.current_timestep / 1000.0, device=device),
                ])

                active_params.append((group, p, grad))
                stats_list.append(feat)
                depths_list.append(self._param_depths.get(p, 0.5))

        if not active_params:
            return loss

        if next(self.meta_controller.parameters()).device != device:
            self.meta_controller.to(device=device, dtype=torch.float32)

        layer_stats = torch.stack(stats_list, dim=0)
        layer_depths = torch.tensor(depths_list, device=device, dtype=torch.float32).unsqueeze(-1)
        t_tensor = torch.tensor([self.current_timestep], device=device, dtype=torch.float32)

        # 2. Если включён режим обучения мозга — генерируем SPSA-возмущение для оценки на следующем шаге
        use_spsa = self.meta_train and (self._global_step >= self.meta_warmup_steps)
        if use_spsa:
            self._last_perturbation = [
                torch.randint_like(p_mc, low=0, high=2) * 2.0 - 1.0
                for p_mc in self.meta_controller.parameters()
            ]
            self._apply_spsa_perturbation(+1.0)
        else:
            self._last_perturbation = None

        lr_scales, beta1_mods, rank_sharpnesses = self.meta_controller(
            layer_stats, layer_depths, t_tensor
        )

        if use_spsa:
            self._apply_spsa_perturbation(-1.0)

        # 3. Обновление весов в fp32 + спящий Trust-Region + стохастическое округление обратно в bf16
        for idx, (group, p, grad) in enumerate(active_params):
            state = self.state[p]
            state["step"] += 1
            step_num = state["step"]

            _, beta2 = group["betas"]
            beta1 = float(beta1_mods[idx].item())
            eff_lr = group["lr"] * float(lr_scales[idx].item())
            sharpness = float(rank_sharpnesses[idx].item())

            grad = self._compute_dynamic_rank_mask(grad, sharpness)

            p_fp32 = p.detach().to(torch.float32)

            if group["weight_decay"] != 0:
                p_fp32.mul_(1.0 - eff_lr * group["weight_decay"])

            exp_avg = state["exp_avg"].to(torch.float32)
            exp_avg_sq = state["exp_avg_sq"].to(torch.float32)

            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

            bias_correction1 = 1.0 - beta1 ** step_num
            bias_correction2 = 1.0 - beta2 ** step_num

            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
            step_size = eff_lr / bias_correction1

            delta = exp_avg.div(denom).mul_(step_size)

            # Спящий Trust-Region: срабатывает только при аномальном скачке, не трогая ранний старт с нуля
            if self.max_rel_step > 0.0:
                w_norm = p_fp32.norm()
                if w_norm > 1e-3:
                    delta_norm = delta.norm()
                    max_delta = self.max_rel_step * w_norm
                    if delta_norm > max_delta:
                        delta.mul_(max_delta / (delta_norm + 1e-8))

            p_fp32.sub_(delta)

            # Спящий спектральный soft-ceiling: держит Peak Signal в безопасном коридоре <= 3.2
            self._apply_spectral_soft_ceiling(p_fp32, state)

            copy_stochastic(p.data, p_fp32)
            copy_stochastic(state["exp_avg"], exp_avg)
            copy_stochastic(state["exp_avg_sq"], exp_avg_sq)
            state["prev_grad_dir"].copy_(grad.to(torch.bfloat16))

        return loss

    def state_dict(self):
        sd = super().state_dict()
        sd["meta_controller"] = self.meta_controller.state_dict()
        if self.meta_train and self.meta_controller_path:
            self.save_meta_controller()
        return sd

    def load_state_dict(self, state_dict):
        sd_copy = dict(state_dict)
        mc_state = sd_copy.pop("meta_controller", None)
        super().load_state_dict(sd_copy)
        if mc_state is not None:
            self.meta_controller.load_state_dict(mc_state)