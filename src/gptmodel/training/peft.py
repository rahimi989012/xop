import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_PEFT_TARGETS = ("queries", "keys", "values", "qkv_proj", "fc_out", "w1", "w2", "gate_up_proj", "w3")


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer,
        rank=64,
        alpha=None,
        dropout=0.0,
        use_rslora=True,
        use_dora=False,
    ):
        super().__init__()
        self.base = base_layer
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else (2 * self.rank))
        self.use_rslora = bool(use_rslora)
        self.use_dora = bool(use_dora)
        self.scaling = self.alpha / math.sqrt(self.rank) if self.use_rslora else self.alpha / self.rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        if self.use_dora:
            with torch.no_grad():
                row_norm_sq = self.base.weight.float().pow(2).sum(dim=1)
                col_norm = row_norm_sq.clamp(min=1e-12).sqrt().to(dtype)
            self.register_buffer("base_norm_sq", row_norm_sq, persistent=False)
            self.magnitude = nn.Parameter(col_norm)
        else:
            self.register_buffer("base_norm_sq", None, persistent=False)
            self.register_parameter("magnitude", None)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def merged_weight(self):
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        w_eff = self.base.weight.float() + delta
        if self.use_dora and self.magnitude is not None:
            norm = w_eff.norm(dim=1, keepdim=True).clamp(min=1e-6)
            w_eff = w_eff * (self.magnitude.float().unsqueeze(1) / norm)
        return w_eff.to(self.base.weight.dtype)

    def _dora_row_norm(self):
        with torch.no_grad():
            wa = F.linear(self.base.weight, self.lora_A).float()
            b_f = self.lora_B.float()
            a_f = self.lora_A.float()
            cross = (b_f * wa).sum(dim=1)
            aa = a_f @ a_f.t()
            ba_sq = ((b_f @ aa) * b_f).sum(dim=1)
            norm_sq = self.base_norm_sq + (2.0 * self.scaling) * cross + (self.scaling * self.scaling) * ba_sq
            return norm_sq.clamp(min=1e-12).sqrt()

    def forward(self, x):
        if not self.use_dora:
            base_out = self.base(x)
            lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
            return base_out + lora_out * self.scaling

        base_no_bias = F.linear(x, self.base.weight, None)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        combined = base_no_bias + lora_out
        w_norm = self._dora_row_norm()
        scale = (self.magnitude.float() / w_norm).to(x.dtype)
        out = combined * scale
        if self.base.bias is not None:
            out = out + self.base.bias
        return out


def _get_parent_and_attr(root, dotted_name):
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_peft(
    model,
    mode="dora",
    rank=64,
    alpha=None,
    dropout=0.0,
    targets=DEFAULT_PEFT_TARGETS,
):
    if mode not in ("lora", "rslora", "dora"):
        raise ValueError(f"Unsupported PEFT mode: {mode}")

    for p in model.parameters():
        p.requires_grad_(False)

    use_rslora = mode in ("rslora", "dora")
    use_dora = mode == "dora"
    target_set = set(targets)
    wrapped = []

    named = list(model.named_modules())
    for full_name, mod in named:
        if not isinstance(mod, nn.Linear):
            continue
        if full_name == "fc_out":
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in target_set:
            continue
        parent, attr = _get_parent_and_attr(model, full_name)
        if isinstance(parent, LoRALinear):
            continue
        setattr(
            parent,
            attr,
            LoRALinear(
                mod,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                use_rslora=use_rslora,
                use_dora=use_dora,
            ),
        )
        wrapped.append(full_name)

    all_params = list(set(model.parameters()))
    total_params = sum(p.numel() for p in all_params)
    trainable_params = sum(p.numel() for p in all_params if p.requires_grad)
    return {
        "mode": mode,
        "rank": rank,
        "alpha": alpha if alpha is not None else (2 * rank),
        "wrapped_count": len(wrapped),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": (100.0 * trainable_params / max(total_params, 1)),
    }


def has_peft_adapters(model):
    return any(isinstance(m, LoRALinear) for m in model.modules())


def peft_adapter_state_dict(model):
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            out[f"{name}.lora_A"] = mod.lora_A.detach().cpu()
            out[f"{name}.lora_B"] = mod.lora_B.detach().cpu()
            if mod.magnitude is not None:
                out[f"{name}.magnitude"] = mod.magnitude.detach().cpu()
    return out


def load_peft_adapter_state_dict(model, adapter_sd):
    loaded = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        ka = f"{name}.lora_A"
        kb = f"{name}.lora_B"
        km = f"{name}.magnitude"
        if ka in adapter_sd:
            mod.lora_A.data.copy_(adapter_sd[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            loaded += 1
        if kb in adapter_sd:
            mod.lora_B.data.copy_(adapter_sd[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        if km in adapter_sd and mod.magnitude is not None:
            mod.magnitude.data.copy_(adapter_sd[km].to(device=mod.magnitude.device, dtype=mod.magnitude.dtype))
    return loaded


def build_peft_param_groups(model, lr, weight_decay=0.0, lora_plus_ratio=8.0):
    a_params = []
    b_params = []
    mag_params = []
    other_params = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.endswith(".lora_B"):
            b_params.append(p)
        elif name.endswith(".lora_A"):
            a_params.append(p)
        elif name.endswith(".magnitude"):
            mag_params.append(p)
        else:
            other_params.append(p)

    groups = []
    if a_params:
        groups.append({"params": a_params, "lr": lr, "weight_decay": weight_decay})
    if b_params:
        groups.append({"params": b_params, "lr": lr * float(lora_plus_ratio), "weight_decay": weight_decay})
    if mag_params:
        groups.append({"params": mag_params, "lr": lr, "weight_decay": 0.0})
    if other_params:
        groups.append({"params": other_params, "lr": lr, "weight_decay": weight_decay})
    return groups


def export_merged_state_dict(model):
    merged = {}
    skip_prefixes = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            skip_prefixes.append(name + ".")
            with torch.no_grad():
                merged[f"{name}.weight"] = mod.merged_weight().detach()
                if mod.base.bias is not None:
                    merged[f"{name}.bias"] = mod.base.bias.detach()

    for key, val in model.state_dict().items():
        if any(key.startswith(pref) for pref in skip_prefixes):
            continue
        merged[key] = val.detach()
    return merged


def merge_peft_weights(model):
    targets = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]
    for name, mod in targets:
        with torch.no_grad():
            w = mod.merged_weight()
            new_lin = nn.Linear(
                mod.in_features,
                mod.out_features,
                bias=(mod.base.bias is not None),
                device=w.device,
                dtype=w.dtype,
            )
            new_lin.weight.data.copy_(w)
            if mod.base.bias is not None:
                new_lin.bias.data.copy_(mod.base.bias.data)
        parent, attr = _get_parent_and_attr(model, name)
        setattr(parent, attr, new_lin)
    return model
