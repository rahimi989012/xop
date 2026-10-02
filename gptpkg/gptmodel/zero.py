import torch


class OffloadAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        pinned=True,
    ):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self.pinned = pinned and torch.cuda.is_available()

    def _state_for(self, p):
        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p.data, device="cpu")
            state["exp_avg_sq"] = torch.zeros_like(p.data, device="cpu")
            state["master"] = p.data.detach().to("cpu").clone()
            if self.pinned:
                state["exp_avg"] = state["exp_avg"].pin_memory()
                state["exp_avg_sq"] = state["exp_avg_sq"].pin_memory()
                state["master"] = state["master"].pin_memory()
        return state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.detach().to("cpu", non_blocking=False)

                state = self._state_for(p)
                state["step"] += 1
                step = state["step"]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                master = state["master"]

                if p.data.dtype != master.dtype:
                    master.copy_(p.data.to(master.dtype))

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias1 = 1 - beta1**step
                bias2 = 1 - beta2**step

                step_size = lr / bias1
                bias_correction2_sqrt = bias2**0.5

                if wd != 0:
                    master.mul_(1 - lr * wd)

                denom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(eps)
                master.addcdiv_(exp_avg, denom, value=-step_size)

                p.data.copy_(master)

        return loss

    def _flat_params(self):
        return [p for g in self.param_groups for p in g["params"]]

    def state_dict(self):
        flat = self._flat_params()
        index = {id(p): i for i, p in enumerate(flat)}

        state_out = {}
        for p, st in self.state.items():
            if not st:
                continue
            state_out[index[id(p)]] = {
                "step": st["step"],
                "exp_avg": st["exp_avg"].detach().clone(),
                "exp_avg_sq": st["exp_avg_sq"].detach().clone(),
                "master": st["master"].detach().clone(),
            }

        groups = [
            {**g, "params": [index[id(p)] for p in g["params"]]}
            for g in self.param_groups
        ]
        return {"state": state_out, "param_groups": groups}

    def load_state_dict(self, state_dict):
        flat = self._flat_params()

        groups = []
        for g in state_dict["param_groups"]:
            g = dict(g)
            g["params"] = [flat[i] for i in g["params"]]
            groups.append(g)
        self.param_groups = groups

        self.state = {}
        for i, s in state_dict["state"].items():
            p = flat[int(i)]
            st = {
                "step": s["step"],
                "exp_avg": s["exp_avg"].to("cpu"),
                "exp_avg_sq": s["exp_avg_sq"].to("cpu"),
                "master": s["master"].to("cpu"),
            }
            if self.pinned:
                for k in ("exp_avg", "exp_avg_sq", "master"):
                    if not st[k].is_pinned():
                        st[k] = st[k].pin_memory()
            self.state[p] = st


def build_offload_optimizer(model, lr=3e-4, weight_decay=0.01, pinned=True):
    return OffloadAdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        pinned=pinned,
    )
