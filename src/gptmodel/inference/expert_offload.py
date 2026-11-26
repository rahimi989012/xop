import torch
import torch.nn.functional as F

from ..core.moe import MoEFeedForward


def moe_param_ids(model):
    ids = set()
    for module in model.modules():
        if isinstance(module, MoEFeedForward):
            for p in module.parameters():
                ids.add(id(p))
    return ids


def _move_dense_to_device(root, device):
    for _, child in root.named_children():
        if isinstance(child, MoEFeedForward):
            child.gate.to(device)
            continue
        _move_dense_to_device(child, device)
    for p in root.parameters(recurse=False):
        p.data = p.data.to(device)
    for b in root.buffers(recurse=False):
        if not b.data.is_meta:
            b.data = b.data.to(device)


def _expert_tensors(expert):
    yield from expert.named_parameters(remove_duplicate=False)
    yield from expert.named_buffers()


class ExpertOffloader:
    def __init__(
        self,
        model,
        device=None,
        resident_experts=None,
        pinned=True,
        prefetch_previous=True,
    ):
        self.model = model
        self.device = torch.device(device) if device is not None else None
        self.pinned = pinned
        self.prefetch_previous = prefetch_previous
        self._resident_experts = resident_experts

        self._hooks = []
        self._modules = []
        self._capacity = {}
        self._host = {}
        self._gpu = {}
        self._resident = {}
        self._prev_needed = {}
        self._stream = None
        self._arrivals = {}
        self._post_events = {}
        self._seq = 0

        self.stats = {
            "forwards": 0,
            "experts_needed": 0,
            "expert_hits": 0,
            "expert_fetches": 0,
            "expert_evictions": 0,
        }

    @property
    def active(self):
        return bool(self._hooks)

    def attach(self):
        if not torch.cuda.is_available():
            return self
        if self.device is None or self.device.type != "cuda":
            return self
        if self.active:
            return self

        self._stream = torch.cuda.Stream(device=self.device)

        _move_dense_to_device(self.model, self.device)

        for block in self.model.blocks:
            for module in block.modules():
                if not isinstance(module, MoEFeedForward):
                    continue

                mid = id(module)
                self._modules.append(module)
                self._capacity[mid] = (
                    self._resident_experts
                    if self._resident_experts is not None
                    else min(module.num_experts, max(2 * module.top_k, module.top_k + 1))
                )
                self._resident[mid] = {}
                self._prev_needed[mid] = set()

                module.gate.to(self.device)

                for e, expert in enumerate(module.experts):
                    for pname, p in _expert_tensors(expert):
                        host = p.data.detach().cpu()
                        if self.pinned:
                            host = host.pin_memory()
                        self._host[(mid, e, pname)] = host
                        p.data = host

                self._hooks.append(
                    module.register_forward_pre_hook(self._make_pre_hook(module))
                )
                self._hooks.append(
                    module.register_forward_hook(self._make_post_hook(module))
                )

        return self

    def detach(self):
        if not self.active:
            return self

        for hook in self._hooks:
            hook.remove()
        self._hooks = []

        if self._stream is not None:
            self._stream.synchronize()
            torch.cuda.synchronize(self.device)

        for module in self._modules:
            mid = id(module)
            for e, expert in enumerate(module.experts):
                for pname, p in _expert_tensors(expert):
                    host = self._host.get((mid, e, pname))
                    if host is not None:
                        p.data = host

        self._gpu = {}
        self._arrivals = {}
        self._resident = {}
        return self

    def _needed_experts(self, module, x):
        x_flat = x.reshape(-1, x.size(-1))

        with torch.no_grad():
            gate_logits = module.gate(x_flat)
            gate_probs = F.softmax(gate_logits, dim=-1)
            indices = torch.topk(gate_probs, module.top_k, dim=-1).indices

        needed = set(indices.reshape(-1).unique().tolist())

        return needed

    def _make_pre_hook(self, module):
        mid = id(module)

        def hook(m, args):
            x = args[0]
            needed = self._needed_experts(module, x)
            prev = self._prev_needed.get(mid, set())

            want = set(needed)
            if self.prefetch_previous:
                want |= prev

            capacity = self._capacity[mid]
            resident = self._resident[mid]
            self._seq += 1
            self.stats["forwards"] += 1
            self.stats["experts_needed"] += len(needed)

            missing = [e for e in sorted(want) if e not in resident]

            evictable = [e for e in resident if e not in needed]
            while evictable and len(resident) + len(missing) > capacity:
                victim = evictable.pop(0)
                self._evict_expert(module, victim)
                del resident[victim]
                self.stats["expert_evictions"] += 1

            cur = torch.cuda.current_stream()

            with torch.cuda.stream(self._stream):
                for e in missing:
                    self._fetch_expert(module, e)
                    resident[e] = self._seq

            for e in needed:
                if e in resident:
                    resident[e] = self._seq
                    self.stats["expert_hits"] += 1

            for e in needed:
                arrival = self._arrivals.get((mid, e))
                if arrival is not None:
                    cur.wait_event(arrival)

            self._prev_needed[mid] = needed

        return hook

    def _make_post_hook(self, module):
        mid = id(module)

        def hook(m, args, output):
            done = torch.cuda.Event()
            done.record()
            self._post_events[mid] = done

        return hook

    def _fetch_expert(self, module, e):
        mid = id(module)
        for pname, p in _expert_tensors(module.experts[e]):
            host = self._host[(mid, e, pname)]
            gpu = host.to(self.device, non_blocking=True)
            self._gpu[(mid, e, pname)] = gpu
            p.data = gpu

        arrival = torch.cuda.Event()
        arrival.record(self._stream)
        self._arrivals[(mid, e)] = arrival
        self.stats["expert_fetches"] += 1

    def _evict_expert(self, module, e):
        mid = id(module)
        done = self._post_events.get(mid)
        if done is not None:
            self._stream.wait_event(done)

        for pname, p in _expert_tensors(module.experts[e]):
            self._gpu.pop((mid, e, pname), None)
            host = self._host.get((mid, e, pname))
            if host is not None:
                p.data = host

        self._arrivals.pop((mid, e), None)

    def hit_rate(self):
        if self.stats["experts_needed"] == 0:
            return 0.0
        return self.stats["expert_hits"] / self.stats["experts_needed"]


def offload_experts(
    model,
    device="cuda",
    resident_experts=None,
    pinned=True,
    prefetch_previous=True,
):
    offloader = ExpertOffloader(
        model,
        device=device,
        resident_experts=resident_experts,
        pinned=pinned,
        prefetch_previous=prefetch_previous,
    )
    offloader.attach()
    return offloader
