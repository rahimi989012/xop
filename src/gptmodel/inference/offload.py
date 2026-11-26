import math

import torch


def plan_prefetch(transfer_time, compute_time, layer_bytes, budget_bytes, n_layers):
    if n_layers <= 0:
        return 0, 0

    per_layer_budget = int(layer_bytes)
    if per_layer_budget <= 0:
        return 0, n_layers

    fit = int(budget_bytes // per_layer_budget)
    if fit <= 0:
        return 0, 0

    k_needed = (
        n_layers
        if compute_time <= 0
        else max(1, math.ceil(transfer_time / compute_time))
    )

    k = max(0, min(k_needed, fit - 1, n_layers - 1))

    resident = max(0, min(fit - (k + 1), n_layers))

    return k, resident


def _iter_tensors(block):
    seen = set()
    for name, p in block.named_parameters(remove_duplicate=False):
        if id(p) not in seen:
            seen.add(id(p))
            yield name, p
    for name, b in block.named_buffers():
        if id(b) not in seen:
            seen.add(id(b))
            yield name, b


class LayerwiseOffloader:
    def __init__(
        self,
        model,
        device=None,
        prefetch_depth=1,
        pinned=True,
        resident=0,
        keep_resident_modules=("token_embedding", "norm", "fc_out"),
        exclude_param_ids=None,
    ):
        self.model = model
        self.device = torch.device(device) if device is not None else None
        self.prefetch_depth = max(0, int(prefetch_depth))
        self.resident = int(resident)
        self.pinned = pinned
        self.keep_resident_modules = keep_resident_modules
        self.exclude_param_ids = set(exclude_param_ids) if exclude_param_ids else set()

        self._hooks = []
        self._host = {}
        self._gpu = {}
        self._on_gpu = set()
        self._stream = None
        self._arrivals = {}
        self._done = {}
        self._compute_times = []
        self._transfer_time = None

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

        for name in self.keep_resident_modules:
            module = getattr(self.model, name, None)
            if module is not None:
                module.to(self.device)

        for i, block in enumerate(self.model.blocks):
            for pname, p in _iter_tensors(block):
                if id(p) in self.exclude_param_ids:
                    continue
                cpu = p.data.detach().cpu()
                if self.pinned:
                    cpu = cpu.pin_memory()
                self._host[(i, pname)] = cpu
                p.data = cpu
            self._on_gpu.discard(i)

        with torch.cuda.stream(self._stream):
            for j in self._window(0):
                self._fetch_layer(j)

        for i, block in enumerate(self.model.blocks):
            self._hooks.append(
                block.register_forward_pre_hook(self._make_pre_hook(i))
            )
            self._hooks.append(
                block.register_forward_hook(self._make_post_hook(i))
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

        for i, block in enumerate(self.model.blocks):
            for _, p in _iter_tensors(block):
                if id(p) in self.exclude_param_ids:
                    continue
                p.data = p.data.to(self.device)
            self._on_gpu.add(i)

        self._gpu = {}
        self._arrivals = {}
        self._done = {}
        return self

    def _window(self, i):
        n = len(self.model.blocks)
        k = self.prefetch_depth
        return {(i + j) % n for j in range(k + 1)}

    def _resident_set(self):
        return set(range(min(self.resident, len(self.model.blocks))))

    def _make_pre_hook(self, i):
        def hook(module, args):
            window = self._window(i)
            resident = self._resident_set()
            keep = window | resident

            evict = [j for j in self._on_gpu if j not in keep]
            fetch = [j for j in window if j not in self._on_gpu]

            with torch.cuda.stream(self._stream):
                for j in evict:
                    self._evict_layer(j)
                for j in fetch:
                    self._fetch_layer(j)

            arrival = self._arrivals.get(i)
            if arrival is not None:
                torch.cuda.current_stream().wait_event(arrival)

            self._on_gpu = (self._on_gpu - set(evict)) | set(fetch)

        return hook

    def _make_post_hook(self, i):
        def hook(module, args, output):
            done = torch.cuda.Event()
            done.record()
            self._done[i] = done

        return hook

    def _fetch_layer(self, i):
        block = self.model.blocks[i]
        for pname, p in _iter_tensors(block):
            if id(p) in self.exclude_param_ids:
                continue
            host = self._host[(i, pname)]
            gpu = host.to(self.device, non_blocking=True)
            self._gpu[(i, pname)] = gpu
            p.data = gpu

        arrival = torch.cuda.Event()
        arrival.record(self._stream)
        self._arrivals[i] = arrival

    def _evict_layer(self, i):
        done = self._done.get(i)
        if done is not None:
            self._stream.wait_event(done)

        block = self.model.blocks[i]
        for pname, p in _iter_tensors(block):
            if id(p) in self.exclude_param_ids:
                continue
            gpu = self._gpu.pop((i, pname), None)
            if gpu is None:
                continue
            host = self._host[(i, pname)]
            host.copy_(gpu, non_blocking=True)
            p.data = host

        self._arrivals.pop(i, None)

    def profile(self, input_ids, transfer_reps=3):
        if not torch.cuda.is_available() or self.device is None:
            return None

        was_active = self.active
        if not was_active:
            self.attach()

        starts = {}
        ends = {}

        def pre(i):
            def hook(module, args):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                starts[i] = ev
            return hook

        def post(i):
            def hook(module, args, output):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                ends[i] = ev
            return hook

        temp_hooks = []
        for i, block in enumerate(self.model.blocks):
            temp_hooks.append(block.register_forward_pre_hook(pre(i)))
            temp_hooks.append(block.register_forward_hook(post(i)))

        with torch.no_grad():
            self.model(input_ids.to(self.device))

        torch.cuda.synchronize(self.device)
        self._compute_times = [
            starts[i].elapsed_time(ends[i]) / 1000.0
            for i in range(len(self.model.blocks))
            if i in starts and i in ends
        ]

        for h in temp_hooks:
            h.remove()

        layer_params = [
            (_, p)
            for _, p in _iter_tensors(self.model.blocks[0])
            if id(p) not in self.exclude_param_ids
        ]
        n_bytes = sum(p.numel() * p.element_size() for _, p in layer_params)

        if 0 in self._on_gpu:
            with torch.cuda.stream(self._stream):
                self._evict_layer(0)
            self._on_gpu.discard(0)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self._stream):
            start.record()
            for _ in range(transfer_reps):
                self._fetch_layer(0)
                self._evict_layer(0)
            end.record()
        self._stream.synchronize()
        self._transfer_time = start.elapsed_time(end) / 1000.0 / max(1, transfer_reps)

        self._compute_time = (
            sum(self._compute_times) / len(self._compute_times)
            if self._compute_times
            else 0.0
        )

        return {
            "compute_time_per_layer": self._compute_time,
            "transfer_time_per_layer": self._transfer_time,
            "layer_bytes": n_bytes,
        }

    def auto_tune(self, input_ids, budget_bytes=None):
        stats = self.profile(input_ids)
        if stats is None:
            return None

        if budget_bytes is None:
            free, _ = torch.cuda.mem_get_info(self.device)
            budget_bytes = int(free * 0.5)

        n = len(self.model.blocks)
        k, resident = plan_prefetch(
            stats["transfer_time_per_layer"],
            stats["compute_time_per_layer"],
            stats["layer_bytes"],
            budget_bytes,
            n,
        )

        self.prefetch_depth = k
        self.resident = resident

        return {
            **stats,
            "prefetch_depth": k,
            "resident_layers": resident,
            "budget_bytes": budget_bytes,
        }


def offload_model(
    model,
    device="cuda",
    prefetch_depth=1,
    pinned=True,
    resident=0,
    auto=False,
    warmup_ids=None,
    budget_bytes=None,
    exclude_param_ids=None,
):
    offloader = LayerwiseOffloader(
        model,
        device=device,
        prefetch_depth=prefetch_depth,
        pinned=pinned,
        resident=resident,
        exclude_param_ids=exclude_param_ids,
    )
    offloader.attach()
    if auto and offloader.active:
        if warmup_ids is None:
            raise ValueError("auto=True requires warmup_ids for profiling")
        offloader.auto_tune(warmup_ids, budget_bytes=budget_bytes)
    return offloader
