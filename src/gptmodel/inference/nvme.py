import json
import threading
from collections import deque
from pathlib import Path

import torch

from ..core.model import GPT

RESIDENT_MODULES = ("token_embedding", "norm", "fc_out")


def export_model_to_nvme(model, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "meta.json"

    if not meta_path.exists():
        for i, block in enumerate(model.blocks):
            torch.save(block.state_dict(), out_dir / f"layer_{i}.pt")

        resident = {}
        for name in RESIDENT_MODULES:
            module = getattr(model, name, None)
            if module is not None:
                resident[name] = module.state_dict()
        torch.save(resident, out_dir / "resident.pt")

        from ..core.checkpoint import model_config_dict
        from .quantize import QuantizedLinear

        config = model_config_dict(model)
        config["num_layers_exported"] = len(model.blocks)
        config["quantized"] = any(
            isinstance(m, QuantizedLinear) for m in model.blocks.modules()
        )
        meta_path.write_text(json.dumps(config))

    return out_dir


def load_model_from_nvme(layer_dir, device):
    layer_dir = Path(layer_dir)
    config = json.loads((layer_dir / "meta.json").read_text())

    model = GPT(
        vocab_size=config["vocab_size"],
        pad_id=config["pad_id"],
        embed_size=config["embed_size"],
        num_layers=config["num_layers"],
        heads=config["heads"],
        kv_heads=config.get("kv_heads"),
        dropout=config["dropout"],
        max_length=config["max_length"],
        use_checkpointing=config.get("use_checkpointing", False),
        rope_scaling_factor=config.get("rope_scaling_factor", 1.0),
        rope_scaling=config.get("rope_scaling"),
        window_size=config.get("window_size"),
        sink_tokens=config.get("sink_tokens", 0),
        use_moe=config.get("use_moe", False),
        num_experts=config.get("num_experts", 4),
        moe_top_k=config.get("moe_top_k", 2),
    )

    model = model.to(device)

    resident = torch.load(
        layer_dir / "resident.pt", map_location=device, weights_only=True
    )
    for name, state in resident.items():
        getattr(model, name).load_state_dict(state)

    if config.get("quantized"):
        from .quantize import quantize_model

        quantize_model(model, dtype=next(model.parameters()).dtype)

    for i, block in enumerate(model.blocks):
        state = torch.load(
            layer_dir / f"layer_{i}.pt",
            map_location=device,
            mmap=False,
            weights_only=True,
        )
        block.load_state_dict(state)

    model.fc_out.weight = model.token_embedding.weight

    return model.eval()


class NvmeTieredOffloader:
    def __init__(
        self,
        model,
        layer_dir,
        device=None,
        prefetch_depth=1,
        staging_slots=None,
        keep_resident_modules=RESIDENT_MODULES,
        pinned=True,
    ):
        self.model = model
        self.layer_dir = Path(layer_dir)
        self.device = torch.device(device) if device is not None else None
        self.prefetch_depth = max(0, int(prefetch_depth))
        self.staging_slots = staging_slots or (self.prefetch_depth + 2)
        self.keep_resident_modules = keep_resident_modules
        self.pinned = pinned

        self._hooks = []
        self._stream = None
        self._gpu = {}
        self._on_gpu = set()
        self._arrivals = {}
        self._done = {}
        self._parking = {}

        self._slots = [
            {"buffer": {}, "busy_event": None, "layer": None}
            for _ in range(self.staging_slots)
        ]
        self._staged = {}
        self._queue = deque()
        self._queued = set()
        self._inflight = set()
        self._errors = {}
        self._cv = threading.Condition()
        self._thread = None
        self._running = False

        self.stats = {
            "layers_staged": 0,
            "bytes_read": 0,
            "gpu_fetches": 0,
        }

    @property
    def active(self):
        return bool(self._hooks)

    def _iter_params(self, i):
        seen = set()
        for name, p in self.model.blocks[i].named_parameters(remove_duplicate=False):
            if id(p) not in seen:
                seen.add(id(p))
                yield name, p
        for name, b in self.model.blocks[i].named_buffers():
            if id(b) not in seen:
                seen.add(id(b))
                yield name, b

    def _parking_tensor(self, i, pname, p):
        key = (i, pname)
        tensor = self._parking.get(key)
        if tensor is None:
            tensor = torch.empty(p.shape, dtype=p.dtype)
            if self.pinned and torch.cuda.is_available():
                tensor = tensor.pin_memory()
            self._parking[key] = tensor
        return tensor

    def _park_layer(self, i):
        for pname, p in self._iter_params(i):
            p.data = self._parking_tensor(i, pname, p)
        self._on_gpu.discard(i)
        self._arrivals.pop(i, None)

    def attach(self):
        if not torch.cuda.is_available():
            return self
        if self.device is None or self.device.type != "cuda":
            return self
        if self.active:
            return self

        if not (self.layer_dir / "meta.json").exists():
            raise ValueError(f"{self.layer_dir} is not an exported NVMe layer directory")

        self._stream = torch.cuda.Stream(device=self.device)

        for name in self.keep_resident_modules:
            module = getattr(self.model, name, None)
            if module is not None:
                module.to(self.device)

        for i in range(len(self.model.blocks)):
            self._park_layer(i)

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

        for i, block in enumerate(self.model.blocks):
            self._hooks.append(
                block.register_forward_pre_hook(self._make_pre_hook(i))
            )
            self._hooks.append(
                block.register_forward_hook(self._make_post_hook(i))
            )

        self._request_staging(set(self._window(0)))

        return self

    def detach(self):
        if not self.active:
            return self

        for hook in self._hooks:
            hook.remove()
        self._hooks = []

        with self._cv:
            self._running = False
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join()

        if self._stream is not None:
            self._stream.synchronize()
            torch.cuda.synchronize(self.device)

        self._gpu = {}
        for i in range(len(self.model.blocks)):
            self._park_layer(i)
        self._staged = {}
        self._done = {}

        return self

    def _window(self, i):
        n = len(self.model.blocks)
        k = self.prefetch_depth
        return {(i + j) % n for j in range(k + 1)}

    def _make_pre_hook(self, i):
        def hook(module, args):
            window = self._window(i)

            if i in self._on_gpu:
                with self._cv:
                    slot = self._staged.pop(i, None)
                    if slot is not None:
                        slot["layer"] = None
                        slot["busy_event"] = None
                self._request_staging(
                    {j for j in window if j not in self._on_gpu}
                )
                self._evict_outside(window)
                torch.cuda.current_stream().wait_event(self._arrivals[i])
                return

            self._request_staging(
                {j for j in window if j not in self._on_gpu}
            )

            slot = self._wait_staged(i)

            with torch.cuda.stream(self._stream):
                for pname, p in self._iter_params(i):
                    buf = slot["buffer"][pname]
                    gpu = buf.to(self.device, non_blocking=True)
                    self._gpu[(i, pname)] = gpu
                    p.data = gpu

                self.stats["gpu_fetches"] += 1

                arrival = torch.cuda.Event()
                arrival.record(self._stream)
                self._arrivals[i] = arrival

                busy = torch.cuda.Event()
                busy.record(self._stream)

            with self._cv:
                slot["layer"] = None
                slot["busy_event"] = busy
                self._staged.pop(i, None)

            self._on_gpu.add(i)
            self._evict_outside(window)
            torch.cuda.current_stream().wait_event(self._arrivals[i])

        return hook

    def _evict_outside(self, window):
        for j in [j for j in self._on_gpu if j not in window]:
            done = self._done.get(j)
            if done is not None:
                self._stream.wait_event(done)
            for pname in list(self._gpu):
                if pname[0] == j:
                    self._gpu.pop(pname)
            self._park_layer(j)

    def _make_post_hook(self, i):
        def hook(module, args, output):
            done = torch.cuda.Event()
            done.record()
            self._done[i] = done

        return hook

    def _request_staging(self, layers):
        with self._cv:
            for layer in layers:
                if (
                    layer in self._staged
                    or layer in self._queued
                    or layer in self._inflight
                ):
                    continue
                self._queued.add(layer)
                self._queue.append(layer)
            self._cv.notify_all()

    def _wait_staged(self, i):
        with self._cv:
            while i not in self._staged:
                if i in self._errors:
                    raise RuntimeError(f"NVMe staging failed for layer {i}: {self._errors[i]}")
                if not self._running and i not in self._queued and i not in self._inflight:
                    raise RuntimeError(f"staging worker stopped before layer {i} was staged")
                self._cv.wait(timeout=1.0)
            return self._staged[i]

    def _acquire_slot(self):
        while self._running:
            for slot in self._slots:
                if slot["layer"] is not None:
                    continue
                ev = slot["busy_event"]
                if ev is None or ev.query():
                    return slot
            self._cv.wait(timeout=0.005)
        return None

    def _worker(self):
        while True:
            with self._cv:
                while self._running and not self._queue:
                    self._cv.wait()
                if not self._queue:
                    if not self._running:
                        return
                    continue
                layer = self._queue.popleft()
                self._queued.discard(layer)
                self._inflight.add(layer)
                slot = self._acquire_slot()

            if slot is None:
                with self._cv:
                    self._inflight.discard(layer)
                return

            try:
                path = self.layer_dir / f"layer_{layer}.pt"
                data = torch.load(
                    path, map_location="cpu", mmap=True, weights_only=True
                )
                nbytes = 0
                with torch.no_grad():
                    for pname, t in data.items():
                        buf = slot["buffer"].get(pname)
                        if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
                            buf = torch.empty(t.shape, dtype=t.dtype)
                            if self.pinned:
                                buf = buf.pin_memory()
                            slot["buffer"][pname] = buf
                        buf.copy_(t)
                        nbytes += t.numel() * t.element_size()
                del data
            except Exception as e:
                with self._cv:
                    self._errors[layer] = str(e)
                    self._inflight.discard(layer)
                    self._cv.notify_all()
                continue

            with self._cv:
                slot["layer"] = layer
                self._staged[layer] = slot
                self._inflight.discard(layer)
                self.stats["layers_staged"] += 1
                self.stats["bytes_read"] += nbytes
                self._cv.notify_all()


def offload_model_nvme(
    model,
    layer_dir,
    device="cuda",
    prefetch_depth=1,
    staging_slots=None,
):
    offloader = NvmeTieredOffloader(
        model,
        layer_dir,
        device=device,
        prefetch_depth=prefetch_depth,
        staging_slots=staging_slots,
    )
    offloader.attach()
    return offloader
