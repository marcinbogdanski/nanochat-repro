"""Capture a training microbatch; optimizers, schedules and data loading stay eager."""
import torch


class TrainingGraph:
    def __init__(self, model, x, y, grad_accum):
        if model.get_device().type != "cuda" or not model.training:
            raise ValueError("Training graphs require a CUDA model in training mode")
        if model.config.moe_enable or model.enable_metrics:
            raise ValueError("Training graphs currently require a dense model without metrics")
        if model._compiled_layer_regions is None:
            raise ValueError("Compile model regions before preparing a training graph")
        if grad_accum < 1:
            raise ValueError("grad_accum must be positive")
        self.model = model
        self.x, self.y = x.clone(), y.clone()
        self.grad_accum = grad_accum
        # Preserve distributed Muon's existing gradient views. AdamW and solo
        # optimizers must also retain their .grad storage between replays.
        for p in model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.gradients = tuple(p.grad for p in self.parameters)
        device = model.get_device()
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device]):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward_backward()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.zero_grad()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.loss = self._forward_backward()
            self.zero_grad()

    def _forward_backward(self):
        _, loss, _ = self.model(self.x, self.y, return_logits=False,
                                use_compiled_if_available=True)
        loss = loss / self.grad_accum
        loss.backward()
        return loss.detach()

    def zero_grad(self):
        for grad in self.gradients:
            grad.zero_()

    def replay(self, x, y):
        if x.shape != self.x.shape or y.shape != self.y.shape:
            raise ValueError("Training graph input shapes must remain fixed")
        if x.dtype != self.x.dtype or y.dtype != self.y.dtype or x.device != self.x.device or y.device != self.y.device:
            raise ValueError("Training graph input dtypes and devices must remain fixed")
        if any(p.grad is not grad for p, grad in zip(self.parameters, self.gradients)):
            raise RuntimeError("Training graph gradients were replaced; use zero_grad(set_to_none=False)")
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        # This scalar is overwritten by the next replay: accumulate or clone it.
        return self.loss
