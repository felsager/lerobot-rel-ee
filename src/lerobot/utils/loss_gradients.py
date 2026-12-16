# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""How hard each training loss pulls on the VLM, and whether the losses pull against each other."""

from itertools import combinations
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from accelerate import Accelerator

# Norms and cosines are estimated from every 61st gradient entry, which keeps a 3B VLM at about 0.2 GB per
# loss. A prime stride cuts through all rows and columns of the weight matrices.
SAMPLE_STRIDE = 61


def supports_loss_gradients(policy: Any) -> bool:
    return all(hasattr(policy, name) for name in ("loss_weights", "weighted_losses", "shared_vlm_parameters"))


def loss_gradient_metrics(policy: Any, batch: Any, accelerator: "Accelerator") -> dict[str, float]:
    """Gradient norm of every weighted loss on the shared VLM weights, and the cosine of every pair.

    Costs one extra forward and one backward per loss. Call it on every rank with the unwrapped policy,
    between optimizer updates (it needs empty ``.grad``s and leaves them empty). The random state is
    restored, so logging does not change the training run. Losses without a gradient on the VLM, such as
    flow under knowledge insulation, are left out.
    """
    names = list(policy.loss_weights)  # the same on every rank, unlike the losses of one batch
    params = policy.shared_vlm_parameters()
    if any(param.grad is not None for param in params):
        raise RuntimeError("loss_gradient_metrics must run between optimizer updates, after zero_grad().")
    sizes = [len(range(0, param.numel(), SAMPLE_STRIDE)) for param in params]
    samples = torch.zeros(len(names), sum(sizes), device=accelerator.device)
    row = samples[0]

    def keep_sample(start: int, size: int):
        def hook(param: torch.Tensor) -> None:
            assert param.grad is not None
            row[start : start + size] = param.grad.reshape(-1)[::SAMPLE_STRIDE]
            param.grad = None  # never hold a full gradient of the VLM

        return hook

    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    handles = [
        param.register_post_accumulate_grad_hook(keep_sample(start, size))
        for param, start, size in zip(params, starts, sizes, strict=True)
    ]
    devices = [accelerator.device] if accelerator.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices):
            with accelerator.autocast():
                losses = policy.weighted_losses(batch)
            for i, (name, loss) in enumerate(losses.items()):
                row = samples[names.index(name)]
                loss.backward(inputs=params, retain_graph=i < len(losses) - 1)
    finally:
        for handle in handles:
            handle.remove()

    samples = accelerator.reduce(samples, reduction="mean")  # like DDP's gradients
    products = (samples @ samples.T).cpu() * SAMPLE_STRIDE
    norms = products.diagonal().sqrt()
    active = [i for i in range(len(names)) if norms[i] > 0]
    metrics = {f"loss_grad_norm/{names[i]}": norms[i].item() for i in active}
    for i, j in combinations(active, 2):
        metrics[f"loss_grad_cos/{names[i]}_{names[j]}"] = (products[i, j] / (norms[i] * norms[j])).item()
    return metrics
