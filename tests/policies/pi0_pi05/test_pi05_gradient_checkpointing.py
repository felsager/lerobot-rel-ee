#!/usr/bin/env python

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

"""PI0.5's gradient checkpointing covers every way the backbone runs, on a tiny model."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    GemmaConfig,
    PaliGemmaWithExpertModel,
    PI05Pytorch,
)

BATCH, TOKENS, WIDTH, DEPTH = 2, 6, 64, 2


def _core() -> SimpleNamespace:
    """Return the parts of ``PI05Pytorch`` that its checkpointing switches touch."""
    torch.manual_seed(0)
    tiny = GemmaConfig(width=WIDTH, depth=DEPTH, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
    backbone = PaliGemmaWithExpertModel(tiny, tiny, use_adarms=[False, True], precision=torch.float32)
    backbone.paligemma.model.vision_tower = torch.nn.Identity()
    backbone.train()
    return SimpleNamespace(paligemma_with_expert=backbone, use_hf_vision_checkpointing_api=False)


def _run(backbone, *, with_suffix: bool):
    """Return the VLM gradients and how often its MLPs started, recomputation included."""
    generator = torch.Generator().manual_seed(1)
    prefix = torch.randn(BATCH, TOKENS, WIDTH, generator=generator)
    suffix = torch.randn(BATCH, TOKENS, WIDTH, generator=generator) if with_suffix else None
    length = TOKENS * (2 if with_suffix else 1)
    layers = backbone.paligemma.model.language_model.layers
    calls = []
    # Count starts: recomputation stops inside the MLP once the last saved tensor is back.
    hooks = [layer.mlp.register_forward_pre_hook(lambda *_: calls.append(1)) for layer in layers]
    backbone.zero_grad(set_to_none=True)
    (prefix_out, _), _ = backbone.forward(
        attention_mask=torch.zeros(BATCH, 1, length, length),
        position_ids=torch.arange(length).expand(BATCH, -1),
        inputs_embeds=[prefix, suffix],
        use_cache=False,
        adarms_cond=[None, torch.randn(BATCH, WIDTH, generator=generator)] if with_suffix else None,
    )
    prefix_out.square().mean().backward()
    for hook in hooks:
        hook.remove()
    return [param.grad for param in layers.parameters() if param.grad is not None], len(calls)


@pytest.mark.parametrize("with_suffix", [False, True], ids=["prefix_only", "prefix_and_suffix"])
def test_gradient_checkpointing_recomputes_every_vlm_layer(with_suffix):
    # FineART-VLA trains batches without action samples on the prefix alone.
    core = _core()
    expected, calls = _run(core.paligemma_with_expert, with_suffix=with_suffix)
    assert calls == DEPTH

    PI05Pytorch.gradient_checkpointing_enable(core)
    grads, calls = _run(core.paligemma_with_expert, with_suffix=with_suffix)
    assert calls == 2 * DEPTH
    assert len(grads) == len(expected) > 0
    for grad, reference in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, reference)

    PI05Pytorch.gradient_checkpointing_disable(core)
    assert _run(core.paligemma_with_expert, with_suffix=with_suffix)[1] == DEPTH
