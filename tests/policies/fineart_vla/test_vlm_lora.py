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

"""FineART-VLA with LoRA on the VLM's Gemma layers, on a tiny backbone."""

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")

from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import _skip_weight_init  # noqa: E402
from tests.policies.fineart_vla.test_progress_head import _batch, _policy  # noqa: E402

GEMMA = "paligemma.model.language_model."
SCALES = {"backbone_lr_scale": 0.1, "lm_head_lr_scale": 0.1}


def _is_gemma_layer(name):
    return GEMMA + "layers." in name or GEMMA + "norm." in name


def _losses(policy, batch):
    torch.manual_seed(3)
    return policy._compute_losses(batch, "mean")


@pytest.mark.parametrize("repeats", [1, 2])
def test_only_the_gemma_layers_are_frozen(monkeypatch, repeats):
    policy = _policy(monkeypatch, repeats=repeats, vlm_lora_rank=4, **SCALES)
    batch = _batch()
    for name, param in policy.named_parameters():
        assert param.requires_grad == (".lora_" in name or not _is_gemma_layer(name)), name
    assert sum(".lora_a" in name for name, _ in policy.named_parameters()) == 2 * 7  # layers x projections

    before = {name: param.detach().clone() for name, param in policy.named_parameters()}
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=5e-5)
    for _ in range(2):  # lora_a only gets a gradient once lora_b has left zero
        optimizer.zero_grad()
        policy(batch)[0].backward()
        optimizer.step()
    moved = {name for name, param in policy.named_parameters() if not torch.equal(param, before[name])}
    assert not {name for name in moved if _is_gemma_layer(name) and ".lora_" not in name}
    assert {name for name in before if ".lora_" in name} <= moved
    for part in (
        "vision_tower",
        "embed_tokens",
        "paligemma.lm_head",
        "gemma_expert.model.layers",
        "progress",
    ):
        assert any(part in name for name in moved), part


def test_training_starts_from_the_pretrained_model(monkeypatch):
    batch = _batch()
    full, lora = (_policy(monkeypatch, vlm_lora_rank=rank) for rank in (0, 4))
    lora.load_state_dict(full.state_dict(), strict=False)  # the same progress head
    lora_losses = _losses(lora, batch)
    for name, loss in _losses(full, batch).items():
        assert torch.equal(lora_losses[name], loss), name


def test_learning_rates(monkeypatch):
    policy = _policy(monkeypatch, vlm_lora_rank=4, vlm_lora_lr_scale=2.0, **SCALES)
    names = {id(param): name for name, param in policy.named_parameters()}
    rates = {names[id(p)]: group["lr"] for group in policy.get_optim_params() for p in group["params"]}
    base = policy.config.optimizer_lr
    assert {name for name, param in policy.named_parameters() if param.requires_grad} == set(rates)
    for name, rate in rates.items():
        scale = 2.0 if ".lora_" in name else 0.1 if "paligemma_with_expert.paligemma." in name else 1.0
        assert rate == pytest.approx(base * scale), name


@pytest.mark.parametrize("native", [True, False])
def test_checkpoints(monkeypatch, tmp_path, native):
    """LoRA starts from a full checkpoint, and its own checkpoints restore the trained update."""
    source = _policy(monkeypatch)
    prefix = "model." if native else ""
    weights = {prefix + k.removeprefix("model."): v.clone() for k, v in source.state_dict().items()}
    path = str(tmp_path / "model.safetensors")
    save_file(weights, path)
    with _skip_weight_init():  # as from_pretrained builds it
        policy = _policy(monkeypatch, vlm_lora_rank=4)
    policy = type(policy)._load_as_safetensor(policy, path, "cpu", strict=True)
    lora = {name: param for name, param in policy.named_parameters() if ".lora_" in name}
    assert all((param == 0).all() == (".lora_b" in name) for name, param in lora.items())

    with torch.no_grad():
        for param in lora.values():
            param.add_(0.1)
    save_file({k: v.clone() for k, v in policy.state_dict().items()}, path)
    restored = _policy(monkeypatch, vlm_lora_rank=4)
    restored = type(restored)._load_as_safetensor(restored, path, "cpu", strict=True)
    batch = _batch()
    for name, loss in _losses(policy, batch).items():
        torch.testing.assert_close(_losses(restored, batch)[name], loss)
    with pytest.raises(RuntimeError, match="lora_"):  # never dropped silently
        full = _policy(monkeypatch)
        type(full)._load_as_safetensor(full, path, "cpu", strict=True)


def test_lora_needs_a_trainable_vlm():
    with pytest.raises(ValueError, match="vlm_lora_rank"):
        FineARTVLAConfig(
            device="cpu",
            vlm_lora_rank=4,
            train_expert_only=True,
            text_loss_weight=0.0,
            enable_fast_action_loss=False,
        )
