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

"""FineART-VLA's progress head and the per-loss gradient logging, on a tiny backbone."""

import copy
import functools

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

pytest.importorskip("transformers")

from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.fineart_vla import modeling_fineart_vla as modeling  # noqa: E402
from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import GemmaConfig, PaliGemmaWithExpertModel  # noqa: E402
from lerobot.processor.converters import batch_to_transition, transition_to_batch  # noqa: E402
from lerobot.utils import loss_gradients  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    ACTION_CODE_TOKEN_MASK,
    ACTION_TOKEN_MASK,
    ACTION_TOKENS,
    LABELS_ONLY,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    PART_PROGRESS,
)

pytest.importorskip("accelerate")
from accelerate import Accelerator  # noqa: E402

WIDTH, CHUNK, ACTION_DIM, IMAGE = 64, 4, 7, "observation.images.top"
PROMPT, TARGET, LENGTH = 5, 3, 10  # the prompt, the subtask after it, and the padded length


class _TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3 * 16, WIDTH)

    def forward(self, image):  # (B, 3, H, W) -> 4 tokens
        patches = nn.functional.adaptive_avg_pool2d(image, 8).unfold(2, 4, 4).unfold(3, 4, 4)
        return self.proj(patches.permute(0, 2, 3, 1, 4, 5).reshape(image.shape[0], 4, -1))


TINY = GemmaConfig(width=WIDTH, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)


@functools.cache
def _backbone():
    torch.manual_seed(0)
    backbone = PaliGemmaWithExpertModel(TINY, TINY, use_adarms=[False, True], precision=torch.float32)
    backbone.paligemma.model.vision_tower = _TinyVision()
    backbone.paligemma.model.multi_modal_projector = nn.Identity()
    return backbone


def _policy(monkeypatch, *, progress=1.0, repeats=2, ki=True, **options):
    for module in (modeling, modeling_pi05):
        monkeypatch.setattr(module, "get_gemma_config", lambda variant: TINY)
    monkeypatch.setattr(
        modeling_pi05, "PaliGemmaWithExpertModel", lambda *args, **kwargs: copy.deepcopy(_backbone())
    )
    config = FineARTVLAConfig(
        device="cpu",
        dtype=torch.float32,
        chunk_size=CHUNK,
        n_action_steps=CHUNK,
        flow_num_repeats=repeats,
        knowledge_insulation=ki,
        progress_loss_weight=progress,
        input_features={
            IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        **options,
    )
    torch.manual_seed(0)
    policy = modeling.FineARTVLAPolicy(config)
    backbone = policy.model.paligemma_with_expert
    backbone.embed_image = backbone.paligemma.model.vision_tower.forward
    return policy.train()


def _batch(predict_actions=(False, True, False)):
    """Subtask-prediction samples (a target, no actions) and action samples (no target)."""
    batch_size = len(predict_actions)
    generator = torch.Generator().manual_seed(0)
    actions = torch.tensor(predict_actions)
    tokens = torch.randint(5, 900, (batch_size, LENGTH), generator=generator)
    mask = torch.arange(LENGTH).expand(batch_size, -1) < PROMPT + TARGET * ~actions[:, None]
    labels = torch.where(mask & (torch.arange(LENGTH) >= PROMPT), tokens, -100)
    return {
        IMAGE: torch.rand(batch_size, 3, 224, 224, generator=generator),
        ACTION: torch.randn(batch_size, CHUNK, ACTION_DIM, generator=generator),
        OBS_LANGUAGE_TOKENS: tokens,
        OBS_LANGUAGE_ATTENTION_MASK: mask,
        "text_labels": labels,
        "predict_actions": actions,
        ACTION_TOKENS: torch.randint(5, 900, (batch_size, 6), generator=generator),
        ACTION_TOKEN_MASK: torch.ones(batch_size, 6, dtype=torch.bool),
        ACTION_CODE_TOKEN_MASK: torch.ones(batch_size, 6, dtype=torch.bool),
        PART_PROGRESS: torch.tensor([[0.2], [0.5], [1.0]])[:batch_size],
    }


def _predictions(policy, batch, monkeypatch):
    """The progress predicted inside the training forward, and its losses."""
    seen = []
    original = policy._progress_logit
    monkeypatch.setattr(policy, "_progress_logit", lambda hidden: seen.append(original(hidden)) or seen[-1])
    torch.manual_seed(3)
    losses = policy._compute_losses(batch, "mean")
    monkeypatch.setattr(policy, "_progress_logit", original)
    return torch.sigmoid(seen[0].detach()), losses


def _without_target(batch):
    """The runtime prompt: the same tokens up to the subtask."""
    mask = batch[OBS_LANGUAGE_ATTENTION_MASK] & (batch["text_labels"] == -100)
    return {
        IMAGE: batch[IMAGE],
        OBS_LANGUAGE_TOKENS: batch[OBS_LANGUAGE_TOKENS],
        OBS_LANGUAGE_ATTENTION_MASK: mask,
    }


# One and several flow draws use different attention code, and a batch without actions a third path.
@pytest.mark.parametrize(
    ("repeats", "predict_actions"),
    [(1, (False, True, False)), (2, (False, True, False)), (2, (False, False, False))],
)
def test_progress_sees_the_images_and_the_instruction_but_not_the_answer(
    monkeypatch, repeats, predict_actions
):
    policy = _policy(monkeypatch, repeats=repeats)
    batch = _batch(predict_actions)
    progress, _ = _predictions(policy, batch, monkeypatch)

    # Another subtask, a longer one, and other FAST tokens must not change anything.
    target = batch["text_labels"] != -100
    other = dict(batch)
    other[OBS_LANGUAGE_TOKENS] = torch.where(
        target, batch[OBS_LANGUAGE_TOKENS] + 7, batch[OBS_LANGUAGE_TOKENS]
    )
    other[ACTION_TOKENS] = batch[ACTION_TOKENS] + 7
    other[OBS_LANGUAGE_ATTENTION_MASK] = batch[OBS_LANGUAGE_ATTENTION_MASK].clone()
    other[OBS_LANGUAGE_ATTENTION_MASK][0] = True  # the subtask of sample 0 fills the whole length
    other["text_labels"] = torch.where(
        other[OBS_LANGUAGE_ATTENTION_MASK]
        & (torch.arange(LENGTH) >= PROMPT)
        & ~batch["predict_actions"][:, None],
        other[OBS_LANGUAGE_TOKENS],
        -100,
    )
    torch.testing.assert_close(_predictions(policy, other, monkeypatch)[0], progress)

    # The runtime prediction, without any answer in the prompt, is the one that was trained.
    torch.testing.assert_close(policy.predict_progress(_without_target(batch)), progress)

    for key, change in ((IMAGE, 0.5), (OBS_LANGUAGE_TOKENS, 1)):
        changed = dict(batch)
        changed[key] = batch[key].clone()
        changed[key][:, 0] += change
        assert (_predictions(policy.train(), changed, monkeypatch)[0] - progress).abs().min() > 1e-6


@pytest.mark.parametrize("repeats", [1, 2])
def test_progress_head_leaves_the_other_losses_unchanged(monkeypatch, repeats):
    policy = _policy(monkeypatch, repeats=repeats)
    batch = _batch()
    _, with_head = _predictions(policy, batch, monkeypatch)
    policy.config.progress_loss_weight = 0.0
    torch.manual_seed(3)
    without_head = policy._compute_losses(batch, "mean")
    assert list(without_head) == ["flow", "text", "fast_action"]
    assert list(with_head) == [*without_head, "progress"]
    for name, loss in without_head.items():
        torch.testing.assert_close(with_head[name], loss)


def test_progress_is_trained_on_samples_with_a_text_target(monkeypatch):
    policy = _policy(monkeypatch)
    batch = _batch()
    progress, losses = _predictions(policy, batch, monkeypatch)
    target = batch[PART_PROGRESS][:, 0]
    expected = nn.functional.binary_cross_entropy(progress[[0, 2]], target[[0, 2]])
    torch.testing.assert_close(losses["progress"].detach(), expected)

    total, metrics = policy(batch)
    assert set(metrics) == {"flow_loss", "text_loss", "fast_action_loss", "progress_loss", "loss"}
    assert metrics["progress_loss"] == pytest.approx(losses["progress"].item())
    total.backward()
    assert policy.model.progress_query.grad.abs().sum() > 0
    assert policy.model.progress_head.weight.grad.abs().sum() > 0
    per_sample, _ = policy(batch, reduction="none")
    assert per_sample.shape == (3,)

    # Action samples only: no loss, but the graph stays the same for distributed training.
    policy.zero_grad()
    losses = policy._compute_losses(_batch((True, True, True)), "mean")
    assert losses["progress"].item() == 0
    losses["progress"].backward()
    assert policy.model.progress_query.grad.abs().sum() == 0

    del batch[PART_PROGRESS]
    with pytest.raises(ValueError, match=PART_PROGRESS):
        policy(batch)


def test_flex_attention_masks_match_the_dense_ones(monkeypatch):
    policy = _policy(monkeypatch)
    batch = _batch()
    prefix = policy._embed_supervised_prefix(
        batch, batch["text_labels"], batch[ACTION_TOKENS], batch[ACTION_TOKEN_MASK]
    )
    backbone = policy.model.paligemma_with_expert
    forward, dense = backbone.forward, []

    def record(*, attention_mask, **kwargs):
        dense.append(attention_mask[:, 0] == 0)
        return forward(attention_mask=attention_mask, **kwargs)

    monkeypatch.setattr(backbone, "forward", record)
    policy._amortized_prefix_and_flow(policy.prepare_action(batch), prefix, batch["predict_actions"])

    def evaluate(mask_mod, B, H, Q_LEN, KV_LEN, device):  # noqa: N803
        b, q, kv = torch.meshgrid(*map(torch.arange, (B, Q_LEN, KV_LEN)), indexing="ij")
        return mask_mod(b, torch.zeros_like(b), q, kv)

    monkeypatch.setattr(modeling, "_get_flex_fns", lambda device: (None, evaluate))
    masks = modeling._FlexMaskBuilder().build(
        prefix.pad, prefix.att, prefix.non_fast_len, 2, CHUNK, prefix.query_visible
    )
    torch.testing.assert_close(torch.cat(masks, dim=1), dense[0])


def test_progress_label_reaches_the_policy_batch():
    batch = {ACTION: torch.zeros(2, 4, 7), PART_PROGRESS: torch.tensor([[0.3], [1.0]])}
    torch.testing.assert_close(
        transition_to_batch(batch_to_transition(batch))[PART_PROGRESS], batch[PART_PROGRESS]
    )


def test_progress_with_recipe_prompts_requires_subtask_supervision():
    with pytest.raises(ValueError, match="progress_loss_weight"):
        FineARTVLAConfig(device="cpu", progress_loss_weight=1.0, text_loss_weight=0.0)
    FineARTVLAConfig(device="cpu", progress_loss_weight=1.0, recipe=None, enable_fast_action_loss=False)


def _task_prompt_batch(labels_only=(False, False, False)):
    """PI0.5 task prompts: no subtask, no text target and no recipe routing."""
    batch = _batch()
    del batch["text_labels"], batch["predict_actions"]
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.arange(LENGTH).expand(3, -1) < PROMPT
    batch[LABELS_ONLY] = torch.tensor(labels_only)[:, None]
    return batch


@pytest.mark.parametrize("fast", [True, False])
def test_progress_without_subtasks_trains_on_all_samples(monkeypatch, fast):
    options = {"use_pi05_action_prompt": True, "text_loss_weight": 0.0, "enable_fast_action_loss": fast}
    policy = _policy(monkeypatch, **options)
    batch = _task_prompt_batch()
    progress, losses = _predictions(policy, batch, monkeypatch)
    assert list(losses) == (["flow", "fast_action", "progress"] if fast else ["flow", "progress"])
    expected = nn.functional.binary_cross_entropy(progress, batch[PART_PROGRESS][:, 0])
    torch.testing.assert_close(losses["progress"].detach(), expected)

    # It reads the whole task prompt, and predicts at runtime what it was trained on.
    changed = dict(batch)
    changed[OBS_LANGUAGE_TOKENS] = batch[OBS_LANGUAGE_TOKENS].clone()
    changed[OBS_LANGUAGE_TOKENS][:, PROMPT - 1] += 1
    assert (_predictions(policy, changed, monkeypatch)[0] - progress).abs().min() > 1e-6
    torch.testing.assert_close(policy.predict_progress(batch), progress)

    # Knowledge insulation keeps the flow loss out of the VLM, not the progress loss.
    total, metrics = policy(batch)
    assert "progress_loss" in metrics
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.shared_vlm_parameters())


def test_labels_only_samples_without_subtasks_train_progress_but_no_actions(monkeypatch):
    policy = _policy(monkeypatch, use_pi05_action_prompt=True, text_loss_weight=0.0)
    torch.manual_seed(3)
    losses = policy._compute_losses(_task_prompt_batch(labels_only=(False, True, False)), "none")
    for name in ("flow", "fast_action"):
        assert losses[name][1] == 0 and (losses[name][[0, 2]] > 0).all()
    assert (losses["progress"] > 0).all()

    # A batch of labels-only samples still trains progress.
    losses = policy._compute_losses(_task_prompt_batch(labels_only=(True, True, True)), "mean")
    assert list(losses) == ["progress"]


@pytest.mark.parametrize("subtasks", [True, False])
def test_an_unknown_progress_trains_nothing(monkeypatch, subtasks):
    # Real datasets (demonstrations, DAgger corrections) have no progress label: theirs is NaN, so they
    # still merge with isaac_nist's.
    if subtasks:
        policy, batch, trained = _policy(monkeypatch), _batch(), [2]  # Sample 1 predicts actions.
    else:
        options = {"use_pi05_action_prompt": True, "text_loss_weight": 0.0}
        policy, batch, trained = _policy(monkeypatch, **options), _task_prompt_batch(), [1, 2]
    batch[PART_PROGRESS][0] = float("nan")
    progress, losses = _predictions(policy, batch, monkeypatch)
    expected = nn.functional.binary_cross_entropy(progress[trained], batch[PART_PROGRESS][trained, 0])
    torch.testing.assert_close(losses["progress"].detach(), expected)
    policy.zero_grad()
    losses["progress"].backward()
    assert policy.model.progress_head.weight.grad.isfinite().all()

    # A batch with no known progress has no progress loss, and its gradient is zero, not NaN.
    batch[PART_PROGRESS][:] = float("nan")
    policy.zero_grad()
    torch.manual_seed(3)
    losses = policy._compute_losses(batch, "mean")
    assert losses["progress"].item() == 0
    losses["progress"].backward()
    assert (policy.model.progress_head.weight.grad == 0).all()


def test_no_head_by_default(monkeypatch):
    policy = _policy(monkeypatch, progress=0.0)
    assert not any("progress" in name for name, _ in policy.named_parameters())
    with pytest.raises(ValueError, match="no progress head"):
        policy.predict_progress(_batch())


@pytest.mark.parametrize("native", [True, False])
def test_head_can_be_added_to_a_checkpoint_without_one(monkeypatch, tmp_path, native):
    """``lerobot/pi05_base`` (no ``model.`` prefix) and earlier FineART checkpoints have no head."""
    source = _policy(monkeypatch, progress=0.0)
    with torch.no_grad():
        source.model.action_out_proj.weight.fill_(0.5)
    prefix = "model." if native else ""
    weights = {prefix + k.removeprefix("model."): v.clone() for k, v in source.state_dict().items()}
    path = str(tmp_path / "model.safetensors")
    save_file(weights, path)

    policy = _policy(monkeypatch)
    query = policy.model.progress_query.detach().clone()
    policy = type(policy)._load_as_safetensor(policy, path, "cpu", strict=True)
    assert (policy.model.action_out_proj.weight == 0.5).all()
    torch.testing.assert_close(policy.model.progress_query.detach(), query)

    del weights[prefix + "action_out_proj.bias"]  # anything else that is missing is still an error
    save_file(weights, path)
    with pytest.raises(RuntimeError, match="action_out_proj.bias"):
        type(policy)._load_as_safetensor(policy, path, "cpu", strict=True)


@pytest.mark.parametrize("ki", [True, False])
def test_loss_gradient_metrics_match_the_exact_gradients(monkeypatch, ki):
    monkeypatch.setattr(loss_gradients, "SAMPLE_STRIDE", 1)
    policy = _policy(monkeypatch, ki=ki)
    policy.model.gradient_checkpointing_enabled = True
    policy.model.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
    batch = _batch()
    params = policy.shared_vlm_parameters()
    assert loss_gradients.supports_loss_gradients(policy)

    torch.manual_seed(5)
    grads = {}
    for name, loss in policy.weighted_losses(batch).items():
        grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat(
            [(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grad, strict=True)]
        )
    torch.manual_seed(5)
    state = torch.get_rng_state()
    metrics = loss_gradients.loss_gradient_metrics(policy, batch, Accelerator(cpu=True))
    assert torch.equal(torch.get_rng_state(), state)
    assert all(p.grad is None for p in policy.parameters())

    # Knowledge insulation keeps the flow loss out of the VLM.
    names = [name for name in grads if grads[name].norm() > 0]
    assert ("flow" in names) is not ki
    expected = {f"loss_grad_norm/{name}": grads[name].norm().item() for name in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            expected[f"loss_grad_cos/{a}_{b}"] = torch.cosine_similarity(grads[a], grads[b], dim=0).item()
    assert metrics == pytest.approx(expected, rel=1e-3, abs=1e-5)


def test_loss_gradient_metrics_require_cleared_gradients(monkeypatch):
    policy = _policy(monkeypatch)
    batch = _batch()
    policy(batch)[0].backward()
    with pytest.raises(RuntimeError, match="zero_grad"):
        loss_gradients.loss_gradient_metrics(policy, batch, Accelerator(cpu=True))
