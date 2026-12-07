from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

TOP, WRIST = "observation.images.top", "observation.images.wrist"
N = 4000


class _FakePolicy(nn.Module):
    """Stand-in exposing only what `_preprocess_images` reads, so the test needs no weights."""

    def __init__(self, keys: tuple[str, ...], camera_dropout: float, wrist_dropout: float):
        super().__init__()
        self.config = SimpleNamespace(
            image_features=keys,
            image_resolution=(224, 224),
            camera_dropout=camera_dropout,
            wrist_dropout_prob=wrist_dropout,
        )
        self.anchor = nn.Parameter(torch.zeros(1))

    _preprocess_images = PI05Policy._preprocess_images


def _masks(
    camera_dropout: float,
    wrist_dropout: float = 0.5,
    training: bool = True,
    video: bool = False,
    keys: tuple[str, ...] = (TOP, WRIST),
):
    policy = _FakePolicy(keys, camera_dropout, wrist_dropout).train(training)
    shape = (1, 2, 3, 224, 224) if video else (1, 3, 224, 224)
    frame = torch.rand(shape)
    batch = {key: frame.expand(N, *shape[1:]) for key in keys}
    torch.manual_seed(0)
    return policy._preprocess_images(batch)[1]


def _drop_rate(mask: torch.Tensor) -> float:
    return 1 - mask.float().mean().item()


def test_defaults():
    fields = PI05Config.__dataclass_fields__
    assert fields["camera_dropout"].default == 0.0
    assert fields["wrist_dropout_prob"].default == 0.5


def test_off_when_camera_dropout_is_zero():
    top, wrist = _masks(camera_dropout=0.0, wrist_dropout=1.0)
    assert top.all() and wrist.all()


def test_drop_is_split_between_wrist_and_other():
    top, wrist = _masks(camera_dropout=0.4, wrist_dropout=0.25)
    assert 0.27 < _drop_rate(top) < 0.33  # 0.4 * 0.75
    assert 0.07 < _drop_rate(wrist) < 0.13  # 0.4 * 0.25
    assert (top | wrist).all()


@pytest.mark.parametrize(("wrist_dropout", "dropped"), [(1.0, WRIST), (0.0, TOP)])
def test_wrist_dropout_extremes_pick_one_camera(wrist_dropout, dropped):
    masks = dict(zip((TOP, WRIST), _masks(camera_dropout=0.3, wrist_dropout=wrist_dropout), strict=True))
    kept = TOP if dropped == WRIST else WRIST
    assert masks[kept].all()
    assert 0.25 < _drop_rate(masks[dropped]) < 0.35


def test_never_drops_every_camera_at_full_rate():
    top, wrist = _masks(camera_dropout=1.0)
    assert (top ^ wrist).all()


def test_video_drops_whole_clip():
    for mask in _masks(camera_dropout=0.5, video=True):
        assert mask.ndim == 2
        assert (mask.all(1) | ~mask.any(1)).all()


def test_non_wrist_cameras_drop_together():
    side = "observation.images.side"
    top, side_mask, wrist = _masks(camera_dropout=0.5, keys=(TOP, side, WRIST))
    assert torch.equal(top, side_mask)
    assert (top | wrist).all()


def test_inference_keeps_every_camera_and_draws_no_randomness():
    policy = _FakePolicy((TOP, WRIST), camera_dropout=0.5, wrist_dropout=0.5).eval()
    batch = {key: torch.rand(4, 3, 224, 224) for key in (TOP, WRIST)}
    state = torch.get_rng_state()
    masks = policy._preprocess_images(batch)[1]
    assert torch.equal(state, torch.get_rng_state())
    assert all(m.all() for m in masks)
