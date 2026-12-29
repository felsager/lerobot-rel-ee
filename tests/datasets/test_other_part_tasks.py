#!/usr/bin/env python

import json
import random
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.default import DatasetConfig  # noqa: E402
from lerobot.datasets.factory import make_train_eval_datasets  # noqa: E402
from lerobot.datasets.language_render import select_component  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.other_part_tasks import OtherPartTasks  # noqa: E402
from lerobot.datasets.recipe import MessageTurn, TrainingRecipe  # noqa: E402
from lerobot.datasets.task_paraphrases import TaskParaphrases  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.processor.converters import create_transition  # noqa: E402
from lerobot.processor.render_messages_processor import RenderTrainingMessagesStep  # noqa: E402
from lerobot.utils.constants import LABELS_ONLY, LANGUAGE_PERSISTENT, PART_PROGRESS  # noqa: E402

STAGES = ["approach", "insert", "home"]
PARTS = {
    name: {"task": f"assemble the {name}", "subtasks": {stage: f"{stage} the {name}" for stage in STAGES}}
    for name in ("gear", "peg", "nut")
}
SUBTASK = TrainingRecipe(
    weight=0.3,
    messages=[
        MessageTurn(role="user", content="${task}", stream="high_level"),
        MessageTurn(
            role="assistant", content="${subtask}", stream="high_level", target=True, if_present="subtask"
        ),
    ],
)
ACTIONS = TrainingRecipe(
    weight=0.7, messages=[MessageTurn(role="user", content="${subtask}", stream="low_level")]
)
RECIPE = TrainingRecipe(blend={"high_level_subtask": SUBTASK, "low_level_execution": ACTIONS})
SUBTASK_ROW = {
    "role": "assistant",
    "content": "approach the gear",
    "style": "subtask",
    "timestamp": 0.0,
    "camera": None,
    "tool_calls": None,
}


def relabeller(tmp_path, share=1.0, recipe=RECIPE):
    path = tmp_path / "parts.json"
    path.write_text(json.dumps({"stages": STAGES, "parts": PARTS}))
    return OtherPartTasks(path, share, recipe)


def item(index, stages=(0, 2, -1), task="assemble the gear"):
    return {
        "index": torch.tensor(index),
        "timestamp": torch.tensor(0.0),
        "task": task,
        "parts.stage": torch.tensor(stages, dtype=torch.float32),
        "parts.progress": torch.tensor([0.0, 1.0, 0.05]),
        PART_PROGRESS: torch.tensor([0.0]),
        LABELS_ONLY: torch.zeros(2, 1, dtype=torch.bool),
        LANGUAGE_PERSISTENT: [SUBTASK_ROW],
    }


def subtask_indices(count):
    return [index for index in range(count) if not select_component(RECIPE, index).trains_actions]


def test_asks_subtask_samples_about_a_labelled_other_part(tmp_path):
    sample = item(subtask_indices(100)[0])  # the peg is seated; the nut has no label on this frame

    relabeller(tmp_path).apply(sample)

    assert sample["task"] == "assemble the peg"
    assert [row["content"] for row in sample[LANGUAGE_PERSISTENT]] == ["home the peg"]
    assert sample[PART_PROGRESS].tolist() == [1.0]


def test_keeps_the_shape_of_the_instructed_part_progress(tmp_path):
    sample = {**item(subtask_indices(100)[0]), PART_PROGRESS: torch.tensor(0.0)}  # as the dataset loads it

    relabeller(tmp_path).apply(sample)

    assert sample[PART_PROGRESS].shape == () and sample[PART_PROGRESS].item() == 1.0


def test_relabels_only_inside_the_subtask_share_of_the_blend(tmp_path):
    parts = relabeller(tmp_path)
    samples = [item(index) for index in range(2000)]
    for sample in samples:
        parts.apply(sample)

    relabelled = [index for index, sample in enumerate(samples) if sample["task"] != "assemble the gear"]
    assert relabelled == subtask_indices(2000)
    assert len(relabelled) / len(samples) == pytest.approx(0.3, abs=0.03)


def test_share_of_subtask_samples(tmp_path):
    random.seed(0)
    parts = relabeller(tmp_path, share=0.25)
    samples = [item(index) for index in subtask_indices(8000)]
    for sample in samples:
        parts.apply(sample)

    assert sum(sample["task"] != "assemble the gear" for sample in samples) / len(samples) == pytest.approx(
        0.25, abs=0.03
    )


@pytest.mark.parametrize(
    ("stages", "task"),
    [((0, -1, -1), "assemble the gear"), ((0, 2, 0), "an unlisted task")],
    ids=["no other part labelled", "unknown task"],
)
def test_leaves_other_frames_unchanged(tmp_path, stages, task):
    sample = item(subtask_indices(100)[0], stages, task)

    relabeller(tmp_path).apply(sample)

    assert sample["task"] == task
    assert sample[LANGUAGE_PERSISTENT] == [SUBTASK_ROW]
    assert sample[PART_PROGRESS].tolist() == [0.0]


@pytest.mark.parametrize(
    ("share", "recipe", "match"),
    [(0.0, RECIPE, "share"), (1.5, RECIPE, "share"), (1.0, ACTIONS, "without actions")],
)
def test_rejects_invalid_settings(tmp_path, share, recipe, match):
    with pytest.raises(ValueError, match=match):
        relabeller(tmp_path, share, recipe)


def test_without_a_recipe_asks_any_sample_and_trains_its_progress_only(tmp_path):
    sample = item(next(index for index in range(100) if select_component(RECIPE, index).trains_actions))

    relabeller(tmp_path, recipe=None).apply(sample)

    assert sample["task"] == "assemble the peg"
    assert sample[PART_PROGRESS].tolist() == [1.0]
    assert sample[LABELS_ONLY].all() and sample[LABELS_ONLY].shape == (2, 1)
    assert sample[LANGUAGE_PERSISTENT] == [SUBTASK_ROW]  # no subtask is rendered


def test_without_a_recipe_draws_afresh_at_each_access(tmp_path):
    random.seed(0)
    parts = relabeller(tmp_path, share=0.15, recipe=None)
    asked = []
    for _ in range(4000):
        sample = item(7)  # the same frame each time
        parts.apply(sample)
        asked.append(sample["task"] != "assemble the gear")
        assert sample[LABELS_ONLY].all() == asked[-1]
    assert sum(asked) / len(asked) == pytest.approx(0.15, abs=0.02)


@pytest.mark.parametrize(
    ("stages", "task"), [((0, -1, -1), "assemble the gear"), ((0, 2, 0), "an unlisted task")]
)
def test_without_a_recipe_leaves_other_frames_unchanged(tmp_path, stages, task):
    sample = item(7, stages, task)

    relabeller(tmp_path, recipe=None).apply(sample)

    assert sample["task"] == task and not sample[LABELS_ONLY].any()


def test_renders_the_other_part_as_a_subtask_prediction(tmp_path):
    sample = item(subtask_indices(100)[0])
    relabeller(tmp_path).apply(sample)
    transition = create_transition(
        action=torch.zeros(1),
        complementary_data={key: sample[key] for key in ("task", "timestamp", "index", LANGUAGE_PERSISTENT)},
    )

    data = RenderTrainingMessagesStep(RECIPE)(transition)[TransitionKey.COMPLEMENTARY_DATA]

    assert data["messages_rendered"] == [
        {"role": "user", "content": "assemble the peg"},
        {"role": "assistant", "content": "home the peg"},
    ]
    assert data["message_streams"] == ["high_level", "high_level"]
    assert data["target_message_indices"] == [1]


def _parts_training_config(tmp_path, **policy):
    """A two-episode dataset with per-part labels and a paraphrase bank, and a training config asking about other
    parts; ``policy`` overrides the policy config."""
    root = tmp_path / "dataset"
    features = {
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        "parts.stage": {"dtype": "float32", "shape": (3,), "names": None},
        "parts.progress": {"dtype": "float32", "shape": (3,), "names": None},
        PART_PROGRESS: {"dtype": "float32", "shape": (1,), "names": None},
        LABELS_ONLY: {"dtype": "bool", "shape": (1,), "names": None},
    }
    dataset = LeRobotDataset.create(
        repo_id="test/parts", fps=10, root=root, features=features, use_videos=False
    )
    for _ in range(2):
        for _ in range(100):
            frame = {"action": np.zeros(2, np.float32), "parts.stage": np.array([0, 2, -1], np.float32)}
            frame |= {
                "parts.progress": np.array([0, 1, 0.05], np.float32),
                PART_PROGRESS: np.zeros(1, np.float32),
                LABELS_ONLY: np.zeros(1, bool),
            }
            dataset.add_frame({**frame, "task": "assemble the gear"})
        dataset.save_episode()
    dataset.finalize()
    (root / "meta" / "parts.json").write_text(json.dumps({"stages": STAGES, "parts": PARTS}))
    bank = {"assemble the {name}": ["assemble the {name}", "fit the {name}"]}
    (root / "meta" / "paraphrases.json").write_text(json.dumps(bank))
    return SimpleNamespace(
        dataset=DatasetConfig(
            repo_id="test/parts",
            root=str(root),
            paraphrases="paraphrases.json",
            other_part_share=1.0,
            eval_split=0.5,
        ),
        trainable_config=SimpleNamespace(
            observation_delta_indices=None,
            action_delta_indices=[0],
            reward_delta_indices=None,
            recipe={
                "blend": {
                    "high_level_subtask": {
                        "weight": 0.3,
                        "messages": [asdict(turn) for turn in SUBTASK.messages],
                    },
                    "low_level_execution": {
                        "weight": 0.7,
                        "messages": [asdict(turn) for turn in ACTIONS.messages],
                    },
                }
            },
            **policy,
        ),
        seed=42,
        num_workers=0,
        tolerance_s=1e-4,
        rename_map={},
        resume=False,
    )


def test_factory_relabels_before_paraphrasing_in_both_splits(tmp_path, monkeypatch):
    config = _parts_training_config(tmp_path)
    monkeypatch.setattr(random, "choice", lambda values: values[-1])

    train, evaluation = make_train_eval_datasets(config)

    assert [type(augmentation) for augmentation in train.text_augmentations] == [
        OtherPartTasks,
        TaskParaphrases,
    ]
    items = [train[i] for i in range(len(train))]
    asked = [item for item in items if not select_component(RECIPE, int(item["index"])).trains_actions]
    assert asked and all(item["task"] == "fit the peg" for item in asked)
    assert all(item[PART_PROGRESS].item() == 1.0 for item in asked)
    # Asked and unasked samples share one batch.
    assert {item[PART_PROGRESS].shape for item in items} == {torch.Size([])}
    assert evaluation.text_augmentations == ()


def test_factory_without_recipe_prompts_asks_for_progress_only(tmp_path, monkeypatch):
    config = _parts_training_config(tmp_path, use_pi05_action_prompt=True, progress_loss_weight=1.0)
    monkeypatch.setattr(random, "choice", lambda values: values[-1])

    train, _ = make_train_eval_datasets(config)

    assert train.text_augmentations[0].recipe is None
    items = [train[i] for i in range(len(train))]
    assert all(item["task"] == "fit the peg" and item[LABELS_ONLY].all() for item in items)


def test_factory_refuses_other_parts_without_recipe_prompts_or_progress(tmp_path):
    """Without recipe prompts the other part's samples can only train progress."""
    with pytest.raises(ValueError, match="progress_loss_weight"):
        make_train_eval_datasets(_parts_training_config(tmp_path, use_pi05_action_prompt=True))
