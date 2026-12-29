# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import hashlib
import json
import pickle
import random
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import numpy as np
import pytest
import torch
from httpx import Request, Response
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, RemoteEntryNotFoundError
from torch.utils.data import DataLoader

from lerobot.configs.default import DatasetConfig
from lerobot.datasets import factory
from lerobot.datasets.factory import make_dataset, make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.task_paraphrases import TaskParaphrases

SOURCE = "move the {object} to the marker."
REPLACEMENTS = [SOURCE, "put the {object} on the marker.", "carry the {object} to the marker."]
TASK = SOURCE.format(object="red block")


def write_bank(tmp_path: Path, bank: object) -> Path:
    path = tmp_path / "paraphrases.json"
    path.write_text(json.dumps(bank))
    return path


@pytest.mark.parametrize("object_name", ["red block", "blue block", "purple block", "light blue block"])
def test_resamples_without_changing_captured_values(tmp_path, monkeypatch, object_name):
    augment = TaskParaphrases(write_bank(tmp_path, {SOURCE: REPLACEMENTS}))
    choices = iter(range(6))
    monkeypatch.setattr(random, "choice", lambda values: values[next(choices) % len(values)])
    task = SOURCE.format(object=object_name)
    expected = [template.format(object=object_name) for template in REPLACEMENTS]
    assert [augment(task) for _ in range(6)] == expected * 2
    assert augment("a different instruction") == "a different instruction"
    assert augment(task.upper()) == task.upper()
    # Compiled templates and cached candidates also survive DataLoader spawn pickling.
    restored = pickle.loads(pickle.dumps(augment))
    assert restored._cache == augment._cache


def test_template_matching_escapes_literals_and_repeated_fields(tmp_path):
    augment = TaskParaphrases(
        write_bank(tmp_path, {"move {object} (then hold {object}).": ["hold {object}."]})
    )
    assert augment("move red (then hold red).") == "hold red."
    mismatched = "move red (then hold blue)."
    assert augment(mismatched) == mismatched
    missing_punctuation = "move red Xthen hold redXY"
    assert augment(missing_punctuation) == missing_punctuation


def test_apply_paraphrases_task_and_subtask_rows_only(tmp_path):
    augment = TaskParaphrases(
        write_bank(
            tmp_path,
            {SOURCE: ["carry the {object} to the marker."], "grasp the {object}": ["grab the {object}"]},
        )
    )
    subtask = {"role": "assistant", "content": "grasp the red block", "style": "subtask", "timestamp": 0.0}
    memory = {"role": "assistant", "content": "grasp the red block", "style": "memory", "timestamp": 0.0}
    item = {"task": TASK, "language_persistent": [subtask, memory]}
    augment.apply(item)
    assert item["task"] == "carry the red block to the marker."
    paraphrased, untouched = item["language_persistent"]
    # Canonical content stays for targets; the drawn wording rides alongside it.
    assert paraphrased == {**subtask, "paraphrase": "grab the red block"}
    assert untouched is memory
    assert "paraphrase" not in subtask  # the reader's rows are not mutated
    unannotated = {"task": "a different instruction"}
    augment.apply(unannotated)
    assert unannotated == {"task": "a different instruction"}


@pytest.mark.parametrize(
    "bank",
    [
        [],
        {},
        {SOURCE: []},
        {SOURCE: "not a list"},
        {SOURCE: [None]},
        {SOURCE: [""]},
        {SOURCE: ["drop the object"]},
        {SOURCE: ["move {other}"]},
        {"move {object.name}": ["move {object.name}"]},
        {"move {object!r}": ["move {object!r}"]},
        {"move {object:>10}": ["move {object:>10}"]},
        {"move {}": ["move {}"]},
        {"move {object": ["move {object"]},
    ],
)
def test_rejects_invalid_banks(tmp_path, bank):
    with pytest.raises(ValueError):
        TaskParaphrases(write_bank(tmp_path, bank))


@pytest.fixture
def training_config(tmp_path):
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        repo_id="test/paraphrases",
        fps=10,
        root=root,
        features={"action": {"dtype": "float32", "shape": (2,), "names": None}},
        use_videos=False,
    )
    for _ in range(4):
        for frame in range(6):
            dataset.add_frame({"action": np.array([frame, -frame], dtype=np.float32), "task": TASK})
        dataset.save_episode()
    dataset.finalize()
    write_bank(root / "meta", {SOURCE: REPLACEMENTS})
    return SimpleNamespace(
        dataset=DatasetConfig(
            repo_id="test/paraphrases",
            root=str(root),
            paraphrases="paraphrases.json",
            use_imagenet_stats=False,
            video_backend="pyav",
        ),
        trainable_config=SimpleNamespace(
            observation_delta_indices=None, action_delta_indices=[0, 1], reward_delta_indices=None
        ),
        seed=42,
        num_workers=0,
        tolerance_s=1e-4,
        rename_map={},
        resume=False,
    )


def test_map_access_paths_preserve_chunks_and_dataset_files(training_config, monkeypatch):
    root = Path(training_config.dataset.root)
    original = {
        path: hashlib.sha256(path.read_bytes()).digest() for path in root.rglob("*") if path.is_file()
    }
    training_config.dataset.paraphrases = None
    canonical = make_dataset(training_config)
    training_config.dataset.paraphrases = "paraphrases.json"
    augmented = make_dataset(training_config)
    monkeypatch.setattr(random, "choice", lambda values: values[-1])
    expected_task = REPLACEMENTS[-1].format(object="red block")
    for items in ([augmented[0]], augmented[:2], augmented.__getitems__([0, 1])):
        for item in items:
            assert item["task"] == expected_task
            reference = canonical[int(item["index"])]
            assert reference["task"] == TASK
            for key in item.keys() - {"task"}:
                torch.testing.assert_close(item[key], reference[key])
    assert canonical.text_augmentations == ()
    assert augmented.get_raw_item(0).get("task", TASK) == TASK
    assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in original.items())


def test_eval_split_keeps_canonical_instructions(training_config, monkeypatch):
    training_config.dataset.eval_split = 0.5
    train, evaluation = make_train_eval_datasets(training_config)
    monkeypatch.setattr(random, "choice", lambda values: values[-1])
    assert train[0]["task"] == REPLACEMENTS[-1].format(object="red block")
    assert evaluation[0]["task"] == TASK
    assert evaluation.text_augmentations == ()
    assert set(train.episodes).isdisjoint(evaluation.episodes)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("workers", [0, 2])
def test_dataloader_resamples_reproducibly(training_config, streaming, workers):
    training_config.dataset.streaming = streaming
    training_config.num_workers = workers

    def collect():
        random.seed(47)
        dataset = make_dataset(training_config)
        loader = DataLoader(
            dataset, batch_size=4, num_workers=workers, generator=torch.Generator().manual_seed(47)
        )
        iterator = iter(loader)
        try:
            return [task for batch in islice(iterator, 6) for task in batch["task"]]
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    first = collect()
    assert len(set(first)) > 1
    assert set(first) <= {template.format(object="red block") for template in REPLACEMENTS}
    assert collect() == first


@pytest.mark.parametrize("streaming", [False, True])
def test_missing_metadata_bank_requires_explicit_opt_in(training_config, streaming, monkeypatch):
    training_config.dataset.streaming = streaming
    download = Mock(
        side_effect=RemoteEntryNotFoundError(
            "No bank in this revision",
            response=Response(404, request=Request("GET", "https://example.com/bank")),
        )
    )
    monkeypatch.setattr(factory, "hf_hub_download", download)
    (Path(training_config.dataset.root) / "meta" / "paraphrases.json").unlink()
    with pytest.raises(FileNotFoundError, match="meta/paraphrases.json"):
        make_dataset(training_config)
    training_config.dataset.paraphrases = None
    assert make_dataset(training_config).text_augmentations == ()
    download.assert_called_once()


def test_paraphrases_cli_names_a_meta_file():
    args = ["--repo_id=test/paraphrases", "--paraphrases=paraphrases_subtasks.json"]
    assert draccus.parse(DatasetConfig, args=args).paraphrases == "paraphrases_subtasks.json"
    assert DatasetConfig(repo_id="test/paraphrases").paraphrases is None
    for value in ("true", "meta/paraphrases.json"):
        with pytest.raises(ValueError, match="name a JSON file in meta/"):
            DatasetConfig(repo_id="test/paraphrases", paraphrases=value)


def test_uses_resolved_dataset_metadata_root(training_config, tmp_path, monkeypatch):
    dataset = make_dataset(training_config)
    snapshot = tmp_path / "resolved_snapshot"
    (snapshot / "meta").mkdir(parents=True)
    write_bank(snapshot / "meta", {SOURCE: ["carry {object}."]})
    dataset.meta.root = snapshot
    monkeypatch.setattr(factory, "LeRobotDataset", lambda *args, **kwargs: dataset)
    loaded = make_dataset(training_config)
    (paraphrases,) = loaded.text_augmentations
    assert paraphrases(TASK) == "carry red block."


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("revision", ["main", "v3.0", "0123456789abcdef"])
def test_missing_local_bank_downloads_only_json_at_selected_revision(
    training_config, tmp_path, monkeypatch, streaming, revision
):
    training_config.dataset.streaming = streaming
    training_config.dataset.revision = revision
    local_bank = Path(training_config.dataset.root) / "meta" / "paraphrases.json"
    local_bank.unlink()
    cached_bank = write_bank(tmp_path, {SOURCE: ["carry {object}."]})
    download = Mock(return_value=str(cached_bank))
    monkeypatch.setattr(factory, "hf_hub_download", download)
    dataset = make_dataset(training_config)
    (paraphrases,) = dataset.text_augmentations
    assert paraphrases(TASK) == "carry red block."
    download.assert_called_once_with(
        repo_id="test/paraphrases",
        filename="meta/paraphrases.json",
        repo_type="dataset",
        revision=revision,
        cache_dir=factory.HF_LEROBOT_HUB_CACHE,
    )
    assert not local_bank.exists()
    if not streaming:
        torch.testing.assert_close(dataset[0]["action"], torch.tensor([[0.0, 0.0], [1.0, -1.0]]))


def test_existing_local_bank_does_not_require_network(training_config, monkeypatch):
    download = Mock(side_effect=AssertionError("Local banks must work offline"))
    monkeypatch.setattr(factory, "hf_hub_download", download)
    dataset = make_dataset(training_config)
    (paraphrases,) = dataset.text_augmentations
    assert paraphrases(TASK) in [text.format(object="red block") for text in REPLACEMENTS]
    download.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        HfHubHTTPError(
            "Access denied", response=Response(401, request=Request("GET", "https://example.com/bank"))
        ),
        LocalEntryNotFoundError("Offline"),
    ],
)
def test_download_authentication_and_offline_errors_are_preserved(training_config, monkeypatch, error):
    (Path(training_config.dataset.root) / "meta" / "paraphrases.json").unlink()
    monkeypatch.setattr(factory, "hf_hub_download", Mock(side_effect=error))
    with pytest.raises(type(error), match=str(error)):
        make_dataset(training_config)


GRASP = "grasp the {object}"
PLACE = "place the {object} on the marker"


def _annotate_subtasks(root: Path) -> None:
    """Give every frame a two-subtask timeline: grasp from t=0, place from t=0.3."""
    import pandas as pd

    from lerobot.datasets.io_utils import load_info, write_info
    from lerobot.datasets.language import language_feature_info
    from lerobot.utils.constants import LANGUAGE_EVENTS, LANGUAGE_PERSISTENT

    def row(content: str, timestamp: float) -> dict:
        return {
            "role": "assistant",
            "content": content,
            "style": "subtask",
            "timestamp": timestamp,
            "camera": None,
            "tool_calls": None,
        }

    timeline = [row(GRASP.format(object="red block"), 0.0), row(PLACE.format(object="red block"), 0.3)]
    for data_path in (root / "data").rglob("*.parquet"):
        df = pd.read_parquet(data_path)
        df[LANGUAGE_PERSISTENT] = [timeline] * len(df)
        df[LANGUAGE_EVENTS] = [[] for _ in range(len(df))]
        df.to_parquet(data_path)
    info = load_info(root)
    info.features.update(language_feature_info())
    write_info(info, root)


def test_fineart_recipe_paraphrases_inputs_but_not_planner_targets(training_config, monkeypatch):
    """Dataset → paraphrases → FineART's default recipe.

    The task and the action prompt's subtask take the drawn wordings; the planner's
    subtask target stays canonical, so generation learns one wording per subtask.
    """
    from lerobot.datasets.recipe import TrainingRecipe
    from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig
    from lerobot.processor import TransitionKey
    from lerobot.processor.converters import batch_to_transition
    from lerobot.processor.render_messages_processor import RenderTrainingMessagesStep
    from lerobot.utils.constants import MESSAGES_RENDERED

    root = Path(training_config.dataset.root)
    _annotate_subtasks(root)
    write_bank(
        root / "meta",
        {
            SOURCE: REPLACEMENTS,
            GRASP: [GRASP, "grab the {object}"],
            PLACE: [PLACE, "set the {object} down on the marker"],
        },
    )
    dataset = make_dataset(training_config)
    blend = TrainingRecipe.from_dict(FineARTVLAConfig(device="cpu").recipe).blend
    planner = RenderTrainingMessagesStep(blend["high_level_subtask"])
    actor = RenderTrainingMessagesStep(blend["low_level_execution"])

    def render(step: RenderTrainingMessagesStep, item: dict) -> list[dict]:
        out = step(batch_to_transition(item))
        return out[TransitionKey.COMPLEMENTARY_DATA][MESSAGES_RENDERED]

    monkeypatch.setattr(random, "choice", lambda values: values[-1])
    task = REPLACEMENTS[-1].format(object="red block")
    cases = (
        (1, "grasp the red block", "grab the red block"),
        (4, "place the red block on the marker", "set the red block down on the marker"),
    )
    for frame, canonical_subtask, drawn_subtask in cases:
        item = dataset[frame]
        planner_messages = render(planner, item)
        assert [m["content"] for m in planner_messages] == [task, canonical_subtask]
        assert [m["role"] for m in planner_messages] == ["user", "assistant"]
        assert [m["content"] for m in render(actor, item)] == [drawn_subtask]

    # Each load redraws: canonical wordings come back when the first variant is drawn.
    monkeypatch.setattr(random, "choice", lambda values: values[0])
    item = dataset[1]
    assert [m["content"] for m in render(planner, item)] == [TASK, "grasp the red block"]
    assert [m["content"] for m in render(actor, item)] == ["grasp the red block"]

    # Without a bank, the renderer sees the stored annotations unchanged.
    training_config.dataset.paraphrases = None
    canonical = make_dataset(training_config)[4]
    assert [m["content"] for m in render(actor, canonical)] == ["place the red block on the marker"]
