# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Ask a frame about another part than the instructed one, from a dataset's per-part labels (meta/parts.json)."""

import json
import random
from pathlib import Path

import torch

from lerobot.utils.constants import LABELS_ONLY, LANGUAGE_PERSISTENT, PART_PROGRESS

from .language_render import is_labels_only, select_component
from .recipe import TrainingRecipe

PARTS_PROGRESS = "parts.progress"  # (P,) each part's progress, in meta/parts.json order
PARTS_STAGE = "parts.stage"  # (P,) index in the stage list of each part's next subtask, -1 where it has none


class OtherPartTasks:
    """Of the samples the recipe renders without actions (subtask prediction), a ``share`` of those where another
    part has a next subtask ask about that part: its task, its subtask as the text target and its progress as the
    progress target. The recipe's blend weights stay as they are. Without a recipe (prompts that are the task), a
    ``share`` of all such samples asks about that part and becomes labels-only: progress only, no actions. Each
    access draws afresh. Apply before paraphrases, which match canonical tasks.

    meta/parts.json: ``{"stages": [...], "parts": {name: {"task": ..., "subtasks": {stage: text}}}}``.
    """

    def __init__(self, path: str | Path, share: float, recipe: TrainingRecipe | None) -> None:
        if not 0 < share <= 1:
            raise ValueError(f"share must be in (0, 1], got {share}")
        components = [] if recipe is None else recipe.blend.values() if recipe.blend is not None else [recipe]
        if recipe is not None and all(component.trains_actions for component in components):
            raise ValueError("Asking about other parts needs a recipe component without actions")
        meta = json.loads(Path(path).read_text())
        self.stages: list[str] = meta["stages"]
        self.tasks = [part["task"] for part in meta["parts"].values()]
        self.subtasks: list[dict[str, str]] = [part["subtasks"] for part in meta["parts"].values()]
        self.share, self.recipe = share, recipe

    def apply(self, item: dict) -> None:
        """Relabel the item in place, or leave it. Python's random generator follows the worker seed."""
        if item.get("task") not in self.tasks:
            return
        task, stages = self.tasks.index(item["task"]), item[PARTS_STAGE]
        others = [k for k in range(len(self.tasks)) if k != task and stages[k] >= 0]
        if self.recipe is None:
            asks = bool(others)
        else:
            labels_only = is_labels_only(item.get(LABELS_ONLY))
            component = select_component(self.recipe, int(item["index"]), labels_only)
            asks = bool(others) and component is not None and not component.trains_actions
        if not asks or random.random() >= self.share:
            return
        k = random.choice(others)
        if self.recipe is None:
            # The actions are the instructed part's, so asking about another part trains its progress only.
            item[LABELS_ONLY] = torch.ones_like(item[LABELS_ONLY])
        else:
            subtask = self.subtasks[k][self.stages[int(stages[k])]]
            # The episode's language rows describe the instructed part, so the other part's subtask replaces them.
            row = {
                "role": "assistant",
                "content": subtask,
                "style": "subtask",
                "timestamp": 0.0,
                "camera": None,
            }
            item[LANGUAGE_PERSISTENT] = [{**row, "tool_calls": None}]
        item["task"] = self.tasks[k]
        item[PART_PROGRESS] = item[PARTS_PROGRESS][k].reshape_as(item[PART_PROGRESS])  # loaders give it as ()
