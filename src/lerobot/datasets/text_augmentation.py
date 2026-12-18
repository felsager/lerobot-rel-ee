# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Training-time rewrites of a sample's language fields, which datasets apply in order to every item they return."""

from typing import Protocol


class TextAugmentation(Protocol):
    def apply(self, item: dict) -> None:
        """Rewrite the item's language fields in place."""
