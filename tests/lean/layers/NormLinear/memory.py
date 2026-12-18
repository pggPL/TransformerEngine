# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract NormLinear storage and scheduling decisions."""

from layers.Linear.memory_support import emit


if __name__ == "__main__":
    emit("NormLinear")
