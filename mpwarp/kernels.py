# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The one Warp kernel of this package. Warp compiles its body; Python never runs it."""

import warp as wp


@wp.kernel
def count_unchanged(old: wp.array2d[wp.float64], new: wp.array2d[wp.float64], counts: wp.array[wp.int32]):
    """Add one to counts[case] for every value of the case that a step left exactly as it was."""
    case, i = wp.tid()
    if new[case, i] == old[case, i]:
        wp.atomic_add(counts, case, 1)
