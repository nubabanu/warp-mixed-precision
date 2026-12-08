# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import warp as wp

wp.config.log_level = wp.LOG_WARNING
assert wp.config.log_level == wp.LOG_WARNING  # Warp reads this; the read keeps the assignment live
wp.init()
