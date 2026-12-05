# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from typing import Any

from mpwarp.tables import ANSWER_BEGIN, ANSWER_END, still_hot, unbacked_numbers


def test_answer_check_finds_a_number_the_tables_lack() -> None:
    readme = f"{ANSWER_BEGIN}\nAn error of 1.69 after 100 steps of 0.01 K.\n{ANSWER_END}\n"
    tables, config = "| 1.69 | 100 |", {"amplitude_k": 0.01}
    assert unbacked_numbers(readme, tables, config) == []
    assert unbacked_numbers(readme.replace("1.69", "1.70"), tables, config) == ["1.70"]


def test_a_wait_ran_out_only_if_the_gpu_was_still_above_the_limit() -> None:
    def run(temperature: str | None) -> dict[str, Any]:
        return {"before": {"nvidia_smi": None if temperature is None else {"temperature.gpu": temperature}}}

    assert still_hot(run("80.5"), 80)
    assert not still_hot(run("80.0"), 80)
    assert not still_hot(run(None), 80)
