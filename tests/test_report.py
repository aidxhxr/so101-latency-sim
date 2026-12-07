import json

import pytest

from so101_lsim.report import mcnemar_p, paired_table, success_table


def test_mcnemar_matches_hand_computed_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 6) == pytest.approx(2 / 64)  # all six discordant pairs one way
    assert mcnemar_p(1, 9) == pytest.approx(2 * 11 / 1024)


def test_tables_pair_episodes_by_seed(tmp_path):
    rows = []
    for seed in range(4):
        rows.append({"strategy": "naive", "horizon": None, "delay": 3, "seed": seed, "success": seed < 1})
        rows.append({"strategy": "rtc-id", "horizon": "10", "delay": 3, "seed": seed, "success": seed < 3})
    summary = [
        {"strategy": "naive", "horizon": None, "delay": 3, "success_rate": 0.25, "wilson95": [0.05, 0.7]},
        {"strategy": "rtc-id", "horizon": "10", "delay": 3, "success_rate": 0.75, "wilson95": [0.3, 0.95]},
    ]
    (tmp_path / "closed_loop.json").write_text(json.dumps({"rows": rows, "summary": summary}))
    paired = paired_table(tmp_path)
    assert "| 3 | async, RTC Jacobian-free (lerobot), horizon 10 vs async, naive switch | 2 | 0 |" in paired
    assert "**75%** (30–95)" in success_table(tmp_path)
