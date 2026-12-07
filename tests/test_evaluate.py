import numpy as np
import pytest

from so101_lsim.evaluate import CHUNK, cells, run_async, run_sync, wilson
from so101_lsim.sim import PickPlaceSim


class Counter:
    """Stub policy: the k-th chunk commands joint targets k + i/1000 at step i, so the command stream
    shows which chunk and which index the controller used at every tick."""

    def __init__(self):
        self.calls = []

    def __call__(self, obs, seed, k, guidance=None, prev=None, delay=0, end=None):
        self.calls.append({"k": k, "prev": None if prev is None else len(prev), "delay": delay, "end": end})
        raw = np.tile((k + np.arange(CHUNK) / 1000)[:, None], (1, 6)).astype(np.float32)
        return raw, raw


@pytest.fixture(scope="module")
def sim():
    return PickPlaceSim(render=False)


def test_async_switches_to_the_new_chunk_at_its_arrival_index(sim):
    policy, trace = Counter(), {}
    run_async(sim, policy, seed=1_000_000, delay=3, replan=10, max_ticks=40, guidance=None, horizon=None, trace=trace)
    c = trace["commands"][:, 0]
    assert trace["switches"] == [13, 23, 33]
    assert c[12] == pytest.approx(0.012)  # old chunk still running
    assert c[13] == pytest.approx(1.003)  # new chunk, skipping the 3 actions computed for ticks already gone
    assert c[3] == pytest.approx(0.003) and np.allclose(c[:3], c[0])  # held still before the first chunk


def test_a_chunk_due_when_the_next_request_goes_out_still_runs(sim):
    policy, trace = Counter(), {}
    run_async(sim, policy, 1_000_000, delay=10, replan=10, max_ticks=35, guidance="identity", horizon=10, trace=trace)
    c = trace["commands"][:, 0]
    assert trace["switches"] == [20, 30]
    assert c[10] == pytest.approx(0.010) and c[20] == pytest.approx(1.010)
    assert [x["prev"] for x in policy.calls] == [None, CHUNK - 10, CHUNK - 10, CHUNK - 10]


def test_guided_requests_carry_the_unexecuted_remainder(sim):
    policy = Counter()
    run_async(sim, policy, 1_000_000, 4, 10, 30, guidance="identity", horizon=10)
    assert policy.calls[0]["prev"] is None
    assert [c["prev"] for c in policy.calls[1:]] == [CHUNK - 10, CHUNK - 10]
    assert all(c["delay"] == 4 and c["end"] == 10 for c in policy.calls)


def test_sync_holds_the_arm_while_waiting(sim):
    policy, trace = Counter(), {}
    run_sync(sim, policy, 1_000_000, delay=2, replan=5, max_ticks=14, trace=trace)
    c = trace["commands"][:, 0]
    assert len(c) == 14
    assert c[7] == c[6] == pytest.approx(0.004)  # waiting for chunk 1: last command held
    assert c[9] == pytest.approx(1.0) and trace["switches"] == [9]


@pytest.mark.parametrize("delay,replan", [(9, 50), (3, 12), (0, 12)])
def test_sync_stops_at_the_tick_limit_like_async(sim, delay, replan):
    for run in (
        lambda tr: run_sync(sim, Counter(), 1_000_000, delay, replan, max_ticks=37, trace=tr),
        lambda tr: run_async(sim, Counter(), 1_000_000, delay, 12, 37, None, None, trace=tr),
    ):
        trace = {}
        run(trace)
        assert len(trace["commands"]) == 37


def test_cells_only_expand_rtc_over_horizons():
    out = cells(["sync", "rtc-id"], [0, 3], [None, 10])
    assert out == [
        ("sync", 0, None),
        ("rtc-id", 0, None),
        ("rtc-id", 0, 10),
        ("sync", 3, None),
        ("rtc-id", 3, None),
        ("rtc-id", 3, 10),
    ]


def test_wilson_interval_brackets_the_rate():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.2


def test_merge_refuses_overlapping_runs(tmp_path):
    import json

    from so101_lsim.evaluate import merge

    row = {
        "strategy": "naive",
        "delay": 0,
        "horizon": None,
        "seed": 1,
        "success": True,
        "ticks_to_success": 30,
        "switch_jump_rad": 0.1,
    }
    for name, rows in [("a", [row]), ("b", [dict(row, strategy="sync")])]:
        (tmp_path / f"{name}.json").write_text(json.dumps({"rows": rows, "config": {}}))
    res = merge([str(tmp_path / "a.json"), str(tmp_path / "b.json")], str(tmp_path / "out.json"))
    assert {r["strategy"] for r in res["summary"]} == {"naive", "sync"}
    with pytest.raises(SystemExit):
        merge([str(tmp_path / "a.json"), str(tmp_path / "a.json")], str(tmp_path / "out.json"))
