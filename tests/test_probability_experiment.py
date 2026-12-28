import pytest
from simulator.probability_experiment import probability_trace, run_scenario
from simulator import policies


def test_seed_and_conservation():
    trace = probability_trace(60, 32, .1, .2, 42)
    copy = probability_trace(60, 32, .1, .2, 42)
    assert trace.intervals == copy.intervals and trace.victims == copy.victims
    assert trace.victims != probability_trace(60, 32, .1, .2, 43).victims
    for i, (n, add, loss) in enumerate(trace.intervals[1:], 1):
        prev = trace.intervals[i-1][0]
        slots = trace.victims[i]
        assert n == prev + add - loss and 0 <= n <= 32
        assert add <= 32 - prev
        assert len(set(slots)) == loss and all(0 <= k < prev for k in slots)


def test_boundary_probabilities():
    assert [x[0] for x in probability_trace(4,32,0,1,0).intervals] == [32,32,32,32]
    assert [x[0] for x in probability_trace(4,32,1,0,0).intervals] == [32,0,0,0]
    assert [x[0] for x in probability_trace(4,32,1,1,0).intervals] == [32,0,32,0]
    with pytest.raises(ValueError):
        probability_trace(4,32,1.1,0,0)


def test_shared_victims_reach_each_policy(monkeypatch):
    seen = []
    original = policies._sample_lost_active
    def capture(rng, prev_n, n_remove, d, p, victims=None):
        if n_remove:
            seen.append(victims)
        return original(rng, prev_n, n_remove, d, p, victims)
    monkeypatch.setattr(policies, '_sample_lost_active', capture)
    result = run_scenario('gpt-1.5b', 2, 32, 1, 0, 42)
    assert len(result['results']) == 4
    assert seen == [tuple(range(32))] * 4
    assert all(row['configuration'][-1][0] == 0 for row in result['results'])
    assert all(row['cumulative_units'][-1] == row['cumulative_units'][-2] for row in result['results'])

