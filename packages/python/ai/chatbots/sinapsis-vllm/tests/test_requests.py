from types import SimpleNamespace

import pytest
from sinapsis_vllm.helpers.requests import aggregate_event, pending_packets, paired_outputs


def test_skip_cache_preserve_order():
    cached = SimpleNamespace(termination=SimpleNamespace(finish_reason="cache_hit"))
    a, b = SimpleNamespace(termination=None), SimpleNamespace(termination=None)
    result = pending_packets([a, cached, b])
    assert result[0] is a and result[1] is b


def test_batch_mismatch():
    with pytest.raises(RuntimeError):
        paired_outputs([object()], [])
    with pytest.raises(RuntimeError):
        paired_outputs([object()], [SimpleNamespace(outputs=[])])


class Event:
    def __init__(self, text):
        self.text = text

    def add(self, other, aggregate):
        assert aggregate
        self.text += other.text


def test_aggregate_does_not_mutate_delta():
    first, second = Event("a"), Event("b")
    total = aggregate_event(None, first)
    aggregate_event(total, second)
    assert total.text == "ab" and first.text == "a" and second.text == "b"
