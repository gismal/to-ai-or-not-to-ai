"""The memory gauge: the app's own working memory, apart from mapped library files."""

import sys

import pytest
from prometheus_client import REGISTRY

from src.infra.metrics import _proc_status_bytes

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="/proc/self/status exists only on Linux",
)


@linux_only
def test_working_memory_is_read_from_proc():
    assert _proc_status_bytes("RssAnon") > 0


def test_a_field_that_does_not_exist_reads_as_zero():
    assert _proc_status_bytes("NoSuchField") == 0.0


@linux_only
def test_the_gauge_is_exported_for_both_kinds():
    """Read at scrape time: a /metrics request gets current numbers for anon and file."""
    for kind in ("anon", "file"):
        value = REGISTRY.get_sample_value("ai_detector_memory_bytes", {"kind": kind})
        assert value is not None and value > 0
