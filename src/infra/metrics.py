"""
custom Prometheus metrics for the AI Detector
Prometheus metrics must be module-level singletons. If they're defined inside a
class or function, duplicate registration errors occur on reload. Keeping them
here makes them importable from anywhere without side effects
"""

from prometheus_client import Counter, Gauge, Histogram

from src.core.enums import PredictionLabel

# -- Prediction tracking ------------------
PREDICTION_COUNTER = Counter(
    name="ai_detector_predictions_total",
    documentation="Total predictions made, labelled by outcome.",
    labelnames=["label"],
    # Labels: REAL | AI_GENERATED | UNCERTAIN_LEANING_AI |
    #         UNCERTAIN_LEANING_REAL | UNCERTAIN_NEUTRAL
)

# -- Cache behaviour -----------------------
CACHE_COUNTER = Counter(
    name="ai_detector_cache_total",
    documentation="Cache hits and misses for pHash-based prediction caching.",
    labelnames=["result"],
    # Labels: hit | miss
)

# -- Familiarity checks ----------------------
FAMILIARITY_COUNTER = Counter(
    name="ai_detector_familiarity_total",
    documentation="How often the familiarity check called an image familiar or unfamiliar.",
    labelnames=["result"],
    # Labels: familiar | unfamiliar
)

# -- Inference latency ----------------------
INFERENCE_HISTOGRAM = Histogram(
    name="ai_detector_inference_duration_seconds",
    documentation="Time spent running ONNX inference (excludes cache hits).",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0],
)

# -- Explain (GradCAM) latency ------------------
EXPLAIN_HISTOGRAM = Histogram(
    name="ai_detector_explain_duration_seconds",
    documentation="Time spent running GradCAM explanation",
    buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0],
)


# -- Memory, split by kind ---------------------------
# process_resident_memory_bytes (the default metric) counts everything resident, including
# torch's and onnxruntime's library files mapped into memory. The system can drop and reload
# those, so they overstate the risk on a 512 MB server. RssAnon is the app's own working
# memory: that's the part that runs a server out of memory.
def _proc_status_bytes(field: str) -> float:
    """One memory field of /proc/self/status, in bytes. 0 where it doesn't exist (macOS, Windows)."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith(f"{field}:"):
                    return float(line.split()[1]) * 1024  # the file reports kB
    except OSError:
        pass
    return 0.0


MEMORY_GAUGE = Gauge(
    name="ai_detector_memory_bytes",
    documentation="Resident memory by kind: anon = the app's own working memory, "
    "file = mapped library files the system can drop and reload.",
    labelnames=["kind"],
)
# read at scrape time, so the numbers are always current
MEMORY_GAUGE.labels(kind="anon").set_function(lambda: _proc_status_bytes("RssAnon"))
MEMORY_GAUGE.labels(kind="file").set_function(lambda: _proc_status_bytes("RssFile"))

# -- Start every label series at 0 ------------------
# A counter that first appears already at 1 makes rate() and increase() miss that first event,
# and the donut chart only lists labels that have occurred. Creating the series up front fixes both.
for _label in PredictionLabel:
    PREDICTION_COUNTER.labels(label=_label.value)
for _result in ("hit", "miss"):
    CACHE_COUNTER.labels(result=_result)
