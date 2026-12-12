"""MACS adapter for IntelliRouter: reuse the established causal capture and graph.
Timers use monotonic clocks; aggregate exclusive phases, not nested inclusive times.
Import after the repository's baselines directory is on sys.path (as in NB35).
"""
from functools import wraps
from threading import local
from time import perf_counter_ns
from intellirouter_runtime_capture import CaptureOnlyRuntime
from intellirouter_traced_graph import EvolvingGraphWithTraceRefs
from .runtime_telemetry import TimingLedger


def elapsed(t):
    return (perf_counter_ns()-t)/1e6


class LiveCapture(CaptureOnlyRuntime):
    def __init__(self, *, policy, ledger, **kwargs):
        super().__init__(**kwargs)
        self.policy, self.ledger = policy, ledger

    def on_inference_start(self, **kwargs):
        t = perf_counter_ns()
        rid = kwargs['context']['decision']['inference_id']
        try:
            metadata = super().on_inference_start(**kwargs)
            self.policy.register(metadata, capture_callback_ms=elapsed(t))
            return metadata
        finally:
            self.ledger.record(rid, 'feature_callback_total_ms', elapsed(t))

    def on_inference_end(self, **kwargs):
        t = perf_counter_ns()
        try:
            return super().on_inference_end(**kwargs)
        finally:
            self.ledger.record(kwargs['inference_id'], 'response_registration_ms', elapsed(t))


class TimedContextBuilder:
    def __init__(self, delegate, ledger):
        self.delegate, self.ledger = delegate, ledger

    def build(self, graph, run_id):
        t = perf_counter_ns()
        try:
            return self.delegate.build(graph, run_id)
        finally:
            self.ledger.record(run_id, 'context_build_ms', elapsed(t))


class TimedGraph(EvolvingGraphWithTraceRefs):
    def __init__(self, *args, ledger, **kwargs):
        self.ledger = ledger
        self._timing_local = local()
        if kwargs.get('context_builder') is not None:
            kwargs['context_builder'] = TimedContextBuilder(kwargs['context_builder'], ledger)
        super().__init__(*args, **kwargs)

    def _on_decision_start(self, run_id, input_messages=None):
        if not self.capture_router_context:
            return super()._on_decision_start(run_id, input_messages=input_messages)
        t = perf_counter_ns()
        try:
            return super()._on_decision_start(run_id, input_messages=input_messages)
        finally:
            duration = elapsed(t)
            self._timing_local.decision_start_ms = duration
            self.ledger.record(run_id, 'decision_context_total_ms', duration)

    def on_chat_model_start(self, *args, run_id, **kwargs):
        t = perf_counter_ns()
        self._timing_local.decision_start_ms = 0.0
        try:
            return super().on_chat_model_start(*args, run_id=run_id, **kwargs)
        finally:
            ms = elapsed(t)
            nested = self._timing_local.decision_start_ms
            self.ledger.record(run_id, 'graph_pre_callback_ms', max(0., ms-nested))

    def on_llm_end(self, *args, run_id, **kwargs):
        t = perf_counter_ns()
        try:
            return super().on_llm_end(*args, run_id=run_id, **kwargs)
        finally:
            self.ledger.record(run_id, 'post_callback_total_ms', elapsed(t))

    def on_llm_error(self, *args, run_id, **kwargs):
        t = perf_counter_ns()
        try:
            return super().on_llm_error(*args, run_id=run_id, **kwargs)
        finally:
            self.ledger.record(run_id, 'post_callback_total_ms', elapsed(t))


def _timed_event(name):
    original = getattr(EvolvingGraphWithTraceRefs, name)
    @wraps(original)
    def wrapped(self, *args, run_id, **kwargs):
        t = perf_counter_ns()
        try:
            return original(self, *args, run_id=run_id, **kwargs)
        finally:
            self.ledger.record(run_id, 'graph_'+name+'_ms', elapsed(t))
    return wrapped


# Measure graph management between inferences without modifying graph semantics.
for _name in ('on_chain_start','on_chain_end','on_chain_error',
              'on_tool_start','on_tool_end','on_tool_error'):
    setattr(TimedGraph, _name, _timed_event(_name))


class MACSRuntimeAdapter:
    def __init__(self, router, *, encoder, model_id):
        self.router = router
        self.ledger = TimingLedger()
        self.capture = None
        if router.policy is not None:
            self.capture = LiveCapture(policy=router.policy, ledger=self.ledger,
                encoder=encoder, output_dir=router.capture_dir, model_id=model_id,
                device='cpu', temperature=0.20, top_k=None,
                cache_dir=router.capture_dir/'cache')

    def graph_factory(self, *args, **kwargs):
        return TimedGraph(*args, ledger=self.ledger, **kwargs)

    def attach(self, benchmark):
        benchmark.agent_chat_model = self.router.chat_model
        benchmark.capture_router_context = self.capture is not None
        benchmark.strict_graph_snapshots = False
        benchmark.graph_snapshot_dir = None
        benchmark.runtime_capture = self.capture
        benchmark.evolving_graph_factory = self.graph_factory


