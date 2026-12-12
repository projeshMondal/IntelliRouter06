"""IntelliRouter's reusable runtime facade. One instance per workflow.
No MACS dependency, no retraining, no recalibration; reuse frozen V2 artifacts.
"""
from pathlib import Path
from .frozen_runtime import FrozenRuntimePolicy


class IntelliRouter:
    def __init__(self, *, slm, llm, policy_name, output_dir, frozen=None,
                 seed=42, temperature=0.0, max_output_tokens=1024):
        from .router import RandomRouter
        from .frozen_runtime_chat import RuntimeRouterChatModel
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.policy_name = policy_name
        self.capture_dir = self.output_dir / 'capture'
        self.decision_log = self.output_dir / 'routing_decisions.jsonl'
        if frozen is None:
            if policy_name not in ('always_slm', 'always_llm'):
                raise ValueError('A frozen model is required for a learned policy')
            self.policy = None
            forced = {'always_slm':'slm', 'always_llm':'llm'}[policy_name]
        else:
            if frozen.spec['model'] != policy_name:
                raise ValueError('Frozen model/policy mismatch')
            self.policy = FrozenRuntimePolicy(frozen, self.capture_dir)
            forced = None
        self.transport = RandomRouter(slm=slm, llm=llm, seed=seed, capture_logprobs=False)
        self.chat_model = RuntimeRouterChatModel(self.transport, decision_log=self.decision_log,
                            policy=self.policy, forced_backend=forced,
                            temperature=temperature, max_output_tokens=max_output_tokens)

    def close(self):
        self.transport.close()
