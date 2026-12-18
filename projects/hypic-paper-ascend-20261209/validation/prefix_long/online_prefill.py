"""Online scheduling experiment for the vLLM 0.30 async V1 scheduler.

No cohort, request-ID sorting, input inspection or replay. At most one bounded
prefill burst while decode is waiting. The native scheduler owns all updates.
"""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class PrefillFirst(AsyncScheduler):
    _isolate = False
    _deferred = 0

    def schedule(self, throttle_prefills=False):
        decoding = any(r.num_computed_tokens >= r.num_prompt_tokens
                       for r in self.running)
        pending = (any(r.num_computed_tokens < r.num_prompt_tokens for r in self.running)
                   or (len(self.running) < self.max_num_running_reqs and bool(self.waiting)))
        self._isolate = (not throttle_prefills and decoding and pending
                         and self._deferred < 16)
        try:
            output = super().schedule(throttle_prefills=throttle_prefills)
            if self._isolate:
                # A blocked prefill must not stall decode on the next step.
                self._deferred = self._deferred + 1 if output.total_num_scheduled_tokens else 16
            else:
                self._deferred = 0
            return output
        finally:
            self._isolate = False

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        n = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if self._isolate and num_computed_tokens >= request.num_prompt_tokens:
            return 0
        return n
