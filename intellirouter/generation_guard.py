"""Generation-limit failure, not a transport error or a fallback decision."""

class OutputLimitReached(RuntimeError):
    def __init__(self, inference_id, backend, limit):
        self.inference_id = str(inference_id)
        self.backend = backend
        self.limit = limit
        super().__init__(f"INTELLIROUTER_OUTPUT_LIMIT:{self.inference_id}:{backend}:{limit}")


def output_limit_error(exc):
    """Recognize our exception through wrappers; never match generic timeout text."""
    seen = set()
    todo = [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, OutputLimitReached):
            return e
        todo.extend([getattr(e, '__cause__', None), getattr(e, '__context__', None)])
        todo.extend(getattr(e, 'exceptions', ()) or ())
    return None
