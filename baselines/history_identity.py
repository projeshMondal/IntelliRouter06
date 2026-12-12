"""Resolve previously visible history bundles without using IDs as ML features."""
from __future__ import annotations
from datetime import datetime


def message_id(message):
    value = message.get('message_id') or message.get('id')
    return str(value) if value else None


def resolve_history_bundle(message, candidates, *, agent, scope):
    """Candidates must already be fingerprint-matched, unused and pre-decision.

    Returns (bundle, status), where status is matched/missing/ambiguous.
    Conflicting known message IDs are not interchangeable even if text matches.
    Repeated registrations of one ID are safe only with equal event signatures.
    In unresolved ambiguity a deterministic best-effort bundle is returned for
    diagnostics; caller must keep history_complete false.
    """
    mid = message_id(message)
    def order(b):
        return (b['agent'] != agent, b['scope'] != scope,
                datetime.fromisoformat(b['available_at'].replace('Z', '+00:00')), b['bundle_id'])
    candidates = sorted(candidates, key=order)
    if mid:
        exact = [b for b in candidates if b.get('message_id') == mid]
        if exact:
            if len(exact) == 1:
                return exact[0], 'matched'
            signatures = [tuple(b.get('event_text_hashes') or []) for b in exact]
            return exact[0], ('matched' if signatures[0] and all(s == signatures[0] for s in signatures) else 'ambiguous')
        # Never substitute a known different occurrence. Legacy records lacking
        # IDs may still be used if there is exactly one eligible such candidate.
        candidates = [b for b in candidates if not b.get('message_id')]
    if not candidates:
        return None, 'missing'
    return candidates[0], 'matched' if len(candidates) == 1 else 'ambiguous'
