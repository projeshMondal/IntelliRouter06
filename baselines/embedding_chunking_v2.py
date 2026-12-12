"""Uniform event chunking, with a strict independently-tokenized budget."""
from time import perf_counter_ns

POLICY = {'version': 'event-chunks-220-v2', 'content_tokens': 220,
          'max_seq_length': 256, 'overlap': 0,
          'boundary': 'prefer_word_boundary', 'pooling': 'actual-token-weighted-mean',
          'normalize': 'l2'}


def chunks_for_model(text, encoder):
    start = perf_counter_ns()
    tokenizer = encoder.tokenizer
    maximum = int(encoder.max_seq_length)
    special = int(tokenizer.num_special_tokens_to_add(pair=False))
    limit = min(POLICY['content_tokens'], maximum-special)
    if limit < 4:
        raise ValueError('Invalid encoder token budget')

    def encode(s, **kw):
        return tokenizer(s.strip(), truncation=False, verbose=False, **kw)

    # Use the raw text, not token decoding: whitespace and punctuation survive.
    # The production MiniLM tokenizer is fast; fail explicitly for unsupported
    # tokenizers instead of silently changing the representation.
    if not getattr(tokenizer, 'is_fast', False):
        raise ValueError('The 220-token policy requires a fast tokenizer with offsets')
    text = text.strip()
    total = len(encode(text, add_special_tokens=False)['input_ids'])
    if not total:
        raise ValueError('Cannot encode empty/zero-token event')
    remaining = text
    chunks, lengths = [], []
    while remaining:
        # Strip whitespace only at the external boundaries (as ST does).
        remaining = remaining.lstrip()
        if not remaining:
            break
        enc = encode(remaining, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc['input_ids'], enc['offset_mapping']
        if not ids:
            # Tokenizer ignores this suffix (e.g. control characters).
            if chunks:
                chunks[-1] += remaining
                break
            raise ValueError('Zero-token event')
        if len(ids) <= limit:
            cuts = [len(remaining)]
        else:
            # Candidate start of next token. Prefer a word boundary within
            # the last quarter of the budget. Use word_ids when available,
            # otherwise whitespace. Never drop text between offsets.
            words = enc.word_ids() if callable(getattr(enc, 'word_ids', None)) else None
            boundaries = []
            for j in range(limit, max(0, limit*3//4)-1, -1):
                if j == 0:
                    continue
                k = offsets[j][0]
                if 0 < k < len(remaining) and ((words is not None and words[j] != words[j-1]) or remaining[k-1].isspace()):
                    boundaries.append(k)
            cuts = boundaries + [offsets[j][0] for j in range(limit, 0, -1)]
        accepted = None
        for cut in dict.fromkeys(cuts):
            if not 0 < cut <= len(remaining):
                continue
            piece = remaining[:cut].strip()
            n = len(encode(piece, add_special_tokens=False)['input_ids'])
            full = len(encode(piece, add_special_tokens=True)['input_ids'])
            if 0 < n <= limit and full <= maximum:
                accepted = cut, piece, n
                break
        if accepted is None:
            raise ValueError('Unable to make a nonempty token-bounded chunk; no truncation allowed')
        cut, piece, n = accepted
        chunks.append(piece)
        lengths.append(n)
        remaining = remaining[cut:]
    # Verify after all chunk construction (also covers ignored suffix).
    for c,n in zip(chunks,lengths):
        if len(encode(c, add_special_tokens=False)['input_ids']) != n or len(encode(c, add_special_tokens=True)['input_ids']) > maximum:
            raise ValueError('Final chunk validation failed')
    return chunks, lengths, (perf_counter_ns()-start)/1e6, total
