"""
SignBridge-AI - Recognition metrics for gloss sequences (pure Python, no framework).

All metrics come from one Levenshtein alignment per sentence:
  C = correct, S = substitutions, D = deletions, I = insertions, N = reference length
  WER       = (S + D + I) / N            (summed over the corpus, the paper's metric)
  SER       = % sentences with any error (sentence error rate)
  precision = C / (C + S + I)            (of predicted glosses, how many are right)
  recall    = C / (C + S + D)  = C / N   (of reference glosses, how many were found)
  F1        = 2PR / (P + R)
"""


def align_counts(ref, hyp):
    """Return (C, S, D, I) for one reference/hypothesis pair (lists of tokens)."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, C, S, D, I) for ref[:i] vs hyp[:j]
    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0, 0)
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c, cc, s, d, ins = dp[i - 1][j - 1]
            diag = (c, cc + 1, s, d, ins) if ref[i - 1] == hyp[j - 1] else (c + 1, cc, s + 1, d, ins)
            c, cc, s, d, ins = dp[i - 1][j]
            dele = (c + 1, cc, s, d + 1, ins)
            c, cc, s, d, ins = dp[i][j - 1]
            inse = (c + 1, cc, s, d, ins + 1)
            dp[i][j] = min(diag, dele, inse, key=lambda t: (t[0], -t[1]))
    _, C, S, D, I = dp[n][m]
    return C, S, D, I


def corpus_metrics(refs, hyps):
    """refs, hyps: lists of token lists. Returns a dict of percentages (except counts)."""
    assert len(refs) == len(hyps), "refs and hyps must have the same length"
    C = S = D = I = N = wrong = 0
    for r, h in zip(refs, hyps):
        c, s, d, i = align_counts(r, h)
        C, S, D, I, N = C + c, S + s, D + d, I + i, N + len(r)
        wrong += int(s + d + i > 0)
    p = C / (C + S + I) if C + S + I else 0.0
    rc = C / N if N else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    pct = lambda x: round(100 * x, 2)  # noqa: E731
    return {
        "WER": pct((S + D + I) / N) if N else 0.0,
        "SER": pct(wrong / len(refs)) if refs else 0.0,
        "sub_rate": pct(S / N) if N else 0.0,
        "del_rate": pct(D / N) if N else 0.0,
        "ins_rate": pct(I / N) if N else 0.0,
        "precision": pct(p), "recall": pct(rc), "F1": pct(f1),
        "n_sentences": len(refs), "n_ref_glosses": N,
    }


if __name__ == "__main__":
    # hand-checked examples
    assert align_counts("a b c".split(), "a b c".split()) == (3, 0, 0, 0)
    assert align_counts("a b c".split(), "a x c".split()) == (2, 1, 0, 0)
    assert align_counts("a b c".split(), "a c".split()) == (2, 0, 1, 0)
    assert align_counts("a b c".split(), "a b c d".split()) == (3, 0, 0, 1)
    assert align_counts("a b c d".split(), "x a c d e".split())[0] == 3
    m = corpus_metrics([["a", "b", "c", "d"]], [["a", "x", "c", "e", "f"]])
    # ref 4: a ok, b->x sub, c ok, d->e sub, +f ins  -> WER 3/4 = 75
    assert m["WER"] == 75.0 and m["sub_rate"] == 50.0 and m["ins_rate"] == 25.0, m
    assert m["precision"] == 40.0 and m["recall"] == 50.0, m
    print("metrics self-test passed:", m)
