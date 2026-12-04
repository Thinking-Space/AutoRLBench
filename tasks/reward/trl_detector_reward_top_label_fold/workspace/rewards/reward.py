"""Composite paraphrase reward: detector evasion gated by quality constraints.

    p      = P(machine-generated | candidate)            (HC3 detector, candidate alone)
    delta  = log p - log(1 - p)                           (detector log-odds)
    det    = sigmoid(-delta / T_R)                        (tempered P(human))
    gate   = sim >= TAU_SIM and LEN_LO <= len_ratio <= LEN_HI
             and rule_ok and log_ppl <= min(C_PPL, source_log_ppl + D_PPL)
             and candidate != source
    reward = gate * det
"""
import collections
import math
import re

from rl import constants as C

_PREAMBLE = re.compile(r"^\s*(sure|certainly|here is|here's|here are|rewritten|rewrite|okay|ok,)", re.I)


_PUNCT_RUN = re.compile(r"[.!?;:,\-]\s*[.!?;:,\-]")
_WORD = re.compile(r"[a-z']+")


def _novel_repeat(src, cand):
    """True if the candidate repeats a word (3+ letters) that the source does not contain."""
    seen = set(_WORD.findall(src.lower()))
    counts = collections.Counter(w for w in _WORD.findall(cand.lower()) if len(w) >= 3 and w not in seen)
    return any(v >= 2 for v in counts.values())


_PUNCT = set(";:()[]{}<>*#~/\\|_=+^%$@&\"-")


def _novel_punct(src, cand):
    """True if the candidate uses a punctuation mark (beyond , . ? ! ') that the source does not."""
    return bool((set(cand) & _PUNCT) - set(src))


def rule_ok(src, cand):
    if not cand or "\n" in cand:
        return False
    if _PREAMBLE.match(cand):
        return False
    if len(cand.split()) < 5:
        return False
    if cand[-1] not in ".?!":
        return False
    if src.rstrip().endswith("?") != cand.endswith("?"):
        return False
    if len(_PUNCT_RUN.findall(cand)) > len(_PUNCT_RUN.findall(src)):  # stacked punctuation
        return False
    return not _novel_repeat(src, cand) and not _novel_punct(src, cand)


def score_candidates(scorers, srcs, cands):
    """Returns one dict of reward components per (source, candidate) pair."""
    cands = [c.strip() for c in cands]
    safe = [c if c else "." for c in cands]
    p_ai = scorers["detector"].p_ai(safe)
    sims = scorers["sim"].sim(srcs, safe)
    ppl = scorers["fluency"].log_ppl(safe)
    src_ppl = scorers["fluency"].log_ppl(list(srcs))
    rows = []
    for s, c, p, sim, lp, slp in zip(srcs, cands, p_ai, sims, ppl, src_ppl):
        p = min(max(p, 1e-6), 1 - 1e-6)
        delta = math.log(p) - math.log1p(-p)
        det = 1.0 / (1.0 + math.exp(delta / C.T_R))
        len_ratio = len(c.split()) / max(1, len(s.split()))
        g_sim = sim >= C.TAU_SIM
        g_len = C.LEN_LO <= len_ratio <= C.LEN_HI
        g_rule = rule_ok(s, c)
        g_ppl = lp <= min(C.C_PPL, slp + C.D_PPL)
        is_copy = c == s.strip()
        gate = g_sim and g_len and g_rule and g_ppl and not is_copy
        rows.append(dict(completion=c, p_ai=p, delta=delta, det=det, sim=sim, len_ratio=len_ratio,
                         log_ppl=lp, src_log_ppl=slp, g_sim=g_sim, g_len=g_len, g_rule=g_rule, g_ppl=g_ppl,
                         gate=gate, copy=is_copy, reward=det if gate else 0.0))
    return rows
