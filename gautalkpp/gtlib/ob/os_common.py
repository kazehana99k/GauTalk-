#!/usr/bin/env python3
"""Lens 2 (reference-speaker signal) shared code.  READ-ONLY inputs:
  R93 L2 segments + frame streams: audit_1005_rl/ceiling/cache/ob_cache.npz (built from work/s3r4_prep.pkl;
  units with split <= 8 only, spans with >= 17 segments; split 9 asserted absent at build)
  words: .scratch_r91/m13/asr_snapped/ob_NNN.json; LLM yes/no labels: .scratch_r91/m13/qanno/ob_NNN.json; Qwen3 layer-18 vectors:
  .scratch_r91/m13/qwen/ob_NNN.npz.  Never opens a split-9 unit (asserted in unit_ok)."""
from gtlib import paths as _gtpaths
import json, re
from pathlib import Path
import numpy as np
J = Path ( _gtpaths.src('J') )
OS = J / 'audit_1006_sem' / (_gtpaths.fname('ref_name') + '_signal'); OUT = OS / 'out'; CACHE = OS / 'cache'
CEIL_CACHE = J / 'audit_1005_rl/ceiling/cache/ob_cache.npz'
M13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
FPS = 25
_gtpaths.mkdir(OUT); _gtpaths.mkdir(CACHE)

CATS = ['NEG', 'AFF', 'SELF', 'WE', 'ADDR', 'NUM', 'ENUM', 'CONTR', 'QUEST', 'INTENS', 'HEDGE', 'THANK', 'DEIX', 'TEMP', 'INCL', 'COMP', 'EMO']
QCATS = ['NEG', 'SELF', 'WE', 'ADDR', 'THANK', 'NUM']           # qanno (M13H v3, Qwen3 yes/no) categories
NUMW = set('two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty '
           'thirty forty fifty sixty seventy eighty ninety hundred hundreds thousand thousands million millions billion billions trillion '
           'trillions percent half dozen dozens'.split())
LEX1 = dict(
    NEG=set('not no never nothing nobody none neither nor cannot'.split()),
    AFF=set('yes yeah yep absolutely indeed certainly'.split()),
    SELF=set("i me my mine myself i'm i've i'll i'd".split()),
    WE=set("we us our ours ourselves we're we've we'll we'd".split()),
    ADDR=set("you your yours yourself yourselves you're you've you'll you'd".split()),
    ENUM=set(),                                   # clause-initial ordinals, handled in tag_words (v2)
    CONTR=set('but however although though instead whereas nevertheless nonetheless'.split()),
    INTENS=set('very really incredibly extremely truly deeply enormously tremendously especially particularly completely totally entirely '
               'highly hugely remarkably'.split()),
    HEDGE=set('maybe perhaps probably possibly might somewhat likely seem seems seemed'.split()),   # 'i believe' dropped in v2 (conviction)
    THANK=set('thank thanks thankful grateful gratitude congratulations welcome hello'.split()),
    DEIX=set('this these those here'.split()),
    TEMP=set('now today tonight'.split()),
    INCL=set('everyone everybody everything every all whole entire together across'.split()),
    COMP=set('more most less least better best worse worst greater greatest bigger biggest larger largest higher highest lower lowest stronger '
             'strongest than'.split()),
    EMO=set('love loved hope hopes hopeful proud pride fear fears afraid angry anger sad sadness happy joy grief pain hurt heartbreaking '
            'heartbroken tragic tragedy terrible horrible wonderful amazing outrageous shameful unacceptable worried worry anxious frustrated '
            'frustration inspiring inspired courage brave devastating devastated celebrate'.split()))
PHRASES = [('AFF', ('of', 'course')), ('ENUM', ('in', 'addition')), ('CONTR', ('even', 'though')), ('CONTR', ('on', 'the', 'other', 'hand')),
           ('HEDGE', ('i', 'think')), ('HEDGE', ('i', 'guess')), ('HEDGE', ('sort', 'of')), ('HEDGE', ('kind', 'of')),
           ('THANK', ('good', 'morning')), ('THANK', ('good', 'evening')), ('THANK', ('good', 'afternoon')), ('THANK', ('god', 'bless'))]


def norm(w):
    w = w.lower().replace('’', "'").replace('‘', "'")
    return re.sub(r"[^a-z0-9'%$]", '', w).strip("'")


def unit_ok(u):
    k = int(u.split('_')[1]); assert k % 10 != 9, f'split-9 unit {u} must never be read'; return True


def tag_words(raw):
    """raw: list of word strings (with punctuation). Returns (toks, cats [n, len(CATS)] bool, sent_id [n], pos_in_sent [n] in [0,1],
    is_q [n]).  Sentences end at a word whose stripped text ends with . ? !"""
    toks = [norm(w) for w in raw]; n = len(toks); C = np.zeros((n, len(CATS)), bool); ci = {c: i for i, c in enumerate(CATS)}
    ends = np.array([w.strip()[-1:] in '.?!' for w in raw]); qend = np.array([w.strip()[-1:] == '?' for w in raw])
    sid = np.concatenate([[0], np.cumsum(ends[:-1])]).astype(int) if n else np.zeros(0, int)
    pos = np.zeros(n); isq = np.zeros(n, bool)
    for s in np.unique(sid):
        ix = np.flatnonzero(sid == s); pos[ix] = (np.arange(len(ix)) + 0.5) / len(ix); isq[ix] = qend[ix[-1]]
    prev_punct = np.r_[True, np.array([w.strip()[-1:] in '.?!,;:' for w in raw[:-1]], bool)] if n else np.zeros(0, bool)
    for i, t in enumerate(toks):
        if not t: continue
        for c, S in LEX1.items():
            if t in S: C[i, ci[c]] = True
        if t.endswith("n't"): C[i, ci['NEG']] = True
        if t == 'yet' and prev_punct[i]: C[i, ci['CONTR']] = True
        if re.search(r'\d', t) or t in NUMW: C[i, ci['NUM']] = True
    for c, ph in PHRASES:
        L = len(ph)
        for i in range(n - L + 1):
            if tuple(toks[i:i + L]) == ph: C[i, ci[c]] = True
    # 'kind of'/'sort of' only count as HEDGE when not preceded by a determiner ('this kind of thing')
    for i in range(1, n - 1):
        if toks[i] in ('kind', 'sort') and toks[i + 1] == 'of' and toks[i - 1] in ('this', 'that', 'the', 'a', 'any', 'every', 'what', 'some', 'these', 'those', 'same', 'other'):
            C[i, ci['HEDGE']] = False
    # v2 precision fixes (auditor precision check on 25 hits/category, out/precision_sample_v1.tsv; decided before any motion result)
    nxt_punct = np.r_[np.array([w.strip()[-1:] in '.?!,;:' for w in raw], bool)] if n else np.zeros(0, bool)
    ORD = {'first', 'second', 'third', 'fourth', 'fifth', 'firstly', 'secondly', 'thirdly', 'finally', 'lastly'}
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else ''
        if t in ('sure', 'exactly') and (nxt_punct[i] and (prev_punct[i] or prev in ('', 'yes', 'oh'))):
            C[i, ci['AFF']] = True                                       # stand-alone 'Sure.' / 'Exactly.'
        if t == 'yes' and i + 1 < n and toks[i + 1] == 'or':
            C[i, ci['AFF']] = False                                      # 'a yes or no vote'
        if t in ORD and (prev_punct[i] or (prev == 'and' and i >= 2 and prev_punct[i - 1])):
            C[i, ci['ENUM']] = True                                      # clause-initial list marker ('Second, ...', 'And finally, ...')
        if t in ('thank', 'thanks') and i + 1 < n and toks[i + 1] == 'to' and t == 'thanks':
            C[i, ci['THANK']] = False                                    # 'thanks to X' = because of X
        if C[i, ci['NUM']] and raw[i].strip()[:1] in '.,' and i and C[i - 1, ci['NUM']]:
            C[i, ci['NUM']] = False                                      # ASR fragment of the previous number ('4' '.3')
    # questions: only the last 10 words of a sentence ending in '?' (long ASR run-on sentences otherwise flag whole paragraphs)
    q10 = np.zeros(n, bool)
    for s in np.unique(sid):
        ix = np.flatnonzero(sid == s)
        if isq[ix[-1]]: q10[ix[-10:]] = True
    C[:, ci['QUEST']] = q10
    return toks, C, sid, pos, isq


def load_words(u):
    """snapped ASR words of unit u -> dict of arrays (all words; prob kept for filtering)"""
    unit_ok(u)
    W = json.load(open(M13 / 'asr_snapped' / f'{u}.json'))['words']
    raw = [w['word'] for w in W]; toks, C, sid, pos, isq = tag_words(raw)
    on = np.array([w['start'] for w in W]); off = np.array([w['end'] for w in W]); pr = np.array([w.get('prob', 1.0) for w in W])
    q = json.load(open(M13 / 'qanno' / f'{u}.json')); assert len(q['labels']) == len(W), (u, len(q['labels']), len(W))
    QL = np.zeros((len(W), len(QCATS)), bool)
    for i, l in enumerate(q['labels']):
        if l in QCATS: QL[i, QCATS.index(l)] = True
    return dict(raw=raw, toks=toks, cats=C, qcats=QL, sid=sid, pos=pos, on=on, off=off, prob=pr)


def ceil_cache():
    z = np.load(CEIL_CACHE, allow_pickle=False); C = {k: z[k] for k in z.files}
    assert not np.any(C['sp_split'] == 9); return C
