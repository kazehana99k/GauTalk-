#!/usr/bin/env python3
"""S1 data: canonical head spans (m13_build rules) + audio-only inputs per span.

  build_ob17()        reference-speaker ob_* units -> work/s1_ob17.pkl   (all units; split decided by the caller from the unit index)
  build_tg()          macron / Cathy / Jeff (M1 canon, full length) -> work/s1_tg.pkl
Each span: dict(unit, a, b, rot[T,3] deg, tr[T,3] /interocular, env[T] log-RMS, vad[T], onset[T]).
"""
from gtlib import paths as _gtpaths
import sys, json, wave, pickle
from pathlib import Path
import numpy as np

J = Path(_gtpaths.src('J'))                                                    # data root (work/ caches written by the build_* functions)
pass
W13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
TGD = Path(_gtpaths.src('TG/data'))
FS = 25; MIN_SPAN = 500


def envelope(path):
    w = wave.open(str(path)); sr = w.getframerate(); ch = w.getnchannels()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32).reshape(-1, ch).mean(1)
    hop = sr // FS; m = len(x) // hop
    return np.log(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1)) + 1.0)


def onset_train(asr_json, n):
    o = np.zeros(n)
    for wd in json.load(open(asr_json))['words']:
        i = int(round(wd['start'] * FS))
        if 0 <= i < n: o[i] += 1
    k = np.arange(-25, 26); g = np.exp(-0.5 * (k / (0.4 * FS)) ** 2); g /= g.sum()
    return np.convolve(o, g, 'same')


def audio_inputs(wav, asr):
    e = envelope(wav)
    return e, (e > np.percentile(e, 30)).astype(float), onset_train(asr, len(e))


def spans_raw(unit, npz, wav, asr):
    from gtlib.metrics import m13_build as B
    R, t, hs, ok, sp = B.spans_from_raw(npz)
    e, v, o = audio_inputs(wav, asr); out = []
    for a, b in sp:
        b = min(b, len(e))
        if b - a < MIN_SPAN: continue
        rot, tr = B.canon_span(R[a:b], t[a:b], hs)
        out.append(dict(unit=unit, a=a, b=b, rot=rot.astype(np.float32), tr=tr.astype(np.float32),
                        env=e[a:b], vad=v[a:b], onset=o[a:b]))
    return out


def build_ob17():
    S = []
    for f in sorted((W13 / 'npz').glob('ob_*.npz')):
        u = f.stem; S += spans_raw(u, f, W13 / 'wav' / f'{u}.wav', W13 / 'asr_snapped' / f'{u}.json')
        print(u, len(S), flush=True)
    pickle.dump(S, open(J / 'work/s1_ob17.pkl', 'wb'))
    print('ob17 spans', len(S), 'frames', sum(s['b'] - s['a'] for s in S))


def build_tg():
    pass; from gtlib.metrics import m3_common as C
    S = []
    for u in ['macron', 'hdtf_CathyMcMorrisRodgers1', 'hdtf_JeffFlake']:
        p = C.M.load_person(u); e, v, o = audio_inputs(TGD / u / 'aud.wav', W13 / 'asr_snapped' / f'{u}.json')
        T = min(len(e), p['T'])
        S.append(dict(unit=u, a=0, b=T, rot=p['rot'][:T].astype(np.float32), tr=p['tr'][:T].astype(np.float32),
                      env=e[:T], vad=v[:T], onset=o[:T]))
        print(u, T, flush=True)
    pickle.dump(S, open(J / 'work/s1_tg.pkl', 'wb'))


if __name__ == '__main__':
    (J / 'work').mkdir(exist_ok=True)
    {'ob17': build_ob17, 'tg': build_tg}[sys.argv[1]]()
