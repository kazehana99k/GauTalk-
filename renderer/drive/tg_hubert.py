#!/usr/bin/env python3
"""HuBERT audio features in the layout TalkingGaussian reads with `--audio_extractor hubert --audio <file>`: [N, 2, 1024] at 25 fps
(HuBERT-large hidden states at 50 Hz, two per video frame), computed the same way as TalkingGaussian's data_utils/hubert.py
but usable on CPU and as a function.

Note: these features are NOT the HuBERT cache used by GauTalk++ for motion generation; TalkingGaussian needs its own.

Example:
  python tg_hubert.py --wav speech.wav --out speech_hu.npy            # whole file
  python tg_hubert.py --wav speech.wav --out seg_hu.npy --start 12.0 --dur 8.0 --context 5
"""
import argparse
import sys

import numpy as np

MODEL = 'facebook/hubert-large-ls960-ft'


def hubert_tg(speech_16k, model_name=MODEL, device='cpu'):
    """speech_16k: 1-D float array at 16 kHz -> [T // 2, 2, 1024] float32 (T = number of 50 Hz HuBERT steps)"""
    import os
    # With TensorFlow installed (the DeepSpeech extractor needs it), transformers imports it into this process; that switches
    # OpenMP to dynamic thread counts, and oneDNN's CPU convolution then gave wrong HuBERT features under load in our tests.
    # Keep TensorFlow out (USE_TF=0) and run the forward pass without oneDNN (below); either one alone avoided the problem.
    os.environ.setdefault('USE_TF', '0')
    import torch
    from transformers import HubertModel, Wav2Vec2Processor
    proc = Wav2Vec2Processor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name).to(device).eval()
    speech = np.asarray(speech_16k)
    if speech.ndim == 2:
        speech = speech[:, 0]
    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):    # CPU: plain convolution instead of oneDNN (see above)
        iv = proc(speech, return_tensors='pt', sampling_rate=16000).input_values.to(device)
        kernel, stride = 400, 320
        clip = stride * 1000
        n_iter = iv.shape[1] // clip
        expected = (iv.shape[1] - (kernel - stride)) // stride
        res = []
        for i in range(n_iter):
            s = clip * i
            res.append(model(iv[:, s:s + clip - stride + kernel]).last_hidden_state[0])
        rest = iv[:, clip * n_iter:] if n_iter > 0 else iv
        if rest.shape[1] >= kernel:
            res.append(model(rest).last_hidden_state[0])
        h = torch.cat(res, 0).cpu()
        assert abs(h.shape[0] - expected) <= 1, (h.shape, expected)
        h = torch.nn.functional.pad(h, (0, 0, 0, expected - h.shape[0])) if h.shape[0] < expected else h[:expected]
        h = h[:h.shape[0] - h.shape[0] % 2].reshape(-1, 2, 1024)
    return h.numpy().astype(np.float32)


def load_16k(path, start=0.0, dur=None):
    """mono 16 kHz samples of [start, start + dur) seconds of an audio file (any format librosa / ffmpeg can read)"""
    import librosa
    x, _ = librosa.load(path, sr=16000, mono=True, offset=float(start), duration=None if dur is None else float(dur))
    return x


def segment_features(path, start, n_frames, context=5.0, model_name=MODEL, device='cpu', fps=25.0):
    """features for n_frames video frames starting at `start` seconds, computed with up to `context` seconds of audio on both
    sides (trimmed afterwards) so that the segment edges see the same receptive field as the middle"""
    import librosa
    try:
        total = librosa.get_duration(path=path)
    except TypeError:                                                # librosa < 0.10
        total = librosa.get_duration(filename=path)
    c0 = min(float(context), float(start))
    cf0 = int(round(c0 * fps)); c0 = cf0 / fps
    dur = n_frames / fps + 2 * context
    if total is not None:
        dur = min(dur, total - (start - c0))
    h = hubert_tg(load_16k(path, start - c0, dur), model_name, device)
    h = h[cf0:cf0 + n_frames]
    if len(h) < n_frames:                                            # end of file: hold the last frame
        h = np.concatenate([h, np.repeat(h[-1:], n_frames - len(h), 0)], 0)
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wav', required=True, help='input audio')
    ap.add_argument('--out', required=True, help='output .npy [N, 2, 1024]')
    ap.add_argument('--start', type=float, default=0.0, help='segment start in seconds (default 0)')
    ap.add_argument('--dur', type=float, default=0.0, help='segment length in seconds (default 0 = to the end of the file)')
    ap.add_argument('--context', type=float, default=5.0, help='audio context in seconds added on both sides of a segment (default 5)')
    ap.add_argument('--model', default=MODEL, help=f'HuBERT model name or local directory (default {MODEL})')
    ap.add_argument('--device', default='cpu', help='torch device (default cpu)')
    A = ap.parse_args()
    if A.dur > 0:
        h = segment_features(A.wav, A.start, int(round(A.dur * 25)), A.context, A.model, A.device)
    else:
        h = hubert_tg(load_16k(A.wav, A.start), A.model, A.device)
    np.save(A.out, h)
    print('saved', A.out, h.shape)


if __name__ == '__main__':
    sys.exit(main())
