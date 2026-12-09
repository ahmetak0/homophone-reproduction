"""Time-normalized Mel spectrogram (Tseng & Baayen, Interspeech 2026, Sec. 2.2).

Paper settings:
  * window w = 10 ms (160 samples @ 16 kHz), Hann window
  * hop (step size) = floor((N - w) / (T - 1)), T = 50 time steps
  * pre-emphasis coefficient 0.97
  * 21 Mel-frequency bands
  * computed with librosa
"""
import numpy as np
import librosa

SR = 16000
WIN = 160          # 10 ms
T_STEPS = 50
N_MELS = 21
PREEMPH = 0.97


def step_size(n_samples: int, win: int = WIN, t: int = T_STEPS) -> int:
    """Paper equation: step = floor((N - w) / (T - 1))."""
    return int(np.floor((n_samples - win) / (t - 1)))


def time_normalized_mel(y: np.ndarray, sr: int = SR, t: int = T_STEPS,
                        n_mels: int = N_MELS, win: int = WIN,
                        return_hop: bool = False):
    """Return an (n_mels x t) log-Mel spectrogram with exactly t frames."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < win + t - 1:                       # too short: pad (rare)
        y = np.pad(y, (0, win + t - 1 - len(y)))
    y = librosa.effects.preemphasis(y, coef=PREEMPH)
    hop = max(1, step_size(len(y), win, t))
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=win, win_length=win, hop_length=hop,
        window="hann", center=False, n_mels=n_mels, power=2.0)
    S = S[:, :t]                                    # floor() can give >= t frames
    S_db = librosa.power_to_db(S, ref=1.0, top_db=None)
    return (S_db, hop) if return_hop else S_db
