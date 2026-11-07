"""Mixagem da fala dublada sobre o M&E (etapa 11): a parte de sinal, sem GPU.

Lições da dublagem profissional (2026-11-07, Netflix Mixing Style Guide for Dubbed Content): a fala
dublada fica embutida no M&E com som natural, sem soar como voice-over colado por cima, e as
respirações e esforços da produção original são mantidos. Aqui:

- `eq_curve`/`apply_eq`: iguala o timbre do microfone da voz sintetizada ao da voz original do
  mesmo locutor (espectro médio de longo prazo; o nível é tratado à parte);
- `is_phone`/`phone_filter`: fala original com cara de telefone (quase sem graves nem agudos)
  recebe o mesmo filtro na dublagem;
- `nonverbal_spans`: trechos do stem de voz original com som e sem palavra transcrita (risada,
  suspiro, respiração), para voltarem ao mix.

Todos os limiares são não calibrados.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import signal

PHONE_BAND_HZ = (300.0, 3400.0)
# Voz no ambiente: 45–70% da energia abaixo de 300 Hz; telefone no vídeo da dívida: 3–18%.
# Fala curta engana a medida (0,5 s de "Call your dad." no ambiente deu 16%), daí o piso de 0,4 s
# e o teto baixo de agudos. Não calibrado: a detecção certa é por locutor, depois da diarização.
PHONE_MAX_LOW_SHARE = 0.20
PHONE_MAX_HIGH_SHARE = 0.05
PHONE_MIN_S = 0.4
N_FFT = 2048


def band_shares(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Fração da energia abaixo e acima da banda de telefone."""
    f, _, z = signal.stft(x, fs=sr, nperseg=N_FFT)
    power = (np.abs(z) ** 2).mean(axis=1) + 1e-12
    total = power.sum()
    return (float(power[f < PHONE_BAND_HZ[0]].sum() / total),
            float(power[f > PHONE_BAND_HZ[1]].sum() / total))


def is_phone(x: np.ndarray, sr: int) -> bool:
    """A fala original soa como telefone: pouca energia fora da banda 300–3400 Hz."""
    if len(x) < PHONE_MIN_S * sr:
        return False
    low, high = band_shares(x, sr)
    return low < PHONE_MAX_LOW_SHARE and high < PHONE_MAX_HIGH_SHARE


def phone_filter(x: np.ndarray, sr: int) -> np.ndarray:
    """Passa-banda de telefone com uma saturação leve, no mesmo nível RMS da entrada."""
    sos = signal.butter(4, PHONE_BAND_HZ, btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x)
    y = np.tanh(2.0 * y / (np.max(np.abs(y)) + 1e-9)) * np.max(np.abs(y))
    rms_in, rms_out = np.sqrt(np.mean(x ** 2)), np.sqrt(np.mean(y ** 2))
    return (y * (rms_in / (rms_out + 1e-12))).astype(np.float32)


def average_spectrum_db(x: np.ndarray, sr: int, gate_db: float = 30.0) -> np.ndarray:
    """Espectro médio (dB por bin) dos quadros com som, até `gate_db` abaixo do mais forte."""
    _, _, z = signal.stft(x, fs=sr, nperseg=N_FFT)
    power = np.abs(z) ** 2
    frame_db = 10 * np.log10(power.sum(axis=0) + 1e-12)
    keep = frame_db > frame_db.max() - gate_db
    return 10 * np.log10(power[:, keep].mean(axis=1) + 1e-12)


def eq_curve(source_db: np.ndarray, target_db: np.ndarray, sr: int, max_db: float = 12.0,
             smooth_hz: float = 300.0) -> np.ndarray:
    """Ganho por bin (dB) que leva o espectro da fonte ao do alvo, suavizado e sem mudar o nível.

    O ganho médio é removido (o nível de cada fala é igualado à parte) e limitado a ±`max_db`.
    """
    diff = target_db - source_db
    width = max(1, int(smooth_hz / (sr / N_FFT)))
    smooth = np.convolve(diff, np.ones(width) / width, mode="same")
    return np.clip(smooth - smooth.mean(), -max_db, max_db)


def apply_eq(x: np.ndarray, sr: int, gain_db: np.ndarray) -> np.ndarray:
    """Aplica um ganho por bin de STFT e reconstrói o sinal com o mesmo comprimento."""
    _, _, z = signal.stft(x, fs=sr, nperseg=N_FFT)
    _, y = signal.istft(z * (10 ** (gain_db / 20))[:, None], fs=sr, nperseg=N_FFT)
    return y[: len(x)].astype(np.float32) if len(y) >= len(x) else np.pad(
        y, (0, len(x) - len(y))).astype(np.float32)


def nonverbal_spans(vocal: np.ndarray, sr: int, words: Sequence[tuple[float, float]],
                    min_s: float = 0.15, max_s: float = 2.0, gate_db: float = 25.0,
                    pad_s: float = 0.1, hop_s: float = 0.01) -> list[tuple[float, float]]:
    """Trechos com som no stem de voz original longe de qualquer palavra transcrita.

    Som: quadro até `gate_db` abaixo do percentil 95 da energia. Longe: a mais de `pad_s` de
    qualquer palavra. Ficam os trechos de `min_s` a `max_s` (risada, suspiro, respiração).
    """
    hop = max(1, int(hop_s * sr))
    n = len(vocal) // hop
    frames = vocal[: n * hop].reshape(n, hop)
    db = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    loud = db > np.percentile(db, 95) - gate_db
    for a, b in words:
        loud[max(0, int((a - pad_s) / hop_s)):int((b + pad_s) / hop_s) + 1] = False
    spans, start = [], None
    for i, on in enumerate(np.append(loud, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            a, b = start * hop_s, i * hop_s
            if min_s <= b - a <= max_s:
                spans.append((round(a, 3), round(b, 3)))
            start = None
    return spans


def fade(x: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    """Rampa de entrada e saída para colar um trecho sem estalo."""
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n == 0:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = x.astype(np.float32).copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y
