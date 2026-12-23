"""
Lightweight, zero-dependency Acoustic Prosody Speech Emotion Recognition (SER).
Runs purely on NumPy in <5ms per utterance on CPU without external model downloads.
"""

import time
from typing import Dict

import numpy as np


class AcousticProsodySER:
    """
    Estimates speaker emotion from 16 kHz 16-bit mono PCM audio using
    time-domain and pitch-contour prosodic features.
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * 0.020)  # 20ms frames (320 samples)
        self.min_lag = int(sample_rate / 350.0)     # Max F0: 350 Hz
        self.max_lag = int(sample_rate / 75.0)      # Min F0: 75 Hz

    def analyze(self, pcm_bytes: bytes) -> Dict[str, object]:
        """
        Analyzes raw 16-bit signed little-endian mono PCM audio bytes.

        Returns:
            Dictionary with 'emotion', 'confidence', 'latency_ms', and 'features'.
        """
        t0 = time.perf_counter()

        if not pcm_bytes or len(pcm_bytes) < self.frame_size * 2 * 5:
            return self._default_result(t0)

        # Ensure even byte length for int16 view
        usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
        samples = np.frombuffer(pcm_bytes[:usable_bytes], dtype=np.int16).astype(np.float32) / 32768.0

        # Frame audio into non-overlapping 20ms windows
        num_frames = len(samples) // self.frame_size
        if num_frames < 5:
            return self._default_result(t0)

        frames = samples[: num_frames * self.frame_size].reshape(num_frames, self.frame_size)

        # 1. Frame RMS Energy & Voice Activity Filtering
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        peak_rms = float(np.max(frame_rms))
        if peak_rms < 0.012:
            return self._default_result(t0)

        active_mask = frame_rms >= max(0.012, peak_rms * 0.22)
        active_frames = frames[active_mask]
        active_rms = frame_rms[active_mask]

        if len(active_frames) < 4:
            return self._default_result(t0)

        mean_rms = float(np.mean(active_rms))
        rms_std = float(np.std(active_rms))

        # 2. Zero-Crossing Rate (spectral sharpness / vocal tension)
        signs = np.sign(active_frames)
        zcr_per_frame = np.mean(np.abs(np.diff(signs, axis=1)) > 0, axis=1)
        mean_zcr = float(np.mean(zcr_per_frame))

        # 3. Pitch (F0) Estimation via Normalized Autocorrelation on Voiced Frames
        f0_values = []
        step = max(1, len(active_frames) // 40)
        for frame in active_frames[::step]:
            centered = frame - np.mean(frame)
            energy = float(np.dot(centered, centered))
            if energy < 1e-4:
                continue
            corr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
            if self.max_lag >= len(corr):
                continue
            search_window = corr[self.min_lag : self.max_lag]
            best_idx = int(np.argmax(search_window))
            peak_corr = float(search_window[best_idx]) / energy
            if peak_corr >= 0.45:
                lag = self.min_lag + best_idx
                f0_values.append(self.sample_rate / lag)

        if len(f0_values) >= 2:
            mean_f0 = float(np.mean(f0_values))
            std_f0 = float(np.std(f0_values))
        else:
            mean_f0 = 150.0
            std_f0 = 15.0

        # 4. Syllable / Amplitude Envelope Modulation Rate (speaking tempo proxy)
        active_duration_sec = max(0.2, len(active_frames) * 0.020)
        above_mean = active_rms > (mean_rms * 1.15)
        syllable_onsets = int(np.sum(np.diff(above_mean.astype(np.int8)) == 1))
        syllable_rate = syllable_onsets / active_duration_sec

        # 5. Prosodic Heuristic Classification (calibrated for AGC-normalized 16kHz speech)
        emotion, confidence = self._classify_prosody(
            mean_rms=mean_rms,
            rms_std=rms_std,
            mean_zcr=mean_zcr,
            mean_f0=mean_f0,
            std_f0=std_f0,
            syllable_rate=syllable_rate,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "emotion": emotion,
            "confidence": round(confidence, 2),
            "latency_ms": latency_ms,
            "features": {
                "mean_rms": round(mean_rms, 4),
                "rms_std": round(rms_std, 4),
                "mean_zcr": round(mean_zcr, 4),
                "mean_f0_hz": round(mean_f0, 1),
                "std_f0_hz": round(std_f0, 1),
                "syllable_rate": round(syllable_rate, 2),
            },
        }

    def _classify_prosody(
        self,
        mean_rms: float,
        rms_std: float,
        mean_zcr: float,
        mean_f0: float,
        std_f0: float,
        syllable_rate: float,
    ) -> tuple[str, float]:
        """Maps prosodic feature combinations to discrete emotion states."""
        # 1. Sudden high pitch spike + wide dynamic burst -> Surprised
        if mean_f0 >= 210.0 and rms_std >= 0.048:
            conf = min(0.90, 0.58 + (mean_f0 - 210.0) * 0.004)
            return "Surprised", conf

        # 2. Melodic pitch variation + energetic delivery -> Happy
        # Checked before Angry so expressive/animated speech is not misread as anger
        if std_f0 >= 24.0 and mean_rms >= 0.060 and mean_zcr < 0.22:
            conf = min(0.92, 0.60 + (std_f0 - 24.0) * 0.008)
            return "Happy", conf

        # 3. Very high intensity + harsh spectral tension + rapid forceful cadence -> Angry
        if mean_rms >= 0.145 and mean_zcr >= 0.17 and syllable_rate >= 4.0:
            conf = min(0.92, 0.60 + (mean_rms - 0.145) * 2.5)
            return "Angry", conf

        # 4. Low vocal energy + flat pitch contour + slower cadence -> Sad
        if mean_rms <= 0.048 and std_f0 <= 18.0 and syllable_rate <= 3.2:
            conf = min(0.88, 0.58 + (0.048 - mean_rms) * 6.0)
            return "Sad", conf

        return "Neutral", 0.78

    def _default_result(self, start_time: float) -> Dict[str, object]:
        return {
            "emotion": "Neutral",
            "confidence": 0.50,
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "features": {},
        }