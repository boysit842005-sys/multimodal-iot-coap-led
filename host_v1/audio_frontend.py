"""Streaming PCM16 filter. Energy activity is NOT a speech classifier."""
import math
import numpy as np
from scipy.signal import butter, sosfilt

class AudioFrontend:
    def __init__(self, rate=16000, enabled=True, calibration_s=1.5, activity_floor=0.003, activity_noise_ratio=2.0):
        if rate < 10000:
            raise ValueError('Use sample rate >= 10000 Hz')
        if not math.isfinite(activity_floor) or not 0 < activity_floor <= 1:
            raise ValueError('activity_floor must be finite and in (0, 1]')
        if not math.isfinite(activity_noise_ratio) or activity_noise_ratio <= 1:
            raise ValueError('activity_noise_ratio must be finite and > 1')
        self.activity_floor = float(activity_floor)
        self.activity_noise_ratio = float(activity_noise_ratio)
        self.rate, self.enabled = rate, enabled
        self.sos = butter(3, [100, 4000], btype='bandpass', fs=rate, output='sos')
        self.zi = np.zeros((len(self.sos), 2))
        self.target = int(rate * calibration_s)
        self.samples = 0
        self.levels = []
        self.noise = 0.002
        self.gain = 1.0

    def process(self, data):
        x = np.frombuffer(data, dtype='<i2').astype(np.float64) / 32768.0
        if not len(x):
            return data, dict(calibrating=False, active=False, snr_db=0., sqi=0.)
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        rms = float(np.sqrt(np.mean(y*y) + 1e-12))
        if self.samples < self.target:
            self.samples += len(x)
            self.levels.append(rms)
            self.noise = max(0.0001, float(np.median(self.levels)))
            return bytes(len(data)), dict(calibrating=True, active=False, snr_db=0., sqi=0.)
        snr = 20 * math.log10(max(rms, 1e-8) / self.noise)
        activity_threshold = max(self.activity_floor, self.activity_noise_ratio*self.noise)
        active = rms > activity_threshold
        if not active:
            self.noise = max(0.0001, 0.995*self.noise + 0.005*rms)
        target_gain = 1.0 if active else 0.15
        # Interpolate gain across a block to avoid hard gate edges.
        end_gain = 0.3*self.gain + 0.7*target_gain
        gains = np.linspace(self.gain, end_gain, len(y))
        self.gain = end_gain
        output = y*gains if self.enabled else x
        clipping = float(np.mean(np.abs(x) >= 0.98))
        quality = min(1., max(0., (snr-3.)/15.)) * max(0., 1.-20*clipping)
        pcm = (np.clip(output, -1., 32767/32768)*32768).astype('<i2').tobytes()
        return pcm, dict(calibrating=False, active=active, snr_db=snr, sqi=quality,
                         rms=rms, noise_rms=self.noise, activity_threshold=activity_threshold)
