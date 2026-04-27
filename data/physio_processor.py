import torch
import numpy as np

class PhysioProcessor:
    def __init__(self, target_len=3000): # e.g., 30s at 100Hz
        self.target_len = target_len

    def process_physio(self, hr_signal: np.ndarray, spo2_signal: np.ndarray) -> torch.Tensor:
        """
        Takes raw HR and SpO2 signals for a given 30-second macro-window,
        normalizes them, and returns a combined tensor.
        
        hr_signal: (time_steps,)
        spo2_signal: (time_steps,)
        """
        # 1. Pad or truncate to target_len
        hr_signal = self._pad_or_truncate(hr_signal, self.target_len)
        spo2_signal = self._pad_or_truncate(spo2_signal, self.target_len)
        
        # 2. Normalize signals (Z-score normalization as a standard practice)
        hr_signal = (hr_signal - np.mean(hr_signal)) / (np.std(hr_signal) + 1e-8)
        spo2_signal = (spo2_signal - np.mean(spo2_signal)) / (np.std(spo2_signal) + 1e-8)
        
        # 3. Combine into a (channels, time) tensor
        combined = np.stack([hr_signal, spo2_signal], axis=0)
        
        return torch.tensor(combined, dtype=torch.float32)

    def _pad_or_truncate(self, signal: np.ndarray, length: int) -> np.ndarray:
        if len(signal) > length:
            return signal[:length]
        elif len(signal) < length:
            return np.pad(signal, (0, length - len(signal)), mode='constant')
        return signal
