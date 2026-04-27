import torchaudio
import torchaudio.transforms as T
import torch

class AudioProcessor:
    def __init__(self, sample_rate=16000, n_mels=128, window_ms=25, hop_ms=10):
        self.target_sr = sample_rate
        
        # Calculate parameters for mel spectrogram
        win_length = int(sample_rate * window_ms / 1000.0)
        hop_length = int(sample_rate * hop_ms / 1000.0)
        n_fft = 1024 # Increased to avoid empty mel filterbanks warning
        
        # Initialize the mel spectrogram transformer
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.target_sr,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            window_fn=torch.hamming_window
        )
        
        self.amplitude_to_db = T.AmplitudeToDB()

    def process_audio(self, waveform: torch.Tensor, original_sr: int) -> torch.Tensor:
        """
        waveform: (channels, time)
        original_sr: original sample rate of the audio
        """
        # 1. Resample to 16,000 Hz if necessary
        if original_sr != self.target_sr:
            resampler = T.Resample(orig_freq=original_sr, new_freq=self.target_sr)
            waveform = resampler(waveform)
            
        # 2. Compute Mel Spectrogram
        mel_spec = self.mel_spectrogram(waveform)
        
        # 3. Convert to Log-Mel Spectrogram
        log_mel_spec = self.amplitude_to_db(mel_spec)
        
        # Ensure correct shape for AST: typically AST expects (batch, max_len, num_mels)
        # Assuming waveform was (1, time), log_mel_spec is (1, n_mels, frames)
        # We need to return (frames, n_mels) for a single sample
        log_mel_spec = log_mel_spec.squeeze(0).transpose(0, 1) # (frames, n_mels)
        
        # AST expects exactly 1024 frames (10.24 seconds) for the audioset checkpoint
        target_len = 1024
        frames = log_mel_spec.shape[0]
        
        if frames > target_len:
            log_mel_spec = log_mel_spec[:target_len, :]
        elif frames < target_len:
            pad_amount = target_len - frames
            # Pad on the time dimension (dim=0)
            log_mel_spec = torch.nn.functional.pad(log_mel_spec, (0, 0, 0, pad_amount))
        
        return log_mel_spec
