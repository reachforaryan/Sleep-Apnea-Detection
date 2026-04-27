import torchaudio
import torchaudio.transforms as T
import torch

class AudioProcessor:
    def __init__(self, sample_rate=16000, n_mels=128, window_ms=25, hop_ms=10):
        self.target_sr = sample_rate
        
        win_length = int(sample_rate * window_ms / 1000.0)
        hop_length = int(sample_rate * hop_ms / 1000.0)
        n_fft = 1024
        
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
        if original_sr != self.target_sr:
            resampler = T.Resample(orig_freq=original_sr, new_freq=self.target_sr)
            waveform = resampler(waveform)
            
        mel_spec = self.mel_spectrogram(waveform)
        
        log_mel_spec = self.amplitude_to_db(mel_spec)
        
        log_mel_spec = log_mel_spec.squeeze(0).transpose(0, 1)
        
        target_len = 1024
        frames = log_mel_spec.shape[0]
        
        if frames > target_len:
            log_mel_spec = log_mel_spec[:target_len, :]
        elif frames < target_len:
            pad_amount = target_len - frames
            log_mel_spec = torch.nn.functional.pad(log_mel_spec, (0, 0, 0, pad_amount))
        
        return log_mel_spec
