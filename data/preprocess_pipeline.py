import os
import glob
import torch
import numpy as np
import mne
from datetime import datetime, timedelta

# Local imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.audio_processor import AudioProcessor
from data.physio_processor import PhysioProcessor

class PreprocessPipeline:
    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.audio_proc = AudioProcessor()
        self.physio_proc = PhysioProcessor()
        
    def parse_events(self, txt_file):
        """Parse _respevt.txt to get event times and durations."""
        events = []
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            
        # Skip header lines (usually first 3)
        for line in lines[3:]:
            parts = line.split()
            if len(parts) >= 3:
                time_str = parts[0]
                event_type = parts[1]
                
                # Depending on formatting, duration might be shifted
                try:
                    duration = int(parts[2]) if parts[2].isdigit() else int(parts[3])
                except (ValueError, IndexError):
                    continue
                    
                if 'HYP' in event_type or 'APNEA' in event_type:
                    # Convert time to seconds from start
                    t_obj = datetime.strptime(time_str, '%H:%M:%S')
                    sec = t_obj.hour * 3600 + t_obj.minute * 60 + t_obj.second
                    events.append({'time_sec': sec, 'duration': duration, 'type': event_type})
        return events

    def get_negative_segments(self, positive_events, total_duration_sec, num_samples):
        """Randomly sample negative timestamps that don't overlap with positive events."""
        negatives = []
        safe_margin = 40 # 30s macro window + buffer
        
        # Avoid times within positive events
        invalid_ranges = [(e['time_sec'] - safe_margin, e['time_sec'] + e['duration'] + safe_margin) for e in positive_events]
        
        attempts = 0
        while len(negatives) < num_samples and attempts < num_samples * 10:
            attempts += 1
            rand_sec = np.random.uniform(safe_margin, total_duration_sec - safe_margin)
            
            is_valid = True
            for start, end in invalid_ranges:
                if start <= rand_sec <= end:
                    is_valid = False
                    break
            
            if is_valid:
                negatives.append({'time_sec': rand_sec, 'duration': 5, 'type': 'NORMAL'})
                invalid_ranges.append((rand_sec - safe_margin, rand_sec + safe_margin))
                
        return negatives

    def process_subject(self, subject_id):
        print(f"Processing {subject_id}...")
        rec_file = os.path.join(self.data_dir, f"{subject_id}.rec")
        txt_file = os.path.join(self.data_dir, f"{subject_id}_respevt.txt")
        
        if not os.path.exists(rec_file) or not os.path.exists(txt_file):
            print(f"Missing files for {subject_id}")
            return
            
        # 1. Parse annotations
        pos_events = self.parse_events(txt_file)
        
        # 2. Read EDF data
        # mne rejects .rec extensions strictly in newer versions, so we symlink to .edf
        temp_edf_symlink = rec_file + ".edf"
        if not os.path.exists(temp_edf_symlink):
            os.symlink(rec_file, temp_edf_symlink)
            
        # preload=True is recommended for EDFs with mixed sampling frequencies
        raw = mne.io.read_raw_edf(temp_edf_symlink, preload=True, verbose=False)
        total_time = raw.times[-1]
        
        # 3. Get Negative segments to balance classes
        neg_events = self.get_negative_segments(pos_events, total_time, len(pos_events))
        
        all_events = [(e, 1) for e in pos_events] + [(e, 0) for e in neg_events]
        
        # Try to identify channels based on standard UCD naming
        ch_names = raw.ch_names
        # Account for typos in the dataset like 'Soud' instead of 'Sound'
        sound_ch = next((ch for ch in ch_names if 'Sound' in ch or 'Mic' in ch or 'Soud' in ch), None)
        spo2_ch = next((ch for ch in ch_names if 'SpO2' in ch or 'SaO2' in ch), None)
        hr_ch = next((ch for ch in ch_names if 'Pulse' in ch or 'HR' in ch), None)
        
        if not sound_ch or not spo2_ch or not hr_ch:
            print(f"Missing required channels in {subject_id}. Available: {ch_names}")
            return
            
        print(f"[{subject_id}] Extracting {len(all_events)} segments (Sound: {sound_ch}, SpO2: {spo2_ch})...")
        
        subject_data = []
        for event, label in all_events:
            center_sec = event['time_sec']
            
            # Skip events too close to the very end of the recording
            if center_sec + 15 >= total_time or center_sec - 15 <= 0:
                continue
            
            # --- Audio Extraction (5 seconds centered on event) ---
            audio_start = center_sec - 2.5
            audio_tmax = min(audio_start + 5, total_time)
            # Use inst.pick(...) instead of pick_channels(...)
            audio_data, audio_times = raw.copy().crop(tmin=audio_start, tmax=audio_tmax).pick([sound_ch])[:]
            audio_sr = raw.info['sfreq']
            
            # Convert to log-Mel spec (returns: 1024, 128)
            # Ensure float32 to avoid torchaudio resampler Double/Float mismatch
            audio_spec = self.audio_proc.process_audio(torch.tensor(audio_data, dtype=torch.float32), int(audio_sr))
            
            # --- Physio Extraction (30 seconds centered on event) ---
            phys_start = center_sec - 15
            phys_tmax = min(phys_start + 30, total_time)
            phys_data, _ = raw.copy().crop(tmin=phys_start, tmax=phys_tmax).pick([hr_ch, spo2_ch])[:]
            
            # Ensure order: HR, SpO2
            hr_idx = 0 if raw.ch_names.index(hr_ch) < raw.ch_names.index(spo2_ch) else 1
            spo2_idx = 1 - hr_idx
            
            hr_signal = phys_data[hr_idx]
            spo2_signal = phys_data[spo2_idx]
            
            # Process to (2, 3000)
            physio_tensor = self.physio_proc.process_physio(hr_signal, spo2_signal)
            
            # Save dict
            subject_data.append({
                'subject_id': subject_id,
                'label': label,
                'audio': audio_spec,
                'physio': physio_tensor
            })
            
        # Save to disk
        out_file = os.path.join(self.output_dir, f"{subject_id}_processed.pt")
        torch.save(subject_data, out_file)
        print(f"Saved {out_file}")

    def run(self):
        # Find all subject IDs
        rec_files = glob.glob(os.path.join(self.data_dir, "*.rec"))
        subjects = [os.path.basename(f).replace('.rec', '') for f in rec_files]
        
        for subj in subjects:
            self.process_subject(subj)

if __name__ == "__main__":
    data_directory = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "ucd-sleep-apnea-db")
    output_directory = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "processed")
    
    pipeline = PreprocessPipeline(data_directory, output_directory)
    pipeline.run()
