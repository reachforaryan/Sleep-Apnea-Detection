import os
import glob
import torch
from torch.utils.data import Dataset

class UCDDataset(Dataset):
    def __init__(self, processed_dir, lifestyle_loader, target_subject=None, is_training=True):
        """
        Loads pre-processed .pt files containing aligned audio and physio tensors.
        
        processed_dir: directory containing *_processed.pt files
        lifestyle_loader: instance of LifestyleLoader
        target_subject: used for LOSO validation. 
                        If is_training=True, exclude target_subject.
                        If is_training=False, load ONLY target_subject.
        """
        self.lifestyle_loader = lifestyle_loader
        self.data = []
        
        pt_files = glob.glob(os.path.join(processed_dir, "*_processed.pt"))
        
        for pt_file in pt_files:
            subject_id = os.path.basename(pt_file).replace('_processed.pt', '')
            
            # Leave-One-Subject-Out logic
            if target_subject is not None:
                if is_training and subject_id == target_subject:
                    continue # Skip target subject for training
                if not is_training and subject_id != target_subject:
                    continue # Load ONLY target subject for validation
                    
            # Load the subject's tensors
            subject_data = torch.load(pt_file)
            self.data.extend(subject_data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        subject_id = sample['subject_id']
        label = sample['label']
        
        audio_spec = sample['audio']
        physio_tensor = sample['physio']
        
        # Get lifestyle features from the loaded CSV
        lifestyle_features = self.lifestyle_loader.get_features(subject_id)
        lifestyle_tensor = torch.tensor(lifestyle_features, dtype=torch.float32)
        
        return audio_spec, physio_tensor, lifestyle_tensor, torch.tensor(label, dtype=torch.long)
