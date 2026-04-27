import os
import glob
import torch
from torch.utils.data import Dataset

class UCDDataset(Dataset):
    def __init__(self, processed_dir, lifestyle_loader, target_subject=None, is_training=True):
        self.lifestyle_loader = lifestyle_loader
        self.data = []
        
        pt_files = glob.glob(os.path.join(processed_dir, "*_processed.pt"))
        
        for pt_file in pt_files:
            subject_id = os.path.basename(pt_file).replace('_processed.pt', '')
            
            if target_subject is not None:
                if is_training and subject_id == target_subject:
                    continue
                if not is_training and subject_id != target_subject:
                    continue
                    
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
        
        lifestyle_features = self.lifestyle_loader.get_features(subject_id)
        lifestyle_tensor = torch.tensor(lifestyle_features, dtype=torch.float32)
        
        return audio_spec, physio_tensor, lifestyle_tensor, torch.tensor(label, dtype=torch.long)
