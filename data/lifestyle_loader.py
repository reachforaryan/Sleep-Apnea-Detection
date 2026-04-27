import os
import pandas as pd
import numpy as np

class LifestyleLoader:
    def __init__(self, filepath: str):
        self.filepath = filepath
        if filepath.endswith('.csv'):
            self.df = pd.read_csv(filepath)
        elif filepath.endswith('.xls') or filepath.endswith('.xlsx'):
            self.df = pd.read_excel(filepath)
        else:
            raise ValueError("Unsupported file format.")
            
        self._prepare_data()

    def _prepare_data(self):
        # Select numeric columns for lifestyle modulation
        # such as Age, BMI, etc.
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Keep common features if they exist
        target_cols = ['Age', 'BMI']
        self.features = [c for c in target_cols if c in self.numeric_cols]
        
        if not self.features:
            self.features = self.numeric_cols[:3] # Fallback to first few numeric cols
            
        # Normalize features
        for col in self.features:
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            mean = self.df[col].mean()
            std = self.df[col].std()
            self.df[col] = (self.df[col] - mean) / (std + 1e-8)

    def get_features(self, subject_id=None):
        if subject_id is not None and 'Study Number' in self.df.columns:
            # Try to match subject
            row = self.df[self.df['Study Number'].astype(str).str.contains(str(subject_id), na=False, case=False)]
            if not row.empty:
                return row[self.features].values[0].tolist()
                
        # Fallback: random sample if unmapped standalone dataset
        row = self.df.sample(1)
        return row[self.features].values[0].tolist()
