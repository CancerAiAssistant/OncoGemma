"""
Custom PyTorch Dataset for OncoGemma
------------------------------------
Handles dynamic loading of multi-modal data (Pathology + MRI + Text).
During training, it actively fuses the Teacher's (Gemini) 'ideal_treatment_plan'
into the text prompt for Knowledge Distillation.
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import re

class OncoGemmaDataset(Dataset):
    def __init__(self, csv_path, root_dir=None, mri_transform=None, path_transform=None, is_train=True):
        if root_dir and not os.path.exists(csv_path):
            csv_path = os.path.join(root_dir, csv_path)
            
        if not os.path.exists(csv_path):
             raise FileNotFoundError(f"❌ Critical Error: CSV Not Found at: {csv_path}")

        self.raw_df = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.is_train = is_train 
        
        # Patient-centric grouping
        self.patient_ids = self.raw_df['Patient_ID'].unique()
        self.grouped_data = self.raw_df.groupby('Patient_ID')

        self.neutral_value = 0.5 

        # Base fallback transforms
        base_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mri_transform = mri_transform if mri_transform else base_transform
        self.path_transform = path_transform if path_transform else base_transform

    def __len__(self):
        return len(self.patient_ids)

    def clean_text_prompt(self, text):
        """Removes technical/system IDs to keep the prompt medically pure."""
        if not isinstance(text, str): return ""
        
        patterns_to_remove = [
            r'Patient_ID:.*', r'Clinical_FK:.*', r'Genomic_FK:.*', 
            r'MRI_ID:.*', r'Pathology_ID:.*', r'Image_Path:.*'
        ]
        
        cleaned = text
        for pat in patterns_to_remove:
            cleaned = re.sub(pat, '', cleaned, flags=re.IGNORECASE)
            
        lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
        return "\n".join(lines)

    def load_image(self, img_path, modality):
        """Loads and applies modality-specific transformations."""
        try:
            if self.root_dir and not os.path.isabs(str(img_path)):
                img_path = os.path.join(self.root_dir, str(img_path))
            
            image = Image.open(img_path).convert("RGB")
            if modality == 'MRI':
                return self.mri_transform(image)
            else:
                return self.path_transform(image)
        except Exception:
            # Return neutral tensor (gray) if modality is missing for patient
            return torch.full((3, 224, 224), self.neutral_value)

    def __getitem__(self, idx):
        # 1. Select Patient Group
        pid = self.patient_ids[idx]
        group = self.grouped_data.get_group(pid)
        
        # 2. Text Fusion (Knowledge Distillation Protocol)
        raw_text = str(group.iloc[0]['Text_Prompt'])
        clean_text = self.clean_text_prompt(raw_text)
        
        if self.is_train:
            # In training mode, append Teacher's golden response for LoRA target
            teacher_response = group.iloc[0].get('ideal_treatment_plan', '')
            
            # Handle missing teacher responses gracefully
            if pd.isna(teacher_response) or str(teacher_response).strip() == "":
                teacher_response = "Warning: Clinical synthesis pending." 
            
            full_text = clean_text + "\n" + str(teacher_response)
        else:
            # In inference/validation mode, only the baseline prompt is provided
            full_text = clean_text
        
        # 3. Load Paired Modalities
        mri_rows = group[group['Modality'] == 'MRI']
        path_rows = group[group['Modality'] == 'Pathology']
        
        # Dynamic sampling for augmentation during training
        if self.is_train:
            mri_tensor = self.load_image(mri_rows.sample(1).iloc[0]['Image_Path'], 'MRI') if not mri_rows.empty else torch.full((3, 224, 224), self.neutral_value)
            path_tensor = self.load_image(path_rows.sample(1).iloc[0]['Image_Path'], 'Pathology') if not path_rows.empty else torch.full((3, 224, 224), self.neutral_value)
        else:
            mri_tensor = self.load_image(mri_rows.iloc[0]['Image_Path'], 'MRI') if not mri_rows.empty else torch.full((3, 224, 224), self.neutral_value)
            path_tensor = self.load_image(path_rows.iloc[0]['Image_Path'], 'Pathology') if not path_rows.empty else torch.full((3, 224, 224), self.neutral_value)

        return {
            "mri_image": mri_tensor,          
            "pathology_slide": path_tensor,   
            "input_text": full_text,          
            "patient_id": pid
        }