"""
Data Normalization & PyTorch Dataset Loader for OncoGemma
---------------------------------------------------------
Converts the processed image-centric dataset into a Patient-Centric format.
Handles paired sampling of MRI and Histopathology images alongside 
fused Clinical & Genomic text prompts.
"""

import os
import re
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class OncoGemmaDataset(Dataset):
    def __init__(self, csv_path, root_dir=None, transform=None):
        """
        Initializes the Dataset, reading the master CSV and grouping by Patient_ID.
        """
        # Handle path resolution
        if root_dir and not os.path.exists(csv_path):
            csv_path = os.path.join(root_dir, csv_path)
        
        if not os.path.exists(csv_path):
             raise FileNotFoundError(f"❌ Error: Master CSV Not Found at {csv_path}")

        self.df = pd.read_csv(csv_path)
        self.root_dir = root_dir

        # Grouping to convert from Image-Centric to Patient-Centric
        self.patient_ids = self.df['Patient_ID'].unique()
        self.grouped_data = self.df.groupby('Patient_ID')

        # Default transforms (ImageNet standard for vision encoders)
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

        print(f"✅ Dataset Ready: Loaded {len(self.patient_ids)} Patients from {os.path.basename(csv_path)}")

    def __len__(self):
        return len(self.patient_ids)

    def clean_text(self, text):
        """
        Cleans the prompt by removing technical IDs while preserving 
        vital Clinical and Genomic data.
        """
        if not isinstance(text, str) or pd.isna(text): 
            return ""
        
        # Remove technical artifacts
        patterns_to_remove = [
            r'Patient_ID:.*', r'Clinical_FK:.*', r'Genomic_FK:.*', 
            r'MRI_ID:.*', r'Pathology_ID:.*', r'Image_Path:.*'
        ]
        
        cleaned = text
        for pat in patterns_to_remove:
            cleaned = re.sub(pat, '', cleaned, flags=re.IGNORECASE)
            
        # Remove excessive empty lines
        lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
        return "\n".join(lines)

    def load_image(self, img_path):
        """
        Robust image loader. Returns a zero tensor if the modality is missing 
        for a specific patient (common in real-world clinical data).
        """
        if img_path is None or pd.isna(img_path):
            return torch.zeros((3, 224, 224))
            
        try:
            if self.root_dir and not os.path.isabs(str(img_path)):
                img_path = os.path.join(self.root_dir, str(img_path))
            
            image = Image.open(img_path).convert("RGB")
            return self.transform(image)
        except Exception as e:
            # Fallback for corrupted images
            return torch.zeros((3, 224, 224))

    def __getitem__(self, idx):
        # 1. Select Patient
        pid = self.patient_ids[idx]
        group = self.grouped_data.get_group(pid)
        
        # 2. Extract and clean text prompt (constant across patient group)
        raw_text = str(group.iloc[0]['Text_Prompt'])
        clean_prompt = self.clean_text(raw_text)
        
        # 3. Modality Pairing via Random Sampling (acts as data augmentation)
        mri_rows = group[group['Modality'] == 'MRI']
        path_rows = group[group['Modality'] == 'Pathology']
        
        mri_path = mri_rows.sample(1).iloc[0]['Image_Path'] if not mri_rows.empty else None
        path_path = path_rows.sample(1).iloc[0]['Image_Path'] if not path_rows.empty else None
        
        # 4. Process Tensors
        mri_tensor = self.load_image(mri_path)
        path_tensor = self.load_image(path_path)

        # 5. Return structured patient data
        return {
            "mri_image": mri_tensor,          # [3, 224, 224]
            "pathology_slide": path_tensor,   # [3, 224, 224]
            "input_text": clean_prompt        # Fused Genomic + Clinical text
        }

# ==========================================
# 🚀 CLI Testing Block
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test OncoGemma Dataset Loader")
    parser.add_argument('--csv_path', type=str, required=True, help="Path to the finalized dataset CSV")
    args = parser.parse_args()

    if os.path.exists(args.csv_path):
        print(f"\n🔬 Testing Dataset Pipeline with: {args.csv_path}")
        ds = OncoGemmaDataset(args.csv_path)
        
        if len(ds) > 0:
            sample = ds[0]
            
            print("\n" + "="*40)
            print("✅ DATASET OUTPUT VERIFICATION")
            print("="*40)
            print(f"🧠 MRI Tensor Shape:       {sample['mri_image'].shape}")
            print(f"🔬 Pathology Tensor Shape: {sample['pathology_slide'].shape}")
            print("-" * 40)
            print("📝 INPUT TEXT CONTENT (Snippet):")
            print(sample['input_text'][:300] + "...")
            print("-" * 40)
        else:
            print("⚠️ Warning: Dataset is empty.")
    else:
        print(f"❌ Error: Could not find '{args.csv_path}'.")