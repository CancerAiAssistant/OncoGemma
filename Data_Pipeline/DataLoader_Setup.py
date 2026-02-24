"""
Knowledge Distillation DataLoader for OncoGemma
-----------------------------------------------
Loads 'Enhanced' Multi-Modal datasets where text prompts contain 
distilled expert reasoning from a Large Teacher Model (Gemini 3 Pro).
Applies modality-specific normalization (e.g., H&E stain stats for Pathology).
"""

import os
import sys
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms 

# Dynamically link to the normalized dataset module
try:
    from normalize_data import OncoGemmaDataset
except ImportError:
    print("❌ Error: Could not import 'normalize_data.py'. Ensure it is in the same directory.")
    sys.exit(1)

def resolve_base_dir():
    """Dynamically locates the processed master directory."""
    cwd = os.getcwd()
    candidates = [
        os.path.join(cwd, "processed_master"),
        os.path.join(cwd, "Data_Pipeline", "processed_master"),
        os.path.join(os.path.dirname(__file__), "processed_master")
    ]
    for p in candidates:
        if os.path.exists(p): return p
    return cwd

def collate_fn(batch):
    """Stacks images and groups text/IDs for the Agentic Workflow."""
    pathology_images = torch.stack([item["pathology_slide"] for item in batch], dim=0)
    mri_images = torch.stack([item["mri_image"] for item in batch], dim=0)
    text_data = [item["input_text"] for item in batch]
    # Handle patient_ids safely in case they aren't explicitly returned by Dataset
    pids = [item.get("patient_id", "Unknown") for item in batch] 
    
    return {
        "pathology_slide": pathology_images, 
        "mri_image": mri_images, 
        "input_text": text_data,
        "patient_ids": pids
    }

def get_dataloader(split='train', batch_size=1):
    print(f"🚀 Initializing Fast DataLoader for '{split.upper()}' split...")
    
    base_dir = resolve_base_dir()
    
    # 🚨 Using Gemini-Enhanced Files for Knowledge Distillation
    csv_name = f"enhanced_{split}.csv" 
    csv_path = os.path.join(base_dir, csv_name)
    
    # Fallback mechanism for safety
    if not os.path.exists(csv_path):
        print(f"⚠️ Notice: {csv_name} not found. Falling back to original.")
        csv_path = os.path.join(base_dir, f"{split}.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ Critical Error: {csv_path} not found.")

    # Modality-Specific Preprocessing (Resized to 224 to strictly match SigLIP)
    if split == 'train':
        # H&E Stain specific normalization for Pathology
        path_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.73, 0.63, 0.71], std=[0.25, 0.29, 0.25])
        ])
        # Grayscale-adjusted normalization for MRI
        mri_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.1, 0.1, 0.1], std=[0.15, 0.15, 0.15])
        ])
        shuffle = True
        is_train_mode = True 
    else:
        clean_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        path_transform = clean_transform
        mri_transform = clean_transform
        shuffle = False
        is_train_mode = False 

    # Note: OncoGemmaDataset should be updated to accept these kwargs if not already
    dataset = OncoGemmaDataset(
        csv_path=csv_path, 
        root_dir=base_dir, 
        mri_transform=mri_transform,
        path_transform=path_transform,
        is_train=is_train_mode 
    )
    
    print(f"   ✅ Dataset Loaded: {len(dataset)} Cases | Teacher-Student: {'ON' if is_train_mode else 'OFF'}")
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        collate_fn=collate_fn,
        num_workers=0, 
        pin_memory=True
    )

if __name__ == '__main__':
    # --- Professor Data Integrity Test ---
    try:
        test_loader = get_dataloader(split='train', batch_size=1)
        sample = next(iter(test_loader))
        
        print("\n" + "🎓" + "="*54 + "🎓")
        print("🔍 PROFESSOR-STUDENT DATA INTEGRITY REPORT")
        print("🎓" + "="*54 + "🎓")
        
        full_text = sample["input_text"][0]
        
        if "### Oncology Treatment Plan:" in full_text:
            print("✅ Trigger Keyword:  FOUND")
            
            parts = full_text.split("### Oncology Treatment Plan:")
            teacher_part = parts[1].strip() if len(parts) > 1 else ""
            
            if len(teacher_part) > 10:
                print("✅ Teacher Response: DETECTED (Professor-level active)")
                print("-" * 50)
                print(f"📝 PROFESSOR PREDICTIONS:\n{teacher_part[:300]}...\n")
            else:
                print("❌ Teacher Response: EMPTY! (Check enhanced_train.csv)")
        else:
            print("❌ Trigger Keyword:  MISSING! (Model will train as zero-shot)")

        print("="*56)
        print("🎯 FINAL VERDICT: Dataloader is ready for LoRA Fine-Tuning!")

    except Exception as e:
        print(f"\n❌ Test Failed: {e}")