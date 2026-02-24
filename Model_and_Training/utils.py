"""
Training Utilities for OncoGemma
--------------------------------
Contains optimized training and validation loops tailored for 
Multi-Modal Knowledge Distillation (Teacher-Student paradigm).
Implements bfloat16 autocasting and gradient clipping for LLM stability.
"""

import torch
from tqdm import tqdm
import os

def train_one_epoch(model, loader, optimizer, epoch, total_epochs, grad_accum_steps=1, scheduler=None):
    """
    Optimized training loop for Knowledge Distillation from the Teacher Model.
    Note: Scaler is omitted intentionally as bfloat16 does not require gradient scaling.
    """
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)
    
    device = next(model.parameters()).device
    
    loop = tqdm(loader, desc=f"🎓 Training Epoch {epoch}/{total_epochs}", leave=False)
    
    for batch_idx, batch in enumerate(loop):
        # Non-blocking transfer for faster GPU pipeline
        path_imgs = batch['pathology_slide'].to(device, non_blocking=True)
        mri_imgs = batch['mri_image'].to(device, non_blocking=True)
        text_list = batch['input_text']

        # bfloat16 is critical for LLM stability during distillation
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(path_imgs, mri_imgs, text_list)
            loss = outputs.loss / grad_accum_steps

        # NaN detection for small batch medical data anomalies
        if torch.isnan(loss):
            print(f"⚠️ Warning: NaN loss detected at batch {batch_idx}. Skipping...")
            continue

        # Direct backward pass (bfloat16 natively handles dynamic ranges)
        loss.backward()

        if (batch_idx + 1) % grad_accum_steps == 0:
            # 🎯 Gradient clipping to prevent shock to LoRA weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            if scheduler: 
                scheduler.step()

        total_loss += loss.item() * grad_accum_steps
        
        # Real-time metrics update
        current_lr = optimizer.param_groups[0]['lr']
        loop.set_postfix(loss=f"{loss.item()*grad_accum_steps:.4f}", lr=f"{current_lr:.2e}")

    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, device):
    """
    Validation loop to measure Student's divergence from Teacher's reasoning.
    """
    model.eval()
    total_loss = 0
    
    for batch in loader:
        path_imgs = batch['pathology_slide'].to(device, non_blocking=True)
        mri_imgs = batch['mri_image'].to(device, non_blocking=True)
        text_list = batch['input_text']
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(path_imgs, mri_imgs, text_list)
            total_loss += outputs.loss.item()
            
    return total_loss / len(loader)

def load_saved_model(model, path):
    """
    Smart loader for LoRA weights and Multimodal Projection Layers.
    """
    if os.path.exists(path):
        print(f"📥 Loading Academic Weights from: {path}")
        # Load to CPU first to prevent OOM spikes
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        
        # strict=False allows loading only the trained LoRA/Projection adapters
        msg = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"✅ Success! Knowledge transferred. (Missing keys: {len(msg.missing_keys)})")
    else:
        print("⚠️ No Pre-trained Professor Knowledge found. Starting from base MedGemma.")
    return model