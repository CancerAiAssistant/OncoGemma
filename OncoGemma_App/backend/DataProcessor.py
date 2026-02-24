"""
Live Data Processor for OncoGemma Web Interface
-----------------------------------------------
Dynamically processes raw, gigabyte-scale medical files (DICOM, SVS, MAF, TSV) 
at inference time. Extracts patches, parses genomics via in-memory buffers to 
bypass OS path limits, and generates Base64 galleries for the Frontend UI.
"""

import json
import os
import zipfile
import tarfile
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
import pydicom
import base64
from io import BytesIO
import re
import random

# 🎯 Windows OS path length limit bypass (Crucial for nested TCGA directories)
def get_safe_path(path):
    path = os.path.abspath(path)
    if os.name == 'nt' and not path.startswith('\\\\?\\'): 
        return f'\\\\?\\{path}'
    return path

# Dynamic OpenSlide Initialization
OPENSLIDE_PATH = os.getenv('OPENSLIDE_PATH', r"C:\openslide-win64\bin")
HAS_OPENSLIDE = False
try:
    if os.path.exists(OPENSLIDE_PATH):
        if hasattr(os, 'add_dll_directory'):
            with os.add_dll_directory(OPENSLIDE_PATH):
                import openslide
        else:
            os.environ['PATH'] = OPENSLIDE_PATH + ';' + os.environ['PATH']
            import openslide
        HAS_OPENSLIDE = True
    else:
        import openslide
        HAS_OPENSLIDE = True
except Exception as e:
    print(f"⚠️ [WARNING] OpenSlide Initialization Failed: {e}")
    HAS_OPENSLIDE = False

class MedicalDataProcessor:
    def __init__(self, base_folder: str, other_info: str = "", neutral_value: float = 0.5):
        self.base_folder = Path(base_folder)
        self.other_info = other_info
        self.neutral_value = neutral_value
        
        # 🚨 Fixed Dimension: Enforced 224x224 to strictly match MedSigLIP Vision Encoder
        self.clean_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.files = {"mri": [], "pathology": [], "clinical": [], "genomic": [], "maf": []}

    def process_all(self):
        print("\n" + "="*40)
        print("🔍 [PIPELINE] STARTING LIVE DATA PROCESSING")
        print("="*40)
        
        # Deep recursive extraction and categorization
        safe_base = get_safe_path(str(self.base_folder))
        self._extract_archives(safe_base)
        self._categorize_files(safe_base)
        
        print(f"📂 [INFO] Discovered -> MRI: {len(self.files['mri'])}, Pathology: {len(self.files['pathology'])}, MAF: {len(self.files['maf'])}")
        
        mri_tensor = self._process_image_tensor(self.files["mri"])
        path_tensor = self._process_image_tensor(self.files["pathology"], is_pathology=True)
        
        clinical_text = self._process_text_smart(self.files["clinical"])
        genomic_text = self._process_text_smart(self.files["genomic"])
        
        # 🎯 MAF Parsing Strategy
        maf_text = self._process_maf(self.files["maf"])
        if maf_text:
            genomic_text = f"{genomic_text}\n{maf_text}".strip()
            clinical_text = f"{clinical_text}\nGenomic Mutations: {maf_text.replace('Mutations: ', '')}".strip()

        final_prompt = self._build_final_prompt(clinical_text, genomic_text)
        
        print("🖼️ [INFO] Generating Randomized Base64 Gallery for Frontend UI...")
        mri_gallery = self._get_random_gallery(self.files["mri"], max_samples=4, is_pathology=False)
        pathology_gallery = self._get_random_gallery(self.files["pathology"], max_samples=4, is_pathology=True)
        
        return mri_tensor.unsqueeze(0), path_tensor.unsqueeze(0), final_prompt, mri_gallery, pathology_gallery, clinical_text

    def _extract_archives(self, folder):
        for root, _, files in os.walk(folder):
            for file in files:
                f_path = os.path.join(root, file)
                if file.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(f_path, "r") as z: z.extractall(root)
                    except: pass
                elif file.endswith((".tar.gz", ".tgz")):
                    try:
                        with tarfile.open(f_path, "r:gz") as t: t.extractall(root)
                    except: pass

    def _process_maf(self, file_paths):
        genes_list = []
        for path in file_paths:
            try:
                # 🎯 BytesIO buffer to prevent Pandas 'path too long' OS limits
                with open(path, 'rb') as f:
                    raw_data = f.read()
                    
                compression = 'gzip' if str(path).endswith('.gz') else 'infer'
                df = pd.read_csv(BytesIO(raw_data), sep='\t', comment='#', compression=compression, low_memory=False)
                
                if 'Hugo_Symbol' in df.columns:
                    genes = df['Hugo_Symbol'].dropna().unique().tolist()
                    genes_list.extend(genes)
            except Exception as e:
                print(f"⚠️ [WARNING] MAF Parse Error on {path}: {e}")
                continue
                
        if genes_list:
            unique_genes = list(dict.fromkeys(genes_list))[:40] # Truncate to prevent context window overflow
            return f"Mutations: {', '.join(unique_genes)}"
        return ""

    def _extract_random_patches(self, svs_path, num_patches=4):
        if not HAS_OPENSLIDE: return []
        patches = []
        try:
            safe_path = get_safe_path(svs_path)
            slide = openslide.OpenSlide(safe_path)
            level = 1 if slide.level_count > 1 else 0
            w, h = slide.level_dimensions[level]
            ds = slide.level_downsamples[level]
            PATCH_SIZE = 512
            TISSUE_THRESHOLD = 230
            
            attempts = 0
            max_attempts = 40
            
            while len(patches) < num_patches and attempts < max_attempts:
                attempts += 1
                x = random.randint(0, max(1, w - PATCH_SIZE))
                y = random.randint(0, max(1, h - PATCH_SIZE))
                
                patch = slide.read_region((int(x*ds), int(y*ds)), level, (PATCH_SIZE, PATCH_SIZE)).convert("RGB")
                gray = cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2GRAY)
                # Tissue filtering
                if np.mean(gray) < TISSUE_THRESHOLD:
                    patches.append(patch)
                    
            if not patches: 
                patches.append(slide.read_region((int((w//2)*ds), int((h//2)*ds)), level, (PATCH_SIZE, PATCH_SIZE)).convert("RGB"))
        except Exception as e:
            print(f"❌ [ERROR] SVS Extraction Error: {e}")
        return patches

    def _get_random_gallery(self, file_paths, max_samples=4, is_pathology=False):
        if not file_paths: return []
        random.shuffle(file_paths)
        samples = []
        
        if is_pathology:
            svs_files = [p for p in file_paths if str(p).lower().endswith('.svs')]
            for svs_path in svs_files:
                patches = self._extract_random_patches(svs_path, num_patches=max_samples)
                if patches:
                    for img in patches:
                        img.thumbnail((300, 300))
                        buffered = BytesIO()
                        img.save(buffered, format="JPEG")
                        samples.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))
                    break
        else:
            for path in file_paths:
                try:
                    img = None
                    path_lower = str(path).lower()
                    if path_lower.endswith(('.dcm', '.dicom')):
                        ds = pydicom.dcmread(get_safe_path(path))
                        img = Image.fromarray(ds.pixel_array).convert("RGB")
                    else:
                        img = Image.open(get_safe_path(path)).convert("RGB")
                    
                    if img:
                        img.thumbnail((300, 300))
                        buffered = BytesIO()
                        img.save(buffered, format="JPEG")
                        samples.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))
                    if len(samples) >= max_samples: break
                except Exception:
                    continue
        return samples

    def _categorize_files(self, folder: str):
        for root, _, files in os.walk(folder):
            for file in files:
                f_path = os.path.join(root, file)
                
                if not os.path.isfile(get_safe_path(f_path)): continue
                
                low_file = file.lower()
                safe_f_path = get_safe_path(f_path)
                
                if low_file.endswith(('.dcm', '.dicom')):
                    self.files["mri"].append(safe_f_path)
                elif low_file.endswith(('.svs', '.tif', '.tiff', '.jpg', '.jpeg', '.png')):
                    if "mri" not in root.lower() and "mri" not in low_file:
                        self.files["pathology"].append(safe_f_path)
                elif low_file.endswith(('.maf', '.maf.gz')):
                    self.files["maf"].append(safe_f_path)
                elif low_file.endswith(('.tsv', '.csv', '.json')):
                    if "clinical" in low_file:
                        self.files["clinical"].append(safe_f_path)
                    elif any(k in low_file for k in ["mut", "gene", "genom"]):
                        self.files["genomic"].append(safe_f_path)

    def _clean_key_name(self, raw_key):
        clean = re.sub(r'^(diagnoses|demographic|cases|exposures)\.', '', raw_key, flags=re.IGNORECASE)
        return clean.replace('_', ' ').title()

    def _process_text_smart(self, file_paths):
        extracted_data = []
        priority_keys = ["age", "gender", "race", "stage", "diagnosis", "site", "vital", "therapy"]
        bad_vals = ['nan', 'none', "'--", '--', "not reported", "unknown", ""]

        for path in file_paths:
            try:
                with open(path, 'rb') as f:
                    raw_data = f.read()
                    
                if path.endswith('.json'):
                    data = json.loads(raw_data)
                    if isinstance(data, list) and len(data) > 0: data = data[0]
                    if isinstance(data, dict):
                        for k, v in data.items():
                            if any(pk in k.lower() for pk in priority_keys):
                                val_str = str(v).strip()
                                if val_str.lower() not in bad_vals:
                                    clean_key = self._clean_key_name(k)
                                    extracted_data.append(f"{clean_key}: {val_str}")
                                    
                elif path.endswith(('.tsv', '.csv')):
                    sep = '\t' if path.endswith('.tsv') else ','
                    df = pd.read_csv(BytesIO(raw_data), sep=sep).dropna(axis=1, how='all')
                    if not df.empty:
                        row = df.iloc[0]
                        for col in df.columns:
                            if any(pk in col.lower() for pk in priority_keys):
                                val_str = str(row[col]).strip()
                                if val_str.lower() not in bad_vals:
                                    clean_col = self._clean_key_name(col)
                                    extracted_data.append(f"{clean_col}: {val_str}")
            except: continue
            
        extracted_data = list(dict.fromkeys(extracted_data))
        return "\n".join(extracted_data)

    def _process_image_tensor(self, file_paths, is_pathology=False):
        if not file_paths: return torch.full((3, 224, 224), self.neutral_value)
        
        random.shuffle(file_paths)
        for path in file_paths:
            try:
                img = None
                path_lower = str(path).lower()
                if is_pathology and path_lower.endswith('.svs'):
                    patches = self._extract_random_patches(path, num_patches=1)
                    if patches: img = patches[0]
                elif path_lower.endswith(('.dcm', '.dicom')):
                    ds = pydicom.dcmread(path)
                    img = Image.fromarray(ds.pixel_array).convert("RGB")
                elif not path_lower.endswith('.svs') and not path_lower.endswith(('.maf', '.gz')):
                    img = Image.open(path).convert("RGB")
                
                if img: return self.clean_transform(img)
            except Exception:
                continue
        return torch.full((3, 224, 224), self.neutral_value)

    def _build_final_prompt(self, clinical, genomic):
        context = ""
        if clinical: context += f"Clinical Profile:\n{clinical}\n\n"
        if genomic: context += f"Genomic Markers:\n{genomic}\n\n"
        if self.other_info: context += f"Doctor Notes:\n{self.other_info}\n"
        clean_context = "\n".join([l.strip() for l in context.split('\n') if l.strip()])
        return f"Instruction: Act as an expert Oncologist. Analyze clinical/genomic data to provide a structured Oncology Treatment Plan.\n\n{clean_context}\n\n### Oncology Treatment Plan:\n"