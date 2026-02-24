"""
Data Preprocessing Pipeline for OncoGemma
-----------------------------------------
This script handles the extraction and normalization of Multi-modal Oncology Data (TCGA):
1. Clinical Data (TSV files)
2. Genomic Data (MAF files)
3. Radiology (DICOM MRI to patches)
4. Histopathology (SVS Whole Slide Images to morphological patches using OpenSlide)

Note: Windows OS path limit bypass (\\?\) is implemented for gigabyte-scale SVS files.
"""

import os
import sys
import glob
import re
import argparse
import pandas as pd
import numpy as np
import cv2
import pydicom

# ==========================================
# 0. Configuration & OpenSlide Initialization
# ==========================================
def initialize_openslide(openslide_path):
    """Initializes OpenSlide DLLs, specifically for Windows environments."""
    if os.name == 'nt' and openslide_path:
        if os.path.exists(openslide_path):
            if hasattr(os, 'add_dll_directory'):
                with os.add_dll_directory(openslide_path):
                    import openslide
            else:
                os.environ['PATH'] = openslide_path + ';' + os.environ['PATH']
                import openslide
            print(f"✅ OpenSlide initialized from: {openslide_path}")
            return openslide
        else:
            print(f"❌ Error: OpenSlide bin directory not found at {openslide_path}.")
            sys.exit(1)
    else:
        # For Linux/macOS or if already in PATH
        try:
            import openslide
            print(f"✅ OpenSlide successfully imported.")
            return openslide
        except ImportError:
            print("❌ Error: OpenSlide module not found. Please install it.")
            sys.exit(1)

# Global Constants
REQUIRED_TSVS = [
    "clinical.tsv",
    "exposure.tsv",
    "family_history.tsv",
    "pathology_detail.tsv",
    "follow_up.tsv"
]

PATCH_SIZE = 512
MRI_MIN_CONTRAST = 15
TISSUE_THRESHOLD = 240 # Used to filter out white/blank background patches
MAX_PATCHES = 300      # Max patches per Whole Slide Image

# ==========================================
# 1. Metadata & Genomic Extraction
# ==========================================
def load_all_metadata_recursive(base_dir):
    """Recursively scans for required TSV files and merges clinical metadata."""
    print("\n🔍 STARTING RECURSIVE METADATA EXTRACTION...")
    patient_data = {} 

    for tsv_name in REQUIRED_TSVS:
        # Find all occurrences of the TSV file in subdirectories
        found_files = glob.glob(os.path.join(base_dir, "**", tsv_name), recursive=True)
        
        if not found_files:
            print(f"⚠️ Warning: No '{tsv_name}' found anywhere in the dataset.")
            continue
            
        print(f"📖 Found {len(found_files)} copies of {tsv_name}. Merging data...")
        
        for fpath in found_files:
            try:
                df = pd.read_csv(fpath, sep='\t')
                
                # Identify the ID column (usually contains 'submitter_id' or 'case')
                id_col = next((col for col in df.columns if 'submitter_id' in col and 'case' in col), None)
                if not id_col: 
                    id_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
                
                for _, row in df.iterrows():
                    pid = str(row[id_col])
                    if pid.startswith("'--") or pid.lower() == 'nan': continue
                    
                    if pid not in patient_data: patient_data[pid] = []
                    
                    for col in df.columns:
                        val = str(row[col]).strip()
                        if val.lower() in ['nan', 'none', "'--", "not reported", "unknown", ""]:
                            continue
                        if 'project_id' in col or 'file_id' in col or 'id' == col: 
                            continue

                        key_name = col.split('.')[-1].replace('_', ' ').title()
                        entry = f"{key_name}: {val}"
                        # Prevent duplicate entries across merged TSVs
                        if entry not in patient_data[pid]:
                            patient_data[pid].append(entry)

            except Exception as e:
                print(f"⚠️ Warning: Failed to parse {fpath}: {e}")
                continue 
            
    return patient_data

def get_genetic_raw(maf_path):
    """Extracts raw mutation data (Hugo Symbols) from dense Genomic MAF files."""
    try:
        # Handle gzip compression dynamically
        compression_type = 'gzip' if str(maf_path).endswith('.gz') else 'infer'
        df = pd.read_csv(maf_path, sep='\t', comment='#', compression=compression_type, low_memory=False)
        
        if 'Hugo_Symbol' in df.columns:
            genes = df['Hugo_Symbol'].dropna().unique().tolist()
            if genes:
                return f"Mutations: {', '.join(genes)}"
    except Exception as e:
        print(f"⚠️ Warning: Could not read MAF file {maf_path}: {e}")
    return ""

# ==========================================
# 2. Image Processing & Patch Extraction
# ==========================================
def get_safe_path(path):
    """
    Bypasses Windows OS path length limit (260 characters) which is crucial
    when dealing with nested directories of gigabyte-scale SVS files.
    """
    path = os.path.abspath(path)
    if os.name == 'nt' and not path.startswith('\\\\?\\'): 
        return f'\\\\?\\{path}'
    return path

def process_full_dataset(base_dir, output_dir, openslide_module):
    # 1. Load Clinical Data
    meta_db = load_all_metadata_recursive(base_dir)
    
    print("\n🔍 Scanning for Modalities (SVS, DICOM, MAF)...")
    patients_dirs = {}
    
    for root, _, files in os.walk(base_dir):
        for f in files:
            full_path = os.path.join(root, f)
            # Regex to match TCGA Patient IDs (e.g., TCGA-XX-XXXX)
            match = re.search(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})', full_path)
            if not match: continue
            pid = match.group(1)
            
            if pid not in patients_dirs: 
                patients_dirs[pid] = {'svs': [], 'mri': [], 'maf': None}
            
            if f.endswith('.svs'):
                patients_dirs[pid]['svs'].append(full_path)
            elif f.endswith('.dcm'):
                parent = os.path.dirname(full_path)
                if parent not in patients_dirs[pid]['mri']:
                    patients_dirs[pid]['mri'].append(parent)
            elif f.endswith('.maf') or f.endswith('.maf.gz'):
                curr = patients_dirs[pid]['maf']
                # Prioritize 'masked' MAF files if available
                if not curr or ("masked" in f and "masked" not in curr):
                    patients_dirs[pid]['maf'] = full_path

    print(f"👥 Total Patients Found: {len(patients_dirs)}")
    
    dataset = []
    
    for pid, files in patients_dirs.items():
        print(f"⚙️ Processing Pipeline for Patient: {pid}...")
        
        features = meta_db.get(pid, [])
        genetics = get_genetic_raw(files['maf']) if files['maf'] else ""
        
        # Sort for prompt consistency
        features = sorted(list(set(features)))
        
        full_text = f"Patient ID: {pid}\n"
        if features:
            full_text += "Clinical Data:\n" + "\n".join(features) + "\n"
        else:
            full_text += "Clinical Data: Not Available\n"

        if genetics:
            full_text += "Genomic Data:\n" + genetics
            
        txt_path = os.path.join(output_dir, "prompts", f"{pid}.txt")
        with open(txt_path, "w", encoding="utf-8") as f: 
            f.write(full_text)
        
        # --- Process MRI (DICOM to JPEG) ---
        mri_cnt = 0
        for mri_dir in files['mri']:
            for f in os.listdir(mri_dir):
                if f.endswith('.dcm'):
                    try:
                        ds = pydicom.dcmread(os.path.join(mri_dir, f))
                        img = ds.pixel_array.astype(float)
                        # Filter out low contrast/blank slices
                        if np.std(img) < MRI_MIN_CONTRAST: continue
                        
                        # Normalize and resize
                        img = (np.maximum(img,0)/img.max())*255.0
                        img = cv2.resize(img.astype(np.uint8), (PATCH_SIZE, PATCH_SIZE))
                        
                        fname = f"{pid}_mri_{mri_cnt}.jpg"
                        out_p = os.path.join(output_dir, "mri", fname)
                        cv2.imwrite(out_p, img)
                        
                        dataset.append({
                            'Patient_ID': pid, 'Modality': 'MRI',
                            'Image_Path': out_p, 'Text_Path': txt_path, 'Text_Prompt': full_text
                        })
                        mri_cnt += 1
                    except Exception as e:
                        # Skip corrupted DICOM files
                        pass
        
        # --- Process Pathology (SVS to Patches via Sliding Window) ---
        wsi_cnt = 0
        for svs in files['svs']:
            try:
                slide = openslide_module.OpenSlide(get_safe_path(svs))
                # Use a downsampled level if available to speed up processing
                level = 1 if slide.level_count > 1 else 0
                w, h = slide.level_dimensions[level]
                ds = slide.level_downsamples[level]
                
                for y in range(0, h, PATCH_SIZE):
                    for x in range(0, w, PATCH_SIZE):
                        try:
                            patch = slide.read_region(
                                (int(x*ds), int(y*ds)), level, (PATCH_SIZE, PATCH_SIZE)
                            ).convert("RGB")
                            
                            # Tissue Detection: Skip patches that are mostly white/background
                            if np.mean(cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2GRAY)) < TISSUE_THRESHOLD:
                                fname = f"{pid}_wsi_{wsi_cnt}.jpg"
                                out_p = os.path.join(output_dir, "pathology", fname)
                                patch.save(out_p)
                                
                                dataset.append({
                                    'Patient_ID': pid, 'Modality': 'Pathology',
                                    'Image_Path': out_p, 'Text_Path': txt_path, 'Text_Prompt': full_text
                                })
                                wsi_cnt += 1
                                if wsi_cnt >= MAX_PATCHES: break
                        except Exception:
                            pass
                    if wsi_cnt >= MAX_PATCHES: break
            except Exception as e:
                print(f"⚠️ Warning: Failed to process SVS file {svs}: {e}")
            
        print(f"   -> Extracted - MRI Slices: {mri_cnt} | Pathology Patches: {wsi_cnt} | Metadata Lines: {len(features)}")

    # 3. Finalize Dataset Mapping
    if dataset:
        df = pd.DataFrame(dataset)
        out_csv = os.path.join(output_dir, "train_dataset_FINAL.csv")
        df.to_csv(out_csv, index=False)
        print("\n✅ SUCCESS! Dataset Pipeline Completed.")
        print(f"📂 Master CSV saved at: {out_csv}")
    else:
        print("\n❌ NO DATA GENERATED. Please check the input directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OncoGemma Multi-modal Data Preprocessor")
    parser.add_argument('--input_dir', type=str, required=True, help="Path to raw TCGA dataset directory")
    parser.add_argument('--output_dir', type=str, required=True, help="Path to save processed patches and metadata")
    parser.add_argument('--openslide_bin', type=str, default=None, help="Path to OpenSlide bin directory (required for Windows)")
    
    args = parser.parse_args()
    
    os.makedirs(os.path.join(args.output_dir, "mri"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "pathology"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "prompts"), exist_ok=True)

    os_module = initialize_openslide(args.openslide_bin)
    process_full_dataset(args.input_dir, args.output_dir, os_module)