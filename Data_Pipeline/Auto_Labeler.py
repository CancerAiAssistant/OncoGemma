"""
Auto-Labeler for Knowledge Distillation (OncoGemma)
---------------------------------------------------
Leverages Google's Gemini 2.5 Flash as a Teacher Model to generate 
golden-standard oncology treatment plans for the training dataset.
"""

import pandas as pd
from google import genai
from tqdm import tqdm
import time
import os
import argparse

# ==========================================
# 1. API Configuration
# ==========================================
# 🚨 SECURITY WARNING: Never hardcode your actual API key in public repositories!
API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY") 
client = genai.Client(api_key=API_KEY)
MODEL_NAME = 'gemini-2.5-flash'

# ==========================================
# 2. System Prompt for the Teacher Model
# ==========================================
SYSTEM_PROMPT = """
You are an eminent Professor of Clinical Oncology and Genomics. 
Your task is to analyze the provided clinical and mutational profile of a patient and 
formulate a sophisticated, evidence-based treatment strategy.

Guidelines:
- Use formal medical terminology (e.g., 'invasive lobular carcinoma' instead of 'breast cancer').
- Targeted Therapy MUST be precisely linked to the genomic alterations (e.g., CDK4/6 inhibitors for CDH1/ER+).
- Ensure the tone is authoritative and academic.

Format your response EXACTLY like this (No extra conversational filler):
- Clinical Diagnosis & Pathological Synthesis: [One profound, comprehensive sentence]
- Surgical & Locoregional Management: [Precise surgical or radiological intervention]
- Precision Pharmacotherapy (Targeted): [Targeted agents based on MAF profile]

### Oncology Treatment Plan:
"""

def enhance_datasets(base_dir, files_to_enhance):
    for file_name in files_to_enhance:
        input_path = os.path.join(base_dir, file_name)
        output_path = os.path.join(base_dir, f"enhanced_{file_name}")

        if not os.path.exists(input_path):
            print(f"⚠️ Skipping {file_name}: File not found at {input_path}")
            continue

        print(f"\n👨‍⚕️ Professor Gemini is reviewing cases in: {file_name}")
        df = pd.read_csv(input_path)
        
        # Extract unique patients to minimize expensive API calls
        unique_patients = df.drop_duplicates(subset=['Patient_ID']).copy()
        results = {}

        for index, row in tqdm(unique_patients.iterrows(), total=len(unique_patients)):
            patient_id = row['Patient_ID']
            clinical_info = str(row.get('Text_Prompt', ''))
            
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=SYSTEM_PROMPT + "\n" + clinical_info
                )
                results[patient_id] = response.text.strip()
                # Respect API rate limits
                time.sleep(1.5) 
            except Exception as e:
                print(f"   -> API Error for {patient_id}: {e}")
                results[patient_id] = "Warning: Clinical synthesis pending."

        # Map teacher responses back to the full dataset
        df['ideal_treatment_plan'] = df['Patient_ID'].map(results)
        df.to_csv(output_path, index=False)
        print(f"✅ Saved enhanced dataset to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Golden Dataset via Gemini")
    parser.add_argument('--data_dir', type=str, default=".", help="Directory containing train.csv and val.csv")
    args = parser.parse_args()
    
    target_files = ['train_dataset_FINAL.csv', 'val_dataset_FINAL.csv']
    enhance_datasets(args.data_dir, target_files)