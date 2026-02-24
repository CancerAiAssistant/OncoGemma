"""
Dual-Agent Inference Pipeline for OncoGemma Backend
---------------------------------------------------
Handles the real-time execution of the Agentic Workflow (Specialist -> Chief Editor).
Dynamically formats the output into JSON structures for the Frontend UI.
"""

import sys
import os
import torch
import gc
import re
from contextlib import nullcontext
from peft import LoraConfig, get_peft_model

# Dynamically resolve the path to the Model_and_Training directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CURRENT_DIR)
MODEL_DIR = os.path.join(REPO_ROOT, "Model_and_Training")

if os.path.exists(MODEL_DIR):
    sys.path.append(MODEL_DIR)
else:
    # Fallback if running in a flat structure
    sys.path.append(CURRENT_DIR)

try:
    from model import OncoGemma
    from utils import load_saved_model
except ImportError:
    print("❌ [ERROR] Could not import 'model.py' or 'utils.py'. Ensure they are in the 'Model_and_Training' directory.")

class OncoModelHandler:
    def __init__(self, base_model_path, lora_weights_path=None):
        gc.collect()
        torch.cuda.empty_cache()
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🧠 Loading Base Model on {self.device}...")
        
        self.model = OncoGemma(model_path=base_model_path, freeze_encoders=True)
        self.model.tokenizer.padding_side = "right"
        self.model.tokenizer.model_max_length = 2048 
        
        if lora_weights_path and os.path.exists(lora_weights_path):
            print("🎓 Converting to PEFT and Injecting Professor LoRA Weights...")
            # Note: Rank and Alpha must match the exact configuration used during training
            lora_config = LoraConfig(
                r=64,               
                lora_alpha=128,      
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.model.llm = get_peft_model(self.model.llm, lora_config)
            self.model = load_saved_model(self.model, lora_weights_path)
            
        self.model.to(self.device)
        self.model.eval()
        print("✅ Dual-Phase Agentic Model is loaded on GPU!")

    @torch.no_grad()
    def generate_plan(self, mri_tensor, path_tensor, input_text):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        mri_tensor = mri_tensor.to(self.device, dtype=dtype)
        path_tensor = path_tensor.to(self.device, dtype=dtype)
        
        # ==========================================
        # 🔄 PHASE 1: THE SPECIALIST (Fact Extraction)
        # ==========================================
        print("Phase 1: Specialist synthesizing data...")
        
        specialist_prompt = f"""
You are a Senior Surgical Oncologist.
Analyze the provided MRI, Pathology, and Clinical History. 
Synthesize all findings into a detailed clinical draft.

REQUIREMENTS:
1. Capture ALL relevant details: tumor size, location, grade, and patient history.
2. If specific metrics (like ER/PR %) are missing, note them as "pending" or "not provided".
3. Do NOT summarize briefly; be thorough.

CLINICAL HISTORY:
{input_text}

OUTPUT FORMAT:
Start response with: ### Oncology Treatment Plan:
Then provide the draft.
"""

        with torch.amp.autocast('cuda', dtype=dtype):
            draft_ids = self.model.generate(
                p_img=path_tensor, 
                m_img=mri_tensor, 
                text=specialist_prompt, 
                max_new_tokens=600,     
                temperature=0.01,
                repetition_penalty=1.2,
                do_sample=True,
                top_p=0.9
            )
            
        full_draft = self.model.tokenizer.decode(draft_ids[0], skip_special_tokens=True)
        
        if "### Oncology Treatment Plan:" in full_draft:
            medical_draft = full_draft.split("### Oncology Treatment Plan:")[-1].strip()
        else:
            medical_draft = full_draft.strip()

        medical_draft = medical_draft.replace("```json", "").replace("```", "").strip()

        print("\n" + "🩺"*15 + " DEBUG: PHASE 1 DRAFT " + "🩺"*15)
        print(medical_draft)
        print("🩺"*40 + "\n")

        del draft_ids
        torch.cuda.empty_cache()

        # ==========================================
        # 🔄 PHASE 2: THE CHIEF EDITOR (Expansion & Formatting)
        # ==========================================
        print("Phase 2: Chief Editor generating detailed report...")
        
        # Highly optimized editor prompt for structure enforcement
        editor_prompt = f"""
You are the Chief Medical Officer of a Comprehensive Cancer Center.
Expand the raw draft into a detailed, highly professional "Tumor Board Consensus Report".

INSTRUCTIONS:
1. Output MUST use EXACTLY these three headers:
   ### Diagnosis
   ### Surgical Plan
   ### Targeted Therapy

2. ELABORATE deeply within each section:
   - Under 'Diagnosis': Discuss histology, grade, stage rationale, and any differential diagnoses. Integrate imaging and pathology findings into a cohesive narrative.
   - Under 'Surgical Plan': detailed discussion of the surgical approach, lymph node management (SLNB vs ALND), and margin goals. Mention reconstruction or contraindications if relevant.
   - Under 'Targeted Therapy': Detailed discussion of systemic options (neoadjuvant vs adjuvant), potential chemotherapy regimens, and the role of biomarkers (ER/PR/HER2).

3. SAFETY & TONE:
   - Use "Consider..." or "Recommended..." instead of absolute "Must".
   - Do NOT output "Internal Reasoning" or "Chain of Thought". Put all reasoning INTO the visible text.
   - Do NOT use markdown code blocks.

[RAW DRAFT]:
{medical_draft}

[FINAL REPORT]:
"""
        
        # Disable LoRA to leverage base MedGemma reasoning for logical structuring
        try:
            adapter_context = self.model.llm.disable_adapter()
        except AttributeError:
            adapter_context = nullcontext()

        with adapter_context:
            with torch.amp.autocast('cuda', dtype=dtype):
                final_ids = self.model.generate(
                    p_img=path_tensor, 
                    m_img=mri_tensor, 
                    text=editor_prompt, 
                    max_new_tokens=900,  
                    repetition_penalty=1.15,
                    # 🎯 Critical setting: Disable sampling to prevent recursive hallucination loops
                    do_sample=False  
                )
                
        final_full_response = self.model.tokenizer.decode(final_ids[0], skip_special_tokens=True)
        
        del final_ids, mri_tensor, path_tensor
        torch.cuda.empty_cache()
        gc.collect()

        if "[FINAL REPORT]:" in final_full_response:
            final_polished_plan = final_full_response.split("[FINAL REPORT]:")[-1].strip()
        else:
            final_polished_plan = final_full_response.strip()
        
        final_polished_plan = re.split(r'(?i)\n\s*---\s*Internal Reasoning', final_polished_plan)[0]
        final_polished_plan = re.split(r'(?i)\n\s*\[FINAL ACADEMIC REPORT END\]', final_polished_plan)[0]

        return self._format_for_frontend(final_polished_plan)

    def _format_for_frontend(self, raw_text):
        """Converts the raw markdown text into structured JSON for the Next.js UI."""
        import re
        sections = []
        
        pattern = r'(?im)(?:^|\n)\s*###\s*(Diagnosis|Surgical Plan|Targeted Therapy)\s*:?\s*'
        parts = re.split(pattern, raw_text)
        
        if len(parts) <= 1:
            return [{"icon": "diagnosis", "title": "Comprehensive Plan", "content": raw_text.strip()}]
            
        for i in range(1, len(parts), 2):
            header = parts[i].strip().title()
            content = parts[i+1].strip()
            content = re.sub(r'^[-=:\*\s]+', '', content).strip()
            
            # Map headers to UI icons dynamically
            icon = "warning"
            if "Surg" in header: icon = "surgical"
            elif "Target" in header or "Pharm" in header: icon = "pharmacotherapy"
            elif "Diag" in header: icon = "diagnosis"
            
            if content and len(content) > 10: 
                sections.append({"icon": icon, "title": header, "content": content})
                
        if not sections:
            return [{"icon": "diagnosis", "title": "Clinical Summary", "content": raw_text.strip()}]
            
        return sections