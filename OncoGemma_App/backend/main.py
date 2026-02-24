"""
FastAPI Backend Server for OncoGemma
------------------------------------
Provides REST API endpoints for the Next.js Frontend.
Handles clinical data routing, memory management, and dual-agent model inference.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import uvicorn
import torch
import gc
import traceback

from DataProcessor import MedicalDataProcessor
from inference import OncoModelHandler

app = FastAPI(title="OncoGemma API", description="Multi-Modal Tumor Board AI Backend")

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    error_details = exc.errors()
    return JSONResponse(status_code=400, content={"detail": error_details, "message": "Validation Failed."})

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    full_traceback = traceback.format_exc()
    print("\n" + "🚨"*20 + "\n" + full_traceback + "\n" + "🚨"*20)
    return JSONResponse(status_code=500, content={"error": str(exc), "traceback": full_traceback})

app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_credentials=True, 
    allow_methods=["*"], 
    allow_headers=["*"],
)

# 🎯 Dynamic path resolution for open-source deployment
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CURRENT_DIR)

# Default paths (Evaluators can override these via Environment Variables)
BASE_MODEL_PATH = os.getenv("ONCOGEMMA_BASE_MODEL", os.path.join(REPO_ROOT, "assets", "MedGemma_4B"))
LORA_PATH = os.getenv("ONCOGEMMA_LORA_WEIGHTS", os.path.join(REPO_ROOT, "OncoGemma_Professor_v1.pt"))

# Initialize the Dual-Agent Model Handler globally
model_handler = OncoModelHandler(base_model_path=BASE_MODEL_PATH, lora_weights_path=LORA_PATH)

@app.post("/analyze")
async def analyze(request: Request):
    print("\n" + "="*50)
    print("🌐 [API] NEW ANALYSIS REQUEST RECEIVED FROM FRONTEND")
    print("="*50)
    
    try:
        form_data = await request.form()
        local_path = str(form_data.get("local_path", "")).strip()
        other_info = str(form_data.get("other_info", "")).strip()
        
        print(f"📁 Target Local Path: {local_path}")
        if not os.path.isdir(local_path):
            raise ValueError(f"Directory not found on server: {local_path}")
        
        # Strict Memory Management for Heavy Inference
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        print("⚙️ Initiating Data Processor...")
        processor = MedicalDataProcessor(base_folder=local_path, other_info=other_info)
        mri_tensor, path_tensor, final_prompt, mri_b64, path_b64, clinical_text = processor.process_all()
        
        print("🧠 Running Dual-Agent Inference Engine...")
        structured_output = model_handler.generate_plan(mri_tensor, path_tensor, final_prompt)
        
        print("✅ Request Processed Successfully.")
        return {
            "output": structured_output,
            "images": {"mri": mri_b64, "pathology": path_b64},
            "clinical_data": clinical_text
        }
        
    except Exception as e:
        print("❌ ERROR DURING ANALYSIS PIPELINE")
        raise e

if __name__ == "__main__":
    print("🚀 Starting OncoGemma Backend Server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)