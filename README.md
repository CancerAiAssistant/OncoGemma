<div align="center">
  
# 🧬 OncoGemma

### Multi-Modal Agentic Oncology Assistant for Precision Breast Cancer Treatment

**Developed for the Google Med-Gemma Impact Challenge 2026**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=for-the-badge&logo=pytorch&logoColor=white)]()
[![Next.js](https://img.shields.io/badge/Next.js-16-000000.svg?style=for-the-badge&logo=nextdotjs&logoColor=white)]()
[![Architecture](https://img.shields.io/badge/Architecture-Dual_Agent_LLM-8A2BE2.svg?style=for-the-badge)]()
[![MedGemma](https://img.shields.io/badge/Cognitive_Core-MedGemma_4B-FFD426.svg?style=for-the-badge&logo=google&logoColor=black)]()

*Bridging the gap between raw, unstructured multi-modal medical data and expert-level clinical consensus.*

</div>

---

## 🔬 Executive Summary

**OncoGemma** is an elite, open-source AI architecture designed to function as an autonomous **Virtual Tumor Board**. Classical medical LLMs struggle with multi-modal integration and are prone to clinical hallucinations. OncoGemma solves this by fusing orthogonal data modalities—Radiology (DICOM MRI), Histopathology (SVS Whole Slide Images), and complex Genomic profiles (MAF)—into a specialized `MedGemma-4B` backbone.

By employing a novel **Dual-Agent Cognitive Pipeline** and aggressive **Knowledge Distillation**, OncoGemma shifts the paradigm from simple text-generation to highly reliable, deterministic clinical decision support.

---

## 🌌 Core Architectural Innovations & Methodology

### 1. 🧠 Multi-Modal Orthogonal Fusion (Vision-Language Alignment)

To process gigabyte-scale medical imaging alongside genomic data, we engineered a dynamic fusion head.

* **Vision Encoders:** We integrated Google's `siglip-base-patch16-224` to independently encode macro-structures (MRI) and micro-cellular details (H&E Pathology).
* **Semantic Projection:** Custom trainable projection layers map these visual embeddings directly into the latent semantic space of the MedGemma-4B tokenizer, allowing the LLM to inherently "see" the tumor's spatial and histological context before generating text.

### 2. 🎓 Knowledge Distillation via Teacher-Student Paradigm

Training a 4B parameter model from scratch on complex oncology planning is computationally prohibitive. Instead, we utilized a programmatic distillation pipeline:

* **The Teacher (Gemini 2.5 Flash):** Prompted with rigorous academic constraints to act as a "Professor of Clinical Oncology," generating golden-standard, heavily constrained treatment plans (Surgical, Pharmacological, and Target Therapies) based on raw genomic mutations (e.g., PIK3CA, CDH1).
* **The Student (MedGemma-4B):** These high-fidelity synthetic labels were distilled into the base model via **Low-Rank Adaptation (LoRA)**.
* **Hyperparameter Strategy:** We utilized a high-rank capacity (`r=128`, `alpha=256`) explicitly targeting attention and MLP projections (`q_proj`, `v_proj`, `gate_proj`, etc.) to absorb the dense medical nomenclature without catastrophic forgetting of the base model's general medical knowledge.

### 3. ⚖️ The Dual-Agent Inference Engine (Zero-Hallucination Mechanism)

Large Language Models natively hallucinate. In clinical oncology, a hallucinated targeted therapy is fatal. To enforce absolute determinism, our inference architecture splits the cognitive load into two strictly isolated agents:

* **Phase 1: The Specialist (Fact Extraction):** Operating with the active LoRA weights, this agent analyzes the raw Multi-Modal inputs (Images + Text) and outputs a highly detailed, albeit raw, medical draft. It acts purely as a data-mining entity.
* **Phase 2: The Chief Editor (Logical Structuring):** This is where the magic happens. We **dynamically disable the LoRA adapters** (`model.llm.disable_adapter()`) to fall back on the raw, un-biased reasoning power of the base MedGemma model. By setting `do_sample=False` (Greedy Decoding) and penalizing repetitions, this agent acts as a strict compiler. It strips away conversational fluff, resolves internal contradictions, and formats the final "Tumor Board Consensus" into strictly defined headers.

### 4. 🗄️ In-Memory Gigabyte Data Processing

Handling TCGA (The Cancer Genome Atlas) data natively poses severe I/O bottlenecks. Our custom `DataProcessor` utilizes dynamic `BytesIO` buffers and strategic chunking to parse `.maf` (Mutation Annotation Format) and `.svs` files entirely in-memory. This bypasses OS-level path length restrictions and allows real-time patch extraction and Base64 encoding for the Next.js frontend without writing temporary files to disk.

---
