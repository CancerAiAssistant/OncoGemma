import torch
import torch.nn as nn
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel, BitsAndBytesConfig
from collections import namedtuple

OncoOutput = namedtuple("OncoOutput", ["loss"])

class HeadWrapper(nn.Module):
    def __init__(self, original_head, skip_tokens):
        super().__init__()
        self.original_head = original_head
        self.skip_tokens = skip_tokens

    def forward(self, hidden_states):
        # Improvement: Ensure only the text portion is passed to the Head for generation
        return self.original_head(hidden_states[:, self.skip_tokens:, :])

class OncoGemma(nn.Module):
    def __init__(self, llm_path="google/medgemma-4b", mri_vision_path="google/siglip-base-patch16-224", path_vision_path="google/siglip-base-patch16-224", freeze_encoders=True):
        """
        Initializes the Multi-Modal OncoGemma Architecture.
        Note: Paths can be HuggingFace repo IDs or relative local paths.
        """
        super(OncoGemma, self).__init__()
        
        print(f"   -> Loading MRI Vision Encoder from: {mri_vision_path}")
        self.mri_vision_model = SiglipVisionModel.from_pretrained(
            mri_vision_path, 
            torch_dtype=torch.bfloat16
        )
        
        print(f"   -> Loading Pathology Vision Encoder from: {path_vision_path}")
        self.path_vision_model = SiglipVisionModel.from_pretrained(
            path_vision_path, 
            torch_dtype=torch.bfloat16
        )
        
        print(f"   -> Loading LLM Backbone from: {llm_path}")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path)
        
        # Critical tokenizer settings for Gemma family models
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if freeze_encoders:
            for param in self.mri_vision_model.parameters():
                param.requires_grad = False
            for param in self.path_vision_model.parameters():
                param.requires_grad = False

        vision_dim = self.mri_vision_model.config.hidden_size
        llm_dim = self.llm.get_input_embeddings().weight.shape[1]
        
        self.mri_proj = nn.Linear(vision_dim, llm_dim, dtype=torch.bfloat16)
        self.path_proj = nn.Linear(vision_dim, llm_dim, dtype=torch.bfloat16)
        
        # Small initial weights for stability during Knowledge Distillation (Professor LoRA)
        nn.init.normal_(self.mri_proj.weight, mean=0.0, std=0.0001)
        nn.init.zeros_(self.mri_proj.bias)
        nn.init.normal_(self.path_proj.weight, mean=0.0, std=0.0001)
        nn.init.zeros_(self.path_proj.bias)

    def forward(self, p_img, m_img, text):
        device = p_img.device
        
        with torch.no_grad():
            v_mri = self.mri_vision_model(pixel_values=m_img).last_hidden_state
            v_path = self.path_vision_model(pixel_values=p_img).last_hidden_state
            
        p_mri = self.mri_proj(v_mri)
        p_path = self.path_proj(v_path)
        
        # Increase max_length to accommodate rich Gemini-distilled responses
        text_inputs = self.tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(device)
        
        text_embeds = self.llm.get_input_embeddings()(text_inputs.input_ids)
        inputs_embeds = torch.cat([p_path, p_mri, text_embeds], dim=1)
        
        if self.training:
            inputs_embeds.requires_grad_(True)
            
        img_tokens_len = p_path.shape[1] + p_mri.shape[1] 
        batch_size = inputs_embeds.shape[0]
            
        del v_mri, v_path, p_mri, p_path, text_embeds
        
        img_attention = torch.ones((batch_size, img_tokens_len), dtype=torch.long, device=device)
        attention_mask = torch.cat([img_attention, text_inputs.attention_mask], dim=1)
        
        token_type_ids = torch.zeros_like(attention_mask)
        
        core_model = self.llm.base_model.model if hasattr(self.llm, "base_model") else self.llm
        original_head = core_model.lm_head
        
        # Head surgery to focus on text tokens
        skip_tokens = img_tokens_len - 1
        core_model.lm_head = HeadWrapper(original_head, skip_tokens)
        
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )
        
        core_model.lm_head = original_head
        
        logits = outputs.logits 
        
        # 🎯 Fix Mismatch Size Error (Dynamic smart cropper):
        # Check if the model returned logits for the entire sequence (image + text) or just text
        expected_text_len = text_inputs.input_ids.size(1)
        
        if logits.size(1) == expected_text_len + 1:
            # If HeadWrapper was not successfully bypassed by LoRA
            shift_logits = logits[:, :-1, :].contiguous()
        else:
            # If model returns logits for full sequence, slice only the text portion
            shift_logits = logits[:, img_tokens_len - 1 : -1, :].contiguous()
            
        shift_labels = text_inputs.input_ids.contiguous()
        
        # Ignore padding in loss calculation (crucial for limited data)
        shift_labels[shift_labels == self.tokenizer.pad_token_id] = -100
        
        loss_fct = nn.CrossEntropyLoss()
        # Dimensions now match exactly
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return OncoOutput(loss=loss)

    @torch.no_grad()
    def generate(self, p_img, m_img, text, max_new_tokens=1024, **kwargs): 
        device = p_img.device
        
        v_mri = self.mri_vision_model(pixel_values=m_img).last_hidden_state
        v_path = self.path_vision_model(pixel_values=p_img).last_hidden_state
        
        p_mri = self.mri_proj(v_mri)
        p_path = self.path_proj(v_path)
        
        text_inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
        text_embeds = self.llm.get_input_embeddings()(text_inputs.input_ids)
        
        inputs_embeds = torch.cat([p_path, p_mri, text_embeds], dim=1)
        batch_size = inputs_embeds.shape[0]
        img_tokens_len = p_path.shape[1] + p_mri.shape[1]
        
        img_attention = torch.ones((batch_size, img_tokens_len), dtype=torch.long, device=device)
        attention_mask = torch.cat([img_attention, text_inputs.attention_mask], dim=1)

        do_sample_val = kwargs.pop('do_sample', True)
        temperature_val = kwargs.pop('temperature', 0.2)

        generated_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=do_sample_val, 
            temperature=temperature_val, 
            **kwargs
        )
        return generated_ids