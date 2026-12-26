---
base_model: microsoft/Phi-4-mini-instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - qlora
  - medical-coding
  - icd-10-cm
  - transformers
  - peft
---

# FiscaAI V2 Top-1000 (Phi-4-mini-instruct QLoRA Adapter)

Adapter LoRA untuk **microsoft/Phi-4-mini-instruct** yang dilatih pada dataset sintetis de-leaked `FiscaAI/synth-ehr-icd10cm-prompt` (top-1.000 kode ICD-10-CM) dengan 3 tugas SFT (`case2codes`, `codes2case`, `case2expl`).

## Ringkasan Pelatihan

| Item | Nilai |
|---|---|
| Base model | `microsoft/Phi-4-mini-instruct` (3.8B) |
| Dataset | `FiscaAI/synth-ehr-icd10cm-prompt` (de-leaked, top-1.000 kode ICD-10-CM) |
| Label space | 1.000 kode penuh |
| Split | train 63.341 / val 13.574 / test 13.574 (stratified per kode) |
| Kuantisasi | 4-bit NF4 + double quant + bf16 |
| LoRA | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| Target modules | `gate_up_proj`, `o_proj`, `qkv_proj`, `down_proj` |
| Training | 1 epoch, `lr=2e-4`, effective batch size 16, `max_len=512` |
| Ukuran adapter | ~88,0 MB (`adapter_model.safetensors`) |
| Step akhir | 11.877 (epoch 1.0, `eval_loss=0.2814`) |

## Hasil Evaluasi (Test Top-1000, n = 13.574)

| Metrik | Nilai |
|---|---|
| Exact Match | **92,68%** (95% CI [92,24%, 93,13%]) |
| Category (3-char) | 97,89% (95% CI [97,64%, 98,11%]) |
| Chapter (1-char) | 99,34% (95% CI [99,20%, 99,48%]) |
| F1-micro | 0,927 |
| F1-macro | 0,900 |
| Parse Failure | 0,0% |
| Valid Ontology Rate | 99,96% |

## Cara Memakai

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "microsoft/Phi-4-mini-instruct"  # atau "models/Phi-4-mini-instruct-medic"
ADAPTER = "medical-coding-llm-fiscaai-phi4_revised_v2_top1000"

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", trust_remote_code=False
)
model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
model.eval()

case = "Patient presents with acute sore throat, fever, and tonsillar exudates."
prompt = f"Assign the correct ICD or CPT medical code for this case:\n{case}\nCode:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

> Bobot base model **tidak** disertakan di repositori ini. Unduh `microsoft/Phi-4-mini-instruct` dari Hugging Face (atau gunakan `download_model.py`).
