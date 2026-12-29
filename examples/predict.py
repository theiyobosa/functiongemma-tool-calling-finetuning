"""One local inference example using FunctionGemma and a verified LoRA adapter.
Never executes functions. Access to the gated base model is required.
"""
import argparse, json, os, sys
from getpass import getpass
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_eval import DEV_PROMPT, predicted

BASE = "google/functiongemma-270m-it"
REVISION = "39eccb091651513a5dfb56892d3714c1b5b8276c"
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Local adapter directory or Hugging Face model repo ID")
    p.add_argument("--subfolder", default=None, help="experimental-v2 for the repaired model")
    p.add_argument("--question", default="Count emails for yesterday.")
    p.add_argument("--device", choices=["cpu","cuda","mps"], default="cpu")
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from huggingface_hub import get_token
    hf_token = os.environ.get("HF_TOKEN") or get_token() or getpass("Hugging Face token: ")
    base_token = os.environ.get("BASE_HF_TOKEN") or hf_token
    tools = [{"type":"function","function":{"name":"count_emails","description":"Count emails received on a given day","parameters":{"type":"object","properties":{"day":{"type":"string","enum":["today","yesterday"]}},"required":["day"],"additionalProperties":False}}}]
    messages = [{"role":"developer","content":DEV_PROMPT},{"role":"user","content":a.question}]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, token=base_token)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.float32, token=base_token)
    kwargs = {"subfolder":a.subfolder} if a.subfolder else {}
    model = PeftModel.from_pretrained(base, a.adapter, token=hf_token, **kwargs).to(a.device).eval()
    inputs = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False)
    route, calls = predicted(raw)
    print(json.dumps({"route":route,"calls":calls,"raw_output":raw}, indent=2))
    print("No tools were executed.")
if __name__ == "__main__":
    main()
