import os
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer, BitsAndBytesConfig
import gradio as gr
import torch

from models import *
from device import get_device
from prompts import SYSTEM_PROMPT

MAX_NEW_TOKENS = 256

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
login(token=HF_TOKEN)

# Check for GPU:
device = get_device()

tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(LLAMA, device_map=device)

def to_text(content):
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content
        if isinstance(block, dict)
    )

def generate_response(message, history):
    if (history):
        history = [{"role":h["role"], "content":to_text(h["content"])} for h in history]
    else:
        history = []
    
    system_message = {"role": "system", "content": SYSTEM_PROMPT}
    messages = [system_message] + history + [{"role": "user", "content": message}]
    
    # Apply chat template
    prompt = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True, return_dict=True)
    prompt = prompt.to(device)

    # Generate output
    output = model.generate(**prompt, max_new_tokens=MAX_NEW_TOKENS)
    generated_tokens = output[0][prompt["input_ids"].shape[-1]:]

    # Decode tokens
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response

gr.ChatInterface(fn=generate_response).launch(inbrowser=True)













