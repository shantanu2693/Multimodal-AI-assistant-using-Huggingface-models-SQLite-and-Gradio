import os
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer, BitsAndBytesConfig
import gradio as gr
import torch

from models import *
from devicemap import get_device

MAX_NEW_TOKENS = 256
load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
login(token=HF_TOKEN)

# Check for GPU:
device = get_device()

dummy_messages = [
    {
        "role": "user",
        "content": "Tell me a joke about astronauts"
    }
]

#Instantiate Tokenizer

tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token

#Instantiate Model

model = AutoModelForCausalLM.from_pretrained(LLAMA, device_map=device)
prompt = tokenizer.apply_chat_template(dummy_messages, return_tensors="pt", add_generation_prompt=True)
prompt = prompt.to(device)
streamer = TextStreamer(tokenizer)

#Generate output

output = model.generate(**prompt, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS)
print(output)

gr.Interface()













