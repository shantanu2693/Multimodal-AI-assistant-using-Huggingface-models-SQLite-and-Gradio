import torch

def get_device():
    if torch.backends.mps.is_available():
        print("Using Apple GPU")    
        device = "mps"
    elif torch.cuda.is_available():
        print("Using CUDA")    
        device = "cuda"
    else:
        print("Using CPU")
        device = "cpu"
    return device


