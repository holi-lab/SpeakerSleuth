
import os
import torch
import librosa
import numpy as np
from PIL import Image

def process_mm_info(messages, use_audio_in_video=True):
    audios = []
    images = []
    videos = []
    
    for message in messages:
        if "content" not in message:
            continue
            
        content = message["content"]
        if isinstance(content, str):
            continue
            
        for block in content:
            if block["type"] == "audio":
                audio_path = block["audio"]
                if os.path.exists(audio_path):
                    # The processor takes a list of 16 kHz waveforms
                    try:
                        y, sr = librosa.load(audio_path, sr=16000)
                        audios.append(y)
                    except Exception as e:
                        print(f"Error loading audio {audio_path}: {e}")
                else:
                    print(f"Warning: Audio file not found: {audio_path}")
                    
            elif block["type"] == "image":
                image_path = block["image"]
                if os.path.exists(image_path):
                    try:
                        images.append(Image.open(image_path).convert("RGB"))
                    except Exception as e:
                        print(f"Error loading image {image_path}: {e}")
                else:
                    print(f"Warning: Image file not found: {image_path}")
                    
            elif block["type"] == "video":
                # Video inputs are not used
                pass

    return (audios if audios else None, 
            images if images else None, 
            videos if videos else None)
