import os
import re
import torch
import mlflow.pytorch
from PIL import Image
from transformers import CLIPTokenizer, CLIPProcessor
from clip_captioning.model import CLIPCaptioningModel, apply_lora

from translator import EnglishToHindiTranslator

hindi_translator = EnglishToHindiTranslator()

def load_image(image_path):
    return Image.open(image_path).convert("RGB")

def infer(model, image, device, max_length=30, temperature=0.6, repetition_penalty=1.5, top_k=50, top_p=0.9):
    """
    Improved inference function with better repetition handling
    """
    model.eval()
    model.to(device)

    # Get special tokens
    bos_token_id = model.tokenizer.bos_token_id or model.tokenizer.cls_token_id
    eos_token_id = model.tokenizer.eos_token_id or model.tokenizer.sep_token_id
    pad_token_id = model.tokenizer.pad_token_id or eos_token_id

    # Process image
    inputs = model.processor(images=image, return_tensors="pt").to(device)
    
    # Start with BOS token
    input_ids = torch.tensor([[bos_token_id]], device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    
    generated_tokens = []
    repetition_count = {}  # Track token repetitions
    
    with torch.no_grad():
        for step in range(max_length):
            outputs = model(inputs['pixel_values'], input_ids, attention_mask)
            next_token_logits = outputs[:, -1, :].clone()
            
            # Apply temperature
            next_token_logits = next_token_logits / temperature
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id, count in repetition_count.items():
                    penalty = repetition_penalty ** count
                    next_token_logits[0, token_id] = next_token_logits[0, token_id] / penalty
            
            # Apply top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits.fill_(-float('inf'))
                next_token_logits.scatter_(1, top_k_indices, top_k_logits)
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_token_logits[:, indices_to_remove] = -float('inf')
            
            # Sample next token
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1)
            next_token = next_token_id.item()
            
            # Check for stopping conditions
            if next_token == eos_token_id or next_token == pad_token_id:
                break
            
            # Break if we're generating the same token repeatedly
            if len(generated_tokens) >= 2 and all(t == next_token for t in generated_tokens[-2:]):
                break
                
            # Check for sentence-ending punctuation patterns
            if len(generated_tokens) > 0:
                current_text = model.tokenizer.decode(generated_tokens + [next_token], skip_special_tokens=True)
                if current_text.strip().endswith(('.', '!', '?')):
                    generated_tokens.append(next_token)
                    break
            
            # Update repetition tracking
            repetition_count[next_token] = repetition_count.get(next_token, 0) + 1
            
            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, next_token_id], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=device)], dim=1)

    # Decode the generated caption
    caption = model.tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    # Post-process to remove obvious repetitions
    caption = post_process_caption(caption)
    
    return caption


def post_process_caption(caption):
    words = caption.split()
    cleaned_words = []
    for i, word in enumerate(words):
        if not cleaned_words or word != cleaned_words[-1]:
            cleaned_words.append(word)
    result = ' '.join(cleaned_words).strip()
    result = re.sub(r'\s+([.,!?])', r'\1', result)  # Remove space before punctuation
    result = result[0].upper() + result[1:] if result else result  # Capitalize first letter
    if result and result[-1] not in '.!?':
        result += '.'  # Ensure sentence ends with punctuation
    return result

def load_model_from_local(device):
    print("Loading model from local path...")
    
    # Load model configuration
    if os.path.exists("outputs/model_config.pth"):
        config = torch.load("outputs/model_config.pth", map_location=device)
        print(f"Loaded config: {config}")
    else:
        # Default config matching your updated training parameters
        config = {
            'lora_r': 64,
            'lora_alpha': 128,
            'lora_dropout': 0.1,
            'clip_model_name': 'openai/clip-vit-base-patch32'
        }
        print("Using default config")

    # Create base model
    base_model = CLIPCaptioningModel()
    
    # Apply LoRA with the same configuration used during training
    base_model.clip = apply_lora(
        base_model.clip, 
        r=config['lora_r'], 
        alpha=config['lora_alpha'], 
        dropout=config['lora_dropout']
    )
    
    model = base_model.to(device)
    
    # Load the complete model state dict
    if os.path.exists("outputs/clip_captioning_model.pth"):
        state_dict = torch.load("outputs/clip_captioning_model.pth", map_location=device)
        model.load_state_dict(state_dict)
        print("Successfully loaded model weights!")
    else:
        raise FileNotFoundError("Model weights file not found at outputs/clip_captioning_model.pth")
    
    model.eval()
    return model

def load_model_from_mlflow(run_id, device):
    print(f"Loading model from MLflow run ID: {run_id}")
    model_uri = f"runs:/{run_id}/final_model"
    model = mlflow.pytorch.load_model(model_uri, map_location=device)
    return model


import random
import json
import pandas as pd

def evaluate_random_val_images_table(val_image_dir, val_ann_file, model, device, num_samples=50):
    """
    Pick random images from val2017, return table with GT and predicted captions.
    """
    # Load COCO annotations
    with open(val_ann_file, "r") as f:
        coco_data = json.load(f)

    # Map image_id -> file_name
    image_id_to_filename = {img["id"]: img["file_name"] for img in coco_data["images"]}

    # Map image_id -> list of captions
    image_id_to_captions = {}
    for ann in coco_data["annotations"]:
        image_id_to_captions.setdefault(ann["image_id"], []).append(ann["caption"])

    # Pick random image IDs
    sampled_image_ids = random.sample(list(image_id_to_filename.keys()), num_samples)

    rows = []
    for img_id in sampled_image_ids:
        img_filename = image_id_to_filename[img_id]
        img_path = os.path.join(val_image_dir, img_filename)

        # Ground truth captions (take first one for display)
        gt_caption = image_id_to_captions[img_id][0]

        # Generate caption
        image = load_image(img_path)
        gen_caption = infer(model, image, device)

        caption_hi = hindi_translator.translate(gen_caption)


        rows.append({
            "Image": img_filename,
            "Ground Truth Caption": gt_caption,
            "Predicted Caption": gen_caption,
            "Hindi Caption": caption_hi
        })

    # Create DataFrame
    df = pd.DataFrame(rows)

    # Print table
    print(df.to_string(index=False))

    return df


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_from_local(device)

    val_image_dir = "D:/captionModel/coco_dataset/val2017"
    val_ann_file = "D:/captionModel/coco_dataset/annotations/captions_val2017.json"

    df_results = evaluate_random_val_images_table(val_image_dir, val_ann_file, model, device, num_samples=50)

    # Optionally save to CSV
    df_results.to_csv("outputs/random_val_captions.csv", index=False)





