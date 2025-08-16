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

'''
def post_process_caption(caption):
    """
    Post-process the generated caption to remove repetitions and clean it up
    """
    # Split into words
    words = caption.split()
    
    # Remove consecutive duplicate words
    cleaned_words = []
    for word in words:
        if not cleaned_words or word != cleaned_words[-1]:
            cleaned_words.append(word)
    
    # Remove repetitive patterns
    final_words = []
    i = 0
    while i < len(cleaned_words):
        # Check for 2-word repetitions
        if i < len(cleaned_words) - 3:
            if (cleaned_words[i] == cleaned_words[i+2] and 
                cleaned_words[i+1] == cleaned_words[i+3]):
                # Skip the repetition
                i += 2
                continue
        
        final_words.append(cleaned_words[i])
        i += 1
    
    # Join and clean up
    result = ' '.join(final_words).strip()
    
    # Remove trailing incomplete sentences
    if result and not result[-1] in '.!?':
        # Find the last complete sentence
        for punct in ['.', '!', '?']:
            if punct in result:
                result = result[:result.rfind(punct) + 1]
                break
    
    return result
'''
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--use_mlflow", action="store_true", help="Load model from MLflow")
    parser.add_argument("--run_id", type=str, help="MLflow run ID (required if using --use_mlflow)")
    parser.add_argument("--max_length", type=int, default=30, help="Maximum caption length")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Repetition penalty")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p (nucleus) sampling")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load image
    try:
        image = load_image(args.image)
        print(f"Successfully loaded image: {args.image}")
    except Exception as e:
        print(f"Error loading image: {e}")
        exit(1)

    # Load model
    try:
        if args.use_mlflow:
            if not args.run_id:
                raise ValueError("You must provide --run_id when using --use_mlflow")
            model = load_model_from_mlflow(args.run_id, device)
        else:
            model = load_model_from_local(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)

    # Generate caption
    try:
        caption = infer(
            model, image, device, 
            max_length=args.max_length,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            top_k=args.top_k,
            top_p=args.top_p
        )
        print(f"\n🖼️  Generated Caption: {caption}")
    except Exception as e:
        print(f"Error generating caption: {e}")
        exit(1)

    caption_hi = hindi_translator.translate(caption)

    print("English Caption:", caption)
    print("Hindi Caption:", caption_hi)
