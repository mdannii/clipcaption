import torch
from torch import nn
from tqdm import tqdm
import evaluate
import mlflow
import re

def normalize_text(text):
    """Lowercase, strip, and remove extra spaces."""
    return re.sub(r'\s+', ' ', text.strip().lower())

class CLIPCaptioningTrainer:
    def __init__(self, model, train_loader, val_loader, device, use_amp=False):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        self.criterion = nn.CrossEntropyLoss(ignore_index=model.tokenizer.pad_token_id or 0)
        self.use_amp = use_amp
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda')

        # Metrics
        self.bleu = evaluate.load("bleu")
        self.meteor = evaluate.load("meteor")

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in tqdm(self.train_loader, desc="Training"):
            pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(self.device, non_blocking=True)

            bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
            bos_tokens = torch.full((input_ids.size(0), 1), bos_token_id, device=self.device)
            teacher_input = torch.cat([bos_tokens, input_ids], dim=1)
            teacher_attention = torch.cat([torch.ones_like(bos_tokens), attention_mask], dim=1)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast(device_type='cuda'):
                    outputs = self.model(pixel_values, teacher_input, teacher_attention)
                    logits = outputs[:, :-1, :].contiguous()
                    labels = teacher_input[:, 1:].contiguous()
                    loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(pixel_values, teacher_input, teacher_attention)
                logits = outputs[:, :-1, :].contiguous()
                labels = teacher_input[:, 1:].contiguous()
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(self.train_loader)
        mlflow.log_metric("train_loss", avg_loss)
        return avg_loss

    def validate(self, validation_mode='fast_generation'):
        if validation_mode == 'fast_generation':
            return self.validate_fast_generation()
        elif validation_mode == 'teacher_forcing':
            return self.validate_teacher_forcing()
        else:
            return self.validate_full_generation()

    def validate_fast_generation(self):
        """Fast generation validation with batch processing and repetition prevention"""
        self.model.eval()
        total_loss = 0
        predictions = []
        references = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Fast Generation Validation"):
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Calculate loss using teacher forcing (same as training)
                bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
                batch_size = input_ids.size(0)
                bos_tokens = torch.full((batch_size, 1), bos_token_id, device=self.device)
                
                teacher_input = torch.cat([bos_tokens, input_ids], dim=1)
                teacher_attention = torch.cat([torch.ones_like(bos_tokens), attention_mask], dim=1)
                
                outputs = self.model(pixel_values, teacher_input, teacher_attention)
                logits = outputs[:, :-1, :].contiguous()
                labels = teacher_input[:, 1:].contiguous()
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss += loss.item()

                # FAST batch generation with repetition prevention
                batch_captions = self.generate_captions_fast_batch(pixel_values, max_length=15)
                
                for i, caption in enumerate(batch_captions):
                    predictions.append(normalize_text(caption))
                    references.append([normalize_text(batch['caption'][i])])

        avg_loss = total_loss / len(self.val_loader)
    
        # Calculate metrics
        try:
            bleu_score = self.bleu.compute(predictions=predictions, references=references)["bleu"]
        except Exception as e:
            print(f"BLEU computation failed: {e}")
            bleu_score = 0.0
            
        try:
            meteor_refs = [ref[0] for ref in references]
            meteor_score = self.meteor.compute(predictions=predictions, references=meteor_refs)["meteor"]
        except Exception as e:
            print(f"METEOR computation failed: {e}")
            meteor_score = 0.0

        mlflow.log_metric("val_loss", avg_loss)
        mlflow.log_metric("bleu", bleu_score)
        mlflow.log_metric("meteor", meteor_score)

        return avg_loss, bleu_score, meteor_score



    def validate_teacher_forcing(self):
        """Fast teacher forcing validation for quick monitoring"""
        self.model.eval()
        total_loss = 0
        predictions = []
        references = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Teacher Forcing Validation"):
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Teacher forcing setup
                bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
                batch_size = input_ids.size(0)
                bos_tokens = torch.full((batch_size, 1), bos_token_id, device=self.device)
                
                teacher_input = torch.cat([bos_tokens, input_ids], dim=1)
                teacher_attention = torch.cat([torch.ones_like(bos_tokens), attention_mask], dim=1)
                
                outputs = self.model(pixel_values, teacher_input, teacher_attention)

                # Calculate loss
                logits = outputs[:, :-1, :].contiguous()
                labels = teacher_input[:, 1:].contiguous()
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss += loss.item()

                # Teacher forcing predictions (fast but may have repetition)
                predicted_ids = torch.argmax(logits, dim=-1)
                
                for i in range(batch_size):
                    pred_tokens = predicted_ids[i]
                    label_tokens = labels[i]
                    
                    # Remove padding
                    valid_mask = (label_tokens != self.model.tokenizer.pad_token_id)
                    valid_pred_tokens = pred_tokens[valid_mask]
                    
                    pred_text = self.model.tokenizer.decode(valid_pred_tokens, skip_special_tokens=True)
                    predictions.append(pred_text)
                    references.append([batch['caption'][i]])

        avg_loss = total_loss / len(self.val_loader)
        
        # Calculate metrics
        try:
            bleu_score = self.bleu.compute(predictions=predictions, references=references)["bleu"]
        except:
            bleu_score = 0.0
            
        try:
            meteor_refs = [ref[0] for ref in references]
            meteor_score = self.meteor.compute(predictions=predictions, references=meteor_refs)["meteor"]
        except:
            meteor_score = 0.0

        mlflow.log_metric("val_loss_tf", avg_loss)
        mlflow.log_metric("bleu_tf", bleu_score)
        mlflow.log_metric("meteor_tf", meteor_score)

        return avg_loss, bleu_score, meteor_score

    def validate_full_generation(self):
        """Your original validation method - most accurate but slowest"""
        self.model.eval()
        total_loss = 0
        predictions = []
        references = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Full Generation Validation"):
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Calculate loss
                bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
                batch_size = input_ids.size(0)
                bos_tokens = torch.full((batch_size, 1), bos_token_id, device=self.device)
                
                teacher_input = torch.cat([bos_tokens, input_ids], dim=1)
                teacher_attention = torch.cat([torch.ones_like(bos_tokens), attention_mask], dim=1)
                
                outputs = self.model(pixel_values, teacher_input, teacher_attention)
                logits = outputs[:, :-1, :].contiguous()
                labels = teacher_input[:, 1:].contiguous()
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss += loss.item()

                # Individual generation (your original method)
                for i in range(batch_size):
                    pred_caption = self.generate_caption(
                        pixel_values[i:i+1], 
                        max_length=20,
                        temperature=0.7,
                        repetition_penalty=1.2
                    )
                    predictions.append(pred_caption)
                    references.append([batch['caption'][i]])

        avg_loss = total_loss / len(self.val_loader)
        
        # Calculate metrics
        try:
            bleu_score = self.bleu.compute(predictions=predictions, references=references)["bleu"]
        except:
            bleu_score = 0.0
            
        try:
            meteor_refs = [ref[0] for ref in references]
            meteor_score = self.meteor.compute(predictions=predictions, references=meteor_refs)["meteor"]
        except:
            meteor_score = 0.0

        mlflow.log_metric("val_loss_gen", avg_loss)
        mlflow.log_metric("bleu_gen", bleu_score)
        mlflow.log_metric("meteor_gen", meteor_score)

        return avg_loss, bleu_score, meteor_score

    def generate_captions_fast_batch(self, pixel_values, max_length=15):
        """Generate captions for entire batch simultaneously - MUCH faster"""
        self.model.eval()
        batch_size = pixel_values.size(0)
        
        bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
        eos_token_id = self.model.tokenizer.eos_token_id or self.model.tokenizer.sep_token_id
        pad_token_id = self.model.tokenizer.pad_token_id or eos_token_id
        
        # Start all sequences with BOS token
        input_ids = torch.full((batch_size, 1), bos_token_id, device=self.device)
        attention_mask = torch.ones_like(input_ids, device=self.device)
        
        # Track which sequences are finished
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        
        # Track last two tokens for repetition detection
        last_tokens = torch.full((batch_size, 2), -1, device=self.device)
        
        with torch.no_grad():
            for step in range(max_length):
                if finished.all():
                    break
                    
                outputs = self.model(pixel_values, input_ids, attention_mask)
                next_token_logits = outputs[:, -1, :]
                
                # Prevent repetition by reducing probability of repeated tokens
                if step >= 2:
                    for b in range(batch_size):
                        if not finished[b]:
                            # If last two tokens are the same, heavily penalize that token
                            if last_tokens[b, 0] == last_tokens[b, 1] and last_tokens[b, 0] != -1:
                                next_token_logits[b, last_tokens[b, 0]] *= 0.1
                            
                            # Also penalize very recent tokens
                            recent_tokens = input_ids[b, -min(4, input_ids.size(1)):].unique()
                            for token in recent_tokens:
                                if token not in [bos_token_id, pad_token_id]:
                                    next_token_logits[b, token] *= 0.8
                
                # Greedy decoding (deterministic and fast)
                next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Update last_tokens tracking
                if step >= 1:
                    last_tokens[:, 1] = last_tokens[:, 0]
                last_tokens[:, 0] = next_token_ids.squeeze()
                
                # Mark finished sequences
                newly_finished = (next_token_ids.squeeze() == eos_token_id)
                finished |= newly_finished
                
                # Don't add tokens to finished sequences
                next_token_ids[finished] = pad_token_id
                
                input_ids = torch.cat([input_ids, next_token_ids], dim=1)
                attention_mask = torch.cat([
                    attention_mask, 
                    (~finished).unsqueeze(1).long()
                ], dim=1)
        
        # Decode all captions
        captions = []
        for i in range(batch_size):
            # Remove BOS token and decode
            tokens = input_ids[i, 1:].tolist()
            
            # Remove tokens after EOS or padding
            clean_tokens = []
            for token in tokens:
                if token == eos_token_id or token == pad_token_id:
                    break
                clean_tokens.append(token)
            
            caption = self.model.tokenizer.decode(clean_tokens, skip_special_tokens=True)
            captions.append(caption.strip())
        
        return captions
    
    def generate_caption(self, pixel_values, max_length=30, temperature=1.0, repetition_penalty=1.0):
        """Your original generate_caption method (kept for compatibility)"""
        self.model.eval()
        
        bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
        eos_token_id = self.model.tokenizer.eos_token_id or self.model.tokenizer.sep_token_id
        pad_token_id = self.model.tokenizer.pad_token_id or eos_token_id
        
        # Start with BOS token
        input_ids = torch.tensor([[bos_token_id]], device=self.device)
        attention_mask = torch.ones_like(input_ids, device=self.device)
        
        generated_tokens = []
        
        with torch.no_grad():
            for step in range(max_length):
                outputs = self.model(pixel_values, input_ids, attention_mask)
                next_token_logits = outputs[:, -1, :] / temperature
                
                # Apply repetition penalty
                if repetition_penalty != 1.0 and len(generated_tokens) > 0:
                    for token_id in set(generated_tokens):
                        next_token_logits[0, token_id] /= repetition_penalty
                
                # Sample next token
                next_token_probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(next_token_probs, num_samples=1)
                
                # Stop if EOS token is generated
                if next_token_id.item() == eos_token_id:
                    break
                    
                # Stop if we're repeating the same token too much
                if len(generated_tokens) >= 3:
                    if generated_tokens[-1] == generated_tokens[-2] == generated_tokens[-3] == next_token_id.item():
                        break
                
                generated_tokens.append(next_token_id.item())
                input_ids = torch.cat([input_ids, next_token_id], dim=1)
                attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=self.device)], dim=1)
        
        # Decode the generated caption
        caption = self.model.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return caption.strip()

    def generate_caption_fast(self, pixel_values, max_length=15):
        """Fast single caption generation with repetition prevention"""
        self.model.eval()
        
        bos_token_id = self.model.tokenizer.bos_token_id or self.model.tokenizer.cls_token_id
        eos_token_id = self.model.tokenizer.eos_token_id or self.model.tokenizer.sep_token_id
        
        input_ids = torch.tensor([[bos_token_id]], device=self.device)
        attention_mask = torch.ones_like(input_ids, device=self.device)
        
        generated_tokens = []
        
        with torch.no_grad():
            for step in range(max_length):
                outputs = self.model(pixel_values, input_ids, attention_mask)
                next_token_logits = outputs[:, -1, :]
                
                # Repetition prevention
                if len(generated_tokens) >= 2:
                    # Heavy penalty for immediate repetition
                    if generated_tokens[-1] == generated_tokens[-2]:
                        next_token_logits[0, generated_tokens[-1]] *= 0.1
                
                # Penalty for recent tokens (less aggressive)
                if len(generated_tokens) >= 1:
                    for i in range(max(0, len(generated_tokens) - 3), len(generated_tokens)):
                        next_token_logits[0, generated_tokens[i]] *= 0.8
                
                # Greedy decoding
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                if next_token_id.item() == eos_token_id:
                    break
                
                # Additional repetition check (fallback)
                if (len(generated_tokens) >= 3 and 
                    generated_tokens[-1] == generated_tokens[-2] == generated_tokens[-3] == next_token_id.item()):
                    break
                
                generated_tokens.append(next_token_id.item())
                input_ids = torch.cat([input_ids, next_token_id], dim=1)
                attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=self.device)], dim=1)
        
        caption = self.model.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return caption.strip()

    def train_with_smart_validation(self, epochs, validation_strategy='hybrid'):
        """
        Training loop with smart validation strategy
        
        validation_strategy options:
        - 'fast_generation': Always use fast batch generation
        - 'teacher_forcing': Always use teacher forcing (fastest)
        - 'hybrid': Mix of fast generation + periodic full validation
        - 'full_generation': Always use full generation (slowest)
        """
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Training
            train_loss = self.train_epoch()
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validation based on strategy
            if validation_strategy == 'fast_generation':
                val_loss, bleu, meteor = self.validate('fast_generation')
                print(f"Val Loss: {val_loss:.4f}, BLEU: {bleu:.4f}, METEOR: {meteor:.4f}")
                
            elif validation_strategy == 'teacher_forcing':
                val_loss, bleu, meteor = self.validate('teacher_forcing')
                print(f"Val Loss: {val_loss:.4f}, BLEU (TF): {bleu:.4f}, METEOR (TF): {meteor:.4f}")
                
            elif validation_strategy == 'full_generation':
                val_loss, bleu, meteor = self.validate('full_generation')
                print(f"Val Loss: {val_loss:.4f}, BLEU: {bleu:.4f}, METEOR: {meteor:.4f}")
                
            elif validation_strategy == 'hybrid':
                # Fast validation every epoch
                val_loss, bleu, meteor = self.validate('fast_generation')
                print(f"Val Loss: {val_loss:.4f}, BLEU: {bleu:.4f}, METEOR: {meteor:.4f}")
                
                # Full validation every 5 epochs
                if (epoch + 1) % 5 == 0:
                    print("Running detailed validation...")
                    gen_val_loss, gen_bleu, gen_meteor = self.validate('full_generation')
                    print(f"Full Gen - BLEU: {gen_bleu:.4f}, METEOR: {gen_meteor:.4f}")
                
                # Final validation
                if epoch == epochs - 1:
                    print("Running final comprehensive validation...")
                    final_loss, final_bleu, final_meteor = self.validate('full_generation')
                    mlflow.log_metric("final_val_loss", final_loss)
                    mlflow.log_metric("final_bleu", final_bleu)
                    mlflow.log_metric("final_meteor", final_meteor)
                    print(f"Final Results - Loss: {final_loss:.4f}, BLEU: {final_bleu:.4f}, METEOR: {final_meteor:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # torch.save(self.model.state_dict(), 'best_model.pth')
                print(f"New best validation loss: {best_val_loss:.4f}")

    def quick_test_generation(self, num_samples=5):
        """Quick test to compare generation methods"""
        print("Testing generation methods...")
        
        # Get a small batch
        test_batch = next(iter(self.val_loader))
        pixel_values = test_batch['pixel_values'][:num_samples].to(self.device)
        captions = test_batch['caption'][:num_samples]
        
        print("\nOriginal captions:")
        for i, cap in enumerate(captions):
            print(f"{i+1}. {cap}")
        
        # Test batch generation
        print("\nFast batch generation:")
        batch_captions = self.generate_captions_fast_batch(pixel_values)
        for i, cap in enumerate(batch_captions):
            print(f"{i+1}. {cap}")
        
        # Test individual generation
        print("\nIndividual generation (slower):")
        for i in range(num_samples):
            cap = self.generate_caption_fast(pixel_values[i:i+1])
            print(f"{i+1}. {cap}")

# Usage example:
"""
# Initialize trainer
trainer = CLIPCaptioningTrainer(model, train_loader, val_loader, device)

# Quick test of generation methods
trainer.quick_test_generation()

# Training with different validation strategies:

# 1. Fast generation (recommended)
trainer.train_with_smart_validation(epochs=20, validation_strategy='fast_generation')

# 2. Hybrid approach (best balance)
trainer.train_with_smart_validation(epochs=20, validation_strategy='hybrid')

# 3. Teacher forcing (fastest)
trainer.train_with_smart_validation(epochs=20, validation_strategy='teacher_forcing')

# 4. Full generation (most accurate but slow)
trainer.train_with_smart_validation(epochs=20, validation_strategy='full_generation')

# Manual validation calls:
val_loss, bleu, meteor = trainer.validate('fast_generation')  # ~5-10 minutes
val_loss, bleu, meteor = trainer.validate('teacher_forcing')   # ~2 minutes
val_loss, bleu, meteor = trainer.validate('full_generation')   # ~1 hour
""" 