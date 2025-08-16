import matplotlib.pyplot as plt
import numpy as np
import os
import mlflow
import mlflow.pytorch
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau

from clip_captioning.model import CLIPCaptioningModel, apply_lora
from clip_captioning.dataset import COCOCaptions
from clip_captioning.trainer import CLIPCaptioningTrainer

def custom_collate_fn(batch):
    return {
        'pixel_values': torch.stack([item['pixel_values'] for item in batch]),
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'caption': [item['caption'] for item in batch],
        'indices': [item['index'] for item in batch]
    }

def main():
    mlflow.set_experiment("clip-captioning-lora")

    EPOCHS = 12
    BATCH_SIZE = 32
    LEARNING_RATE = 2e-5
    LORA_R = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.2
    EARLY_STOP_PATIENCE = 3

    data_root = "D:/captionModel/coco_dataset"
    train_image_dir = os.path.join(data_root, "train2017")
    val_image_dir = os.path.join(data_root, "val2017")
    ann_dir = os.path.join(data_root, "annotations")
    train_ann_file = os.path.join(ann_dir, "captions_train2017.json")
    val_ann_file = os.path.join(ann_dir, "captions_val2017.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model = CLIPCaptioningModel()
    base_model.clip = apply_lora(base_model.clip, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
    model = base_model.to(device)

    train_set_full = COCOCaptions(train_image_dir, train_ann_file, model.processor, model.tokenizer)
    val_set_full = COCOCaptions(val_image_dir, val_ann_file, model.processor, model.tokenizer)

    train_loader = DataLoader(
        train_set_full, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
        pin_memory=True, prefetch_factor=2, collate_fn=custom_collate_fn
    )

    val_loader = DataLoader(
        val_set_full, batch_size=BATCH_SIZE, num_workers=4,
        pin_memory=True, collate_fn=custom_collate_fn
    )

    trainer = CLIPCaptioningTrainer(model, train_loader, val_loader, device, use_amp=True)

    # Scheduler using trainer's optimizer
    scheduler = ReduceLROnPlateau(trainer.optimizer, mode="max", factor=0.5, patience=1)

    train_losses, val_losses, bleus, meteors = [], [], [], []
    best_bleu = 0
    patience_counter = 0

    with mlflow.start_run():
        mlflow.log_params({
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "mixed_precision": True
        })

        for epoch in range(EPOCHS):
            print(f"\nEpoch {epoch + 1}/{EPOCHS}")
            train_loss = trainer.train_epoch()
            val_loss, bleu, meteor = trainer.validate('fast_generation')

            scheduler.step(bleu)  # Adjust LR based on BLEU score

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("BLEU", bleu, step=epoch)
            mlflow.log_metric("METEOR", meteor, step=epoch)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            bleus.append(bleu)
            meteors.append(meteor)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"BLEU: {bleu:.4f}, METEOR: {meteor:.4f}")

            # Early stopping
            if bleu > best_bleu:
                best_bleu = bleu
                patience_counter = 0
                torch.save(model.state_dict(), "outputs/best_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print("Early stopping triggered.")
                    break

        os.makedirs("outputs", exist_ok=True)
        torch.save(model.state_dict(), "outputs/clip_captioning_model.pth")
        model.clip.save_pretrained("outputs/lora_clip_adapter")
        torch.save({
            'lora_r': LORA_R,
            'lora_alpha': LORA_ALPHA,
            'lora_dropout': LORA_DROPOUT,
            'clip_model_name': 'openai/clip-vit-base-patch32'
        }, "outputs/model_config.pth")

        # Plots
        epoch_range = range(1, len(train_losses) + 1)

        plt.figure(figsize=(8, 5))
        plt.plot(epoch_range, train_losses, label='Training Loss', marker='o')
        plt.plot(epoch_range, val_losses, label='Validation Loss', marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training vs Validation Loss Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig('loss_curve.png')
        mlflow.log_artifact('loss_curve.png')
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(epoch_range, bleus, label='BLEU', marker='o')
        plt.plot(epoch_range, meteors, label='METEOR', marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.title('BLEU and METEOR Score Trends')
        plt.legend()
        plt.grid(True)
        plt.savefig('score_trends.png')
        mlflow.log_artifact('score_trends.png')
        plt.close()

if __name__ == "__main__":
    main()
