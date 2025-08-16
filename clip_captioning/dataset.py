import os
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
import torch

class COCOCaptions(Dataset):
    def __init__(self, image_dir, annotation_file, processor, tokenizer, max_length=76):  # Reduced to 76 to allow for BOS token
        self.image_dir = image_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.coco = COCO(annotation_file)
        self.image_ids = list(self.coco.imgs.keys())
        
        # Ensure we have proper special tokens
        if self.tokenizer.eos_token_id is None:
            self.tokenizer.eos_token_id = self.tokenizer.sep_token_id
        if self.tokenizer.bos_token_id is None:
            self.tokenizer.bos_token_id = self.tokenizer.cls_token_id
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)
        caption = anns[0]['caption'].strip()

        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.image_dir, image_info['file_name'])
        image = Image.open(image_path).convert("RGB")

        # Process image
        image_input = self.processor(images=image, return_tensors="pt")
        pixel_values = image_input['pixel_values'].squeeze(0)

        # Process caption - add EOS token for proper sequence ending
        caption_with_eos = caption + " " + self.tokenizer.eos_token
        
        text_input = self.tokenizer(
            caption_with_eos,
            return_tensors="pt",
            padding='max_length',
            truncation=True,
            max_length=self.max_length
        )
        input_ids = text_input.input_ids.squeeze(0)
        attention_mask = text_input.attention_mask.squeeze(0)

        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'caption': caption,  # Original caption without EOS for metrics
            'index': idx  # Add index for DataLoader
        }