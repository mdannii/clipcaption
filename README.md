# Enhanced CLIP Captioning with Cross-Modal Attention and LoRA

This project implements an enhanced image captioning model based on OpenAI's CLIP, incorporating cross-modal attention, LoRA for efficient fine-tuning, and training on the COCO dataset. It supports generation of English captions with optional translation to Hindi, experiment tracking with MLflow, evaluation using BLEU and METEOR metrics, and a Streamlit web app for interactive inference.

## Features

- Cross-modal attention between vision and text features for improved caption generation
- LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning of CLIP
- Training with cross-entropy loss and mixed-precision (AMP) support
- Evaluation metrics: BLEU and METEOR
- Experiment tracking and model logging with MLflow
- Inference script for single or multiple images, with post-processing to handle repetitions
- Hindi translation using Helsinki-NLP/opus-mt-en-hi model
- Streamlit app for user-friendly image upload and caption generation
- Visualization of training/validation losses and metrics

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the COCO dataset (train2017, val2017 images and annotations) and place it in `D:/captionModel/coco_dataset` (or update paths in `train.py` and other scripts).

## Usage

### Training the Model

Run the training script:

```bash
python train.py
```

- This will train the model for 12 epochs (configurable) on COCO train2017.
- Logs metrics to MLflow and saves the best model to `outputs/clip_captioning_model.pth`.
- Generates loss curves and metric trends as PNG files.

### Inference on a Single Image

Generate a caption for an image:

```bash
python generate_caption.py --image path/to/image.jpg
```

Optional arguments:
- `--use_mlflow` and `--run_id <id>`: Load model from MLflow instead of local.
- `--max_length 30`: Maximum caption length.
- `--temperature 0.7`: Sampling temperature.
- `--repetition_penalty 1.2`: Penalty for repetitions.
- `--top_k 50`: Top-k sampling.
- `--top_p 0.9`: Top-p (nucleus) sampling.

This will output the English caption and its Hindi translation.

### Batch Inference on Random Validation Images

Evaluate on random COCO val2017 images and generate a table:

```bash
python generate_caption_many.py
```

- Outputs a table of ground truth vs. predicted captions (English + Hindi).
- Saves results to `outputs/random_val_captions.csv`.

### Running the Streamlit App

Launch the interactive web app:

```bash
streamlit run app.py
```

- Load the model (local or from MLflow).
- Upload an image and generate captions with customizable parameters.

## Model Architecture

- Base: CLIP (ViT-B/32)
- Enhancements: CrossModalAttention layer + linear caption head
- Fine-tuning: LoRA applied to attention projections
- Tokenizer/Processor: From CLIP

## Evaluation

During training, validation uses fast generation with BLEU and METEOR. Full generation is available but slower.

## Dependencies

See `requirements.txt` for the full list.

## Notes

- Ensure CUDA is available for GPU acceleration.
- MLflow server should be running for experiment tracking (e.g., `mlflow ui`).
- Hindi translation uses a pre-trained MarianMT model; ensure internet access for initial download.