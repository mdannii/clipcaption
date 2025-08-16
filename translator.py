from transformers import MarianMTModel, MarianTokenizer

class EnglishToHindiTranslator:
    def __init__(self):
        model_name = "Helsinki-NLP/opus-mt-en-hi"
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)

    def translate(self, text):
        # Prepare batch for translation
        batch = self.tokenizer([text], return_tensors="pt", padding=True, truncation=True)
        gen = self.model.generate(**batch)
        translated = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
        return translated[0]
