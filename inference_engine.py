import os
import torch
from threading import Thread
from queue import Queue
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer
)
from peft import PeftModel

class InferenceEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_loaded = False

    def load_model(self, base_model_name, adapter_dir=None, quantization="none", hf_token=None):
        """Ładuje model bazowy i opcjonalnie nakłada adapter LoRA."""
        self.is_loaded = False
        
        # Konfiguracja kwantyzacji do testów lokalnych (wykorzystuje 4bit/8bit do oszczędzania pamięci GPU)
        from transformers import BitsAndBytesConfig
        bnb_config = None
        if quantization == "4bit" and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
        elif quantization == "8bit" and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True
            )

        print(f"Inference: Ładowanie tokenizera dla {base_model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_auth_token=hf_token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Inference: Ładowanie modelu {base_model_name} na urządzenie {self.device}...")
        
        model_kwargs = {}
        if bnb_config:
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        elif torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
            model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float32

        if hf_token:
            model_kwargs["use_auth_token"] = hf_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            **model_kwargs
        )

        if adapter_dir and os.path.exists(adapter_dir):
            print(f"Inference: Nakładanie adaptera LoRA z {adapter_dir}...")
            # Sprawdzamy czy adapter_dir zawiera adapter_config.json
            if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
                model = PeftModel.from_pretrained(model, adapter_dir)
            else:
                print("Ostrzeżenie: Brak pliku adapter_config.json w folderze adaptera. Załadowano model bez adaptera.")
        
        self.model = model
        self.is_loaded = True
        print("Inference: Model załadowany pomyślnie.")
        return True

    def generate_response_stream(self, prompt, max_new_tokens=512, temperature=0.7, top_p=0.9):
        """Generuje odpowiedź strumieniowo (używając TextIteratorStreamer w wątku tła)."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise ValueError("Model nie został załadowany.")

        inputs = self.tokenizer(prompt, return_tensors="pt")
        # Przeniesienie wejścia na odpowiednie urządzenie, o ile model nie jest zmapowany automatycznie (device_map)
        if hasattr(self.model, "device"):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        else:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True if temperature > 0.0 else False,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id
        )

        # Uruchamiamy generowanie w wątku tła
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        # Zwracamy generator, z którego GUI będzie mogło czytać kolejne słowa/tokeny
        for new_text in streamer:
            yield new_text

    def unload_model(self):
        """Zwalnia model z pamięci VRAM/RAM."""
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Inference: Model został usunięty z pamięci.")
