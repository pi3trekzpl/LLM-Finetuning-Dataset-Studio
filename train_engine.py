import os
import sys
import json
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

class ProgressCallback(TrainerCallback):
    """Callback dla Hugging Face Trainer zapisujący status treningu do pliku JSON."""
    def __init__(self, progress_file_path):
        super().__init__()
        self.progress_file_path = progress_file_path
        self.history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            # SFTTrainer loguje informacje o stracie (loss)
            progress_data = {
                "step": state.global_step,
                "max_steps": state.max_steps,
                "epoch": round(state.epoch or 0, 4),
                "learning_rate": logs.get("learning_rate", 0.0),
                "loss": logs.get("loss", 0.0),
                "eval_loss": logs.get("eval_loss", None),
                "epoch_history": self.history
            }
            
            # Dodajemy wpis loss do historii, jeśli istnieje
            if "loss" in logs:
                self.history.append({
                    "step": state.global_step,
                    "epoch": round(state.epoch or 0, 4),
                    "loss": logs["loss"],
                    "learning_rate": logs["learning_rate"]
                })
                progress_data["history"] = self.history

            # Zapisujemy do pliku tymczasowego
            try:
                with open(self.progress_file_path, "w", encoding="utf-8") as f:
                    json.dump(progress_data, f, indent=4)
            except Exception as e:
                print(f"[Callback Error] Nie można zapisać pliku postępu: {e}")

def format_prompts(batch, format_type):
    """Formatuje wiersze datasetu w zależności od wybranego formatu."""
    texts = []
    
    if format_type == "alpaca":
        for instruction, input_text, output in zip(batch.get("instruction", []), batch.get("input", []), batch.get("output", [])):
            if input_text and str(input_text).strip() != "":
                text = (
                    "Below is an instruction that describes a task, paired with an input that provides further context. "
                    "Write a response that appropriately completes the request.\n\n"
                    f"### Instruction:\n{instruction}\n\n"
                    f"### Input:\n{input_text}\n\n"
                    f"### Response:\n{output}"
                )
            else:
                text = (
                    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
                    f"### Instruction:\n{instruction}\n\n"
                    f"### Response:\n{output}"
                )
            texts.append(text)
            
    elif format_type == "chatml":
        for prompt, response in zip(batch.get("prompt", []), batch.get("response", [])):
            text = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n{response}<|im_end|>"
            )
            texts.append(text)
            
    else:
        # Domyślny format, jeśli dane mają tylko kolumnę 'text'
        for text in batch.get("text", []):
            texts.append(str(text))
            
    return {"text": texts}

def main():
    parser = argparse.ArgumentParser(description="Training engine for LLM fine-tuning")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON configuration file")
    parser.add_argument("--progress", type=str, required=True, help="Path to save progress.json file")
    args = parser.parse_args()

    # Wczytanie konfiguracji
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    model_name = config["model_name"]
    hf_token = config.get("hf_token", None)
    train_file = config["train_file"]
    val_file = config.get("val_file", None)
    output_dir = config["output_dir"]
    epochs = float(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 4))
    grad_accum = int(config.get("grad_accum", 1))
    learning_rate = float(config.get("lr", 2e-4))
    warmup_ratio = float(config.get("warmup_ratio", 0.03))
    use_lora = config.get("use_lora", True)
    lora_r = int(config.get("lora_r", 16))
    lora_alpha = int(config.get("lora_alpha", 32))
    lora_dropout = float(config.get("lora_dropout", 0.05))
    quantization = config.get("quantization", "none") # "none", "4bit", "8bit"
    format_type = config.get("format_type", "alpaca") # "alpaca", "chatml", "raw"

    print(f"Starting fine-tuning process for model: {model_name}")
    print(f"Quantization: {quantization}, LoRA: {use_lora}")

    if hf_token:
        # Zalogowanie do HF w środowisku
        os.environ["HF_TOKEN"] = hf_token

    # Konfiguracja kwantyzacji bitsandbytes
    bnb_config = None
    if quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
    elif quantization == "8bit":
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True
        )

    # Ustalenie urządzenia do obliczeń
    device_map = "auto" if torch.cuda.is_available() else None
    if not torch.cuda.is_available():
        print("WARNING: No CUDA GPU available! Training will run on CPU (very slow).")
        # Wyłączamy bitsandbytes na CPU
        bnb_config = None
        device_map = None

    # Loading tokenizer and base model
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Recommended for SFT

    print("Loading base model (this may take some time)...")
    model_kwargs = {}
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config
    if device_map:
        model_kwargs["device_map"] = device_map
    if hf_token:
        model_kwargs["use_auth_token"] = hf_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        **model_kwargs
    )

    # Przygotowanie modelu do treningu kwantyzowanego (QLoRA)
    if quantization in ["4bit", "8bit"]:
        model = prepare_model_for_kbit_training(model)

    # LoRA config (PEFT)
    if use_lora:
        print("Configuring LoRA adapter...")
        # Automatyczne target modules jeśli nie podano specyficznych
        target_modules = config.get("lora_target_modules", "q_proj,v_proj")
        if isinstance(target_modules, str):
            target_modules = [m.strip() for m in target_modules.split(",") if m.strip()]
            
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # Load datasets from JSONL files
    print("Loading dataset...")
    data_files = {"train": train_file}
    if val_file:
        data_files["validation"] = val_file
        
    dataset = load_dataset("json", data_files=data_files)
    
    # Format dataset columns into unified 'text' format
    print(f"Formatting data (format type: {format_type})...")
    dataset = dataset.map(
        lambda x: format_prompts(x, format_type),
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    # Parametry treningu
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        logging_steps=1,
        save_strategy="epoch",
        evaluation_strategy="epoch" if val_file else "no",
        fp16=torch.cuda.is_available(),
        bf16=False, # Zostawiamy False ze względu na stabilność, ale można zmienić na GPU Ampere+
        report_to="none" # Wyłączamy wandb/tensorboard, aby nie komplikować instalacji
    )

    # Konfiguracja SFTTrainer z biblioteki trl
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if val_file else None,
        dataset_text_field="text",
        max_seq_length=config.get("max_seq_length", 512),
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[ProgressCallback(args.progress)]
    )

    print("Starting training (SFTTrainer)...")
    trainer.train()

    # Save fine-tuned model / adapter
    print(f"Training completed successfully. Saving model to: {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Saving completed.")

if __name__ == "__main__":
    main()
