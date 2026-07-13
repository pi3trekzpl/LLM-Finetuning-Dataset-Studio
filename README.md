# LLM Finetuning & Dataset Studio

A lightweight, modern, and high-performance Python desktop GUI application built using **CustomTkinter** to streamline the local fine-tuning (SFT) and dataset preparation of Large Language Models (LLMs). 

This tool is designed to work out-of-the-box on Windows with **NVIDIA CUDA** GPUs (fully compatible with modern architectures including RTX 30/40/50 series) using Hugging Face **Transformers**, **PEFT** (LoRA), and **TRL** (SFTTrainer).

---

## Key Features

*   **📊 Dataset Manager**:
    *   Load local **CSV**, **JSON**, and **JSONL** files.
    *   View real-time dataset statistics (row count, columns, missing values).
    *   Clean data by removing duplicate records.
    *   Interactively map columns to standard format templates (Alpaca or ChatML).
    *   Configure training/validation split percentages using an intuitive slider.
*   **⚙️ Model & Hyperparameter Settings**:
    *   Load models directly from Hugging Face or via a local directory (e.g., Llama 3, Qwen 2.5, GPT-2).
    *   Integrate Hugging Face tokens to download gated or private models.
    *   Enable **8-bit** or **4-bit (QLoRA)** quantization using `bitsandbytes` to drastically reduce VRAM usage.
    *   Set learning rate (scientific notation supported), batch size, gradient accumulation steps, epochs, and max sequence length.
    *   Fine-tune LoRA parameters: LoRA Rank ($r$), Alpha, Dropout, and specific target modules (e.g., `q_proj,v_proj`).
*   **📈 Real-time Training Monitoring**:
    *   Start and safely abort training subprocesses without freezing the GUI.
    *   Read structured subprocess console output logs in real-time.
    *   Plot optimization loss curve dynamically with an embedded **Matplotlib** chart.
*   **💬 Interactive Model Chat**:
    *   Load your base model merged with your newly trained LoRA adapter directly onto your VRAM.
    *   Simulate conversations via a modern chat interface.
    *   Supports streaming (word-by-word token generation) in a background thread for a fluid user experience.

---

## Project Structure

```text
e:\dataset\
├── app.py                  # Main GUI Application (CustomTkinter)
├── dataset_processor.py    # Data loading, cleaning, and formatting logic
├── train_engine.py         # Subprocess ML engine (TRL, PEFT, Transformers)
├── inference_engine.py     # Background thread token generation (Streaming chat)
├── sample_dataset.csv      # Sample Q&A dataset for immediate testing
└── README.md               # This README file
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.10 to 3.14** installed on your Windows machine, as well as an NVIDIA GPU with the latest drivers.

### 2. Clone or Copy the Repository
Navigate to your project directory:
```bash
cd e:\dataset
```

### 3. Install PyTorch with CUDA Support
Install the CUDA-enabled version of PyTorch corresponding to your GPU. For NVIDIA Blackwell architecture (e.g., RTX 50 series) and newer, CUDA 12.8+ is recommended:
```bash
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```
*(For other CUDA versions, adjust the index URL accordingly).*

### 4. Install Dependencies
Install the required machine learning and interface libraries:
```bash
pip install transformers peft trl accelerate datasets scikit-learn bitsandbytes customtkinter matplotlib pandas
```

---

## How to Use

### Step 1: Prepare Your Dataset
1. Open your terminal and start the application:
   ```bash
   python app.py
   ```
2. In the **Dataset Manager** tab, click **Load File** and select `sample_dataset.csv`.
3. Map the fields (e.g., Instruction to `instruction`, Input to `None`, Output to `output`).
4. Set the **Validation Split** ratio (e.g., 10%).
5. Click **Process & Prepare Dataset**.

### Step 2: Configure Fine-tuning
1. Navigate to the **Model Configuration** tab.
2. Enter the Hugging Face base model (e.g., `gpt2` for testing or `Qwen/Qwen2.5-1.5B-Instruct` for higher quality).
3. If using large models, check **4-bit (QLoRA)** to save VRAM.
4. Set your epochs (e.g. `2.0`), batch size, and LoRA settings. Specify your model output directory.

### Step 3: Run and Monitor
1. Switch to the **Training & Logs** tab.
2. Click **Start Fine-tuning**.
3. Watch the console logs and monitor the dynamic **Loss Curve** as it trains.

### Step 4: Chat with the Model
1. Go to the **Model Chat** tab.
2. Set the base model name and select the directory containing your saved LoRA adapter.
3. Click **Load Model for Chat**.
4. Type your message and enjoy the streaming response!

---

## License
Distributed under the MIT License. See `LICENSE` for more information.
