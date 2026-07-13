import os
import sys
import json
import subprocess
import threading
import time
import customtkinter as ctk
from tkinter import filedialog, messagebox

# Matplotlib imports for embedding charts in Tkinter
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Local module imports
from dataset_processor import DatasetProcessor
from inference_engine import InferenceEngine

# Set CustomTkinter theme and appearance
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FinetuningApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("LLM Finetuning & Dataset Studio")
        self.geometry("1100x750")
        self.minsize(900, 650)

        # Initialize processors and engines
        self.dataset_processor = DatasetProcessor()
        self.inference_engine = InferenceEngine()
        
        # Training state variables
        self.training_process = None
        self.training_thread = None
        self.progress_file = os.path.join(os.getcwd(), "temp_progress.json")
        self.config_file = os.path.join(os.getcwd(), "temp_config.json")
        self.train_data_file = os.path.join(os.getcwd(), "temp_train.jsonl")
        self.val_data_file = os.path.join(os.getcwd(), "temp_val.jsonl")
        
        # Loaded dataset variables
        self.raw_df = None
        self.train_df = None
        self.val_df = None

        # Build GUI layout
        self.create_widgets()
        
        # Start periodic training progress check
        self.check_training_progress_loop()

    def create_widgets(self):
        # Main Tabview container
        self.tab_view = ctk.CTkTabview(self, width=1080, height=730)
        self.tab_view.pack(padx=10, pady=10, fill="both", expand=True)

        self.tab_view.add("Dataset Manager")
        self.tab_view.add("Model Configuration")
        self.tab_view.add("Training & Logs")
        self.tab_view.add("Model Chat")

        self.setup_dataset_tab()
        self.setup_config_tab()
        self.setup_training_tab()
        self.setup_chat_tab()

    # ----------------------------------------------------
    # TAB 1: DATASET MANAGER
    # ----------------------------------------------------
    def setup_dataset_tab(self):
        tab = self.tab_view.tab("Dataset Manager")
        
        # Layout: Two columns (Left: Options/Processing, Right: Preview & Stats)
        tab.grid_columnconfigure(0, weight=2)
        tab.grid_columnconfigure(1, weight=3)
        tab.grid_rowconfigure(0, weight=1)

        # LEFT COLUMN: Load and Process
        left_frame = ctk.CTkFrame(tab)
        left_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        left_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(left_frame, text="Dataset Management", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=10)

        # File loading
        self.btn_load_file = ctk.CTkButton(left_frame, text="Load File (.csv, .json, .jsonl)", command=self.load_dataset_file)
        self.btn_load_file.pack(pady=10, padx=20, fill="x")

        self.lbl_file_path = ctk.CTkLabel(left_frame, text="No file loaded", wraplength=350, text_color="gray")
        self.lbl_file_path.pack(pady=5, padx=20)

        # Cleaning options
        self.switch_duplicates = ctk.CTkSwitch(left_frame, text="Remove duplicates")
        self.switch_duplicates.select()
        self.switch_duplicates.pack(pady=5, padx=20, anchor="w")

        # Column mapping
        ctk.CTkLabel(left_frame, text="Dataset Format & Column Mapping:", font=ctk.CTkFont(size=14, weight="bold")).pack(pady=10, padx=20, anchor="w")
        
        self.format_var = ctk.StringVar(value="alpaca")
        self.radio_alpaca = ctk.CTkRadioButton(left_frame, text="Alpaca Format (Instruction, Input, Output)", value="alpaca", variable=self.format_var, command=self.toggle_format_fields)
        self.radio_alpaca.pack(pady=3, padx=20, anchor="w")
        
        self.radio_chatml = ctk.CTkRadioButton(left_frame, text="ChatML Format (Prompt, Response)", value="chatml", variable=self.format_var, command=self.toggle_format_fields)
        self.radio_chatml.pack(pady=3, padx=20, anchor="w")

        # Column mapping selectors
        self.mapping_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        self.mapping_frame.pack(pady=10, padx=20, fill="x")
        
        self.lbl_col1 = ctk.CTkLabel(self.mapping_frame, text="Instruction:")
        self.lbl_col1.grid(row=0, column=0, sticky="w", pady=2)
        self.opt_col1 = ctk.CTkOptionMenu(self.mapping_frame, values=["None"])
        self.opt_col1.grid(row=0, column=1, sticky="ew", pady=2, padx=5)

        self.lbl_col2 = ctk.CTkLabel(self.mapping_frame, text="Input (Context):")
        self.lbl_col2.grid(row=1, column=0, sticky="w", pady=2)
        self.opt_col2 = ctk.CTkOptionMenu(self.mapping_frame, values=["None"])
        self.opt_col2.grid(row=1, column=1, sticky="ew", pady=2, padx=5)

        self.lbl_col3 = ctk.CTkLabel(self.mapping_frame, text="Output:")
        self.lbl_col3.grid(row=2, column=0, sticky="w", pady=2)
        self.opt_col3 = ctk.CTkOptionMenu(self.mapping_frame, values=["None"])
        self.opt_col3.grid(row=2, column=1, sticky="ew", pady=2, padx=5)
        
        self.mapping_frame.grid_columnconfigure(1, weight=1)

        # Train/Validation split
        ctk.CTkLabel(left_frame, text="Validation Split (%):", font=ctk.CTkFont(size=12)).pack(pady=5, padx=20, anchor="w")
        self.slider_split = ctk.CTkSlider(left_frame, from_=0, to=50, number_of_steps=50, command=self.update_split_label)
        self.slider_split.set(10)
        self.slider_split.pack(pady=2, padx=20, fill="x")
        
        self.lbl_split_val = ctk.CTkLabel(left_frame, text="Validation set: 10% (Training set: 90%)")
        self.lbl_split_val.pack(pady=2, padx=20)

        # Process button
        self.btn_process = ctk.CTkButton(left_frame, text="Process & Prepare Dataset", fg_color="green", hover_color="darkgreen", command=self.process_and_save_dataset)
        self.btn_process.pack(pady=20, padx=20, fill="x")

        # RIGHT COLUMN: Preview & Statistics
        right_frame = ctk.CTkFrame(tab)
        right_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        right_frame.grid_rowconfigure(2, weight=1)
        right_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right_frame, text="Preview & Statistics", font=ctk.CTkFont(size=18, weight="bold")).grid(row=0, column=0, pady=10)

        # Statistics box
        self.stats_box = ctk.CTkTextbox(right_frame, height=100, font=ctk.CTkFont(family="Consolas", size=12))
        self.stats_box.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        self.stats_box.insert("0.0", "Load a file to see dataset statistics.")
        self.stats_box.configure(state="disabled")

        # Preview box
        ctk.CTkLabel(right_frame, text="First rows (Data preview):", font=ctk.CTkFont(size=12, weight="bold")).grid(row=2, column=0, padx=10, sticky="w")
        self.preview_box = ctk.CTkTextbox(right_frame, font=ctk.CTkFont(family="Consolas", size=11))
        self.preview_box.grid(row=3, column=0, padx=10, pady=10, sticky="nsew")
        self.preview_box.insert("0.0", "Data preview will appear here after loading a file.")
        self.preview_box.configure(state="disabled")

    def toggle_format_fields(self):
        fmt = self.format_var.get()
        if fmt == "alpaca":
            self.lbl_col1.configure(text="Instruction:")
            self.lbl_col2.configure(text="Input (Context):")
            self.lbl_col3.configure(text="Output:")
            self.lbl_col2.grid()
            self.opt_col2.grid()
        elif fmt == "chatml":
            self.lbl_col1.configure(text="Prompt:")
            self.lbl_col3.configure(text="Response:")
            self.lbl_col2.grid_remove()
            self.opt_col2.grid_remove()

    def update_split_label(self, val):
        val = int(val)
        self.lbl_split_val.configure(text=f"Validation set: {val}% (Training set: {100-val}%)")

    def load_dataset_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Supported files", "*.csv;*.json;*.jsonl"), ("CSV", "*.csv"), ("JSON", "*.json"), ("JSONL", "*.jsonl")])
        if not file_path:
            return
            
        try:
            self.raw_df = self.dataset_processor.load_file(file_path)
            self.lbl_file_path.configure(text=file_path)
            
            # Retrieve file information
            info = self.dataset_processor.get_info()
            cols = info["columns"]
            
            # Update mapping menus
            self.opt_col1.configure(values=cols)
            self.opt_col2.configure(values=["None"] + cols)
            self.opt_col3.configure(values=cols)
            
            self.opt_col1.set(cols[0])
            self.opt_col2.set("None")
            self.opt_col3.set(cols[-1] if len(cols) > 1 else cols[0])
            
            # Fill stats box
            self.stats_box.configure(state="normal")
            self.stats_box.delete("0.0", "end")
            stats_text = (
                f"Number of rows (records): {info['rows']}\n"
                f"Columns: {', '.join(info['columns'])}\n"
                f"Missing values:\n"
            )
            for k, v in info["missing_values"].items():
                stats_text += f"  - {k}: {v} empty rows\n"
            self.stats_box.insert("0.0", stats_text)
            self.stats_box.configure(state="disabled")
            
            # Fill preview box (sample records in JSON format)
            self.preview_box.configure(state="normal")
            self.preview_box.delete("0.0", "end")
            self.preview_box.insert("0.0", json.dumps(info["sample"], indent=4, ensure_ascii=False))
            self.preview_box.configure(state="disabled")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file:\n{str(e)}")

    def process_and_save_dataset(self):
        if self.raw_df is None:
            messagebox.showwarning("Warning", "Please load a data file first.")
            return
            
        try:
            # Clean duplicate rows if requested
            self.dataset_processor.clean_data(drop_duplicates=self.switch_duplicates.get())
            
            fmt = self.format_var.get()
            if fmt == "alpaca":
                col1 = self.opt_col1.get()
                col2 = self.opt_col2.get()
                col3 = self.opt_col3.get()
                
                # Format to Alpaca internally
                self.dataset_processor.df = self.dataset_processor.format_to_alpaca(col1, None if col2 == "None" else col2, col3)
            elif fmt == "chatml":
                col1 = self.opt_col1.get()
                col3 = self.opt_col3.get()
                # Format to ChatML internally
                self.dataset_processor.df = self.dataset_processor.format_to_chatml(col1, col3)
            
            # Train/validation split
            val_ratio = self.slider_split.get() / 100.0
            train_df, val_df = self.dataset_processor.split_dataset(val_ratio=val_ratio)
            
            # Save files as JSONL for subprocess training engine
            train_df.to_json(self.train_data_file, orient="records", lines=True, force_ascii=False)
            self.train_df = train_df
            
            if val_df is not None:
                val_df.to_json(self.val_data_file, orient="records", lines=True, force_ascii=False)
                self.val_df = val_df
                val_msg = f" and validation ({len(val_df)} samples)"
            else:
                self.val_df = None
                if os.path.exists(self.val_data_file):
                    os.remove(self.val_data_file)
                val_msg = ""
                
            messagebox.showinfo("Success", f"Dataset processed successfully!\nSaved training set ({len(train_df)} samples){val_msg}.\nYou can now proceed to model configuration.")
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during processing:\n{str(e)}")

    # ----------------------------------------------------
    # TAB 2: MODEL CONFIGURATION
    # ----------------------------------------------------
    def setup_config_tab(self):
        tab = self.tab_view.tab("Model Configuration")
        
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        # LEFT FRAME: Base Model and HF Access
        model_frame = ctk.CTkFrame(tab)
        model_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        ctk.CTkLabel(model_frame, text="Model Selection & Access", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)

        ctk.CTkLabel(model_frame, text="Model Name (Hugging Face repo or local path):").pack(pady=5, padx=20, anchor="w")
        self.entry_model_name = ctk.CTkEntry(model_frame, placeholder_text="e.g. Qwen/Qwen2.5-1.5B-Instruct or gpt2")
        self.entry_model_name.insert(0, "gpt2") # default small model
        self.entry_model_name.pack(pady=5, padx=20, fill="x")

        # HF Token field
        ctk.CTkLabel(model_frame, text="Hugging Face Token (required for private/gated models):").pack(pady=5, padx=20, anchor="w")
        self.entry_hf_token = ctk.CTkEntry(model_frame, placeholder_text="hf_...", show="*")
        self.entry_hf_token.pack(pady=5, padx=20, fill="x")

        # Quantization options
        ctk.CTkLabel(model_frame, text="Model Quantization (VRAM Save):", font=ctk.CTkFont(size=14, weight="bold")).pack(pady=15, padx=20, anchor="w")
        self.quant_var = ctk.StringVar(value="none")
        self.radio_q_none = ctk.CTkRadioButton(model_frame, text="None (FP16 / BF16)", value="none", variable=self.quant_var)
        self.radio_q_none.pack(pady=3, padx=25, anchor="w")
        self.radio_q_8 = ctk.CTkRadioButton(model_frame, text="8-bit Quantization", value="8bit", variable=self.quant_var)
        self.radio_q_8.pack(pady=3, padx=25, anchor="w")
        self.radio_q_4 = ctk.CTkRadioButton(model_frame, text="4-bit (QLoRA, recommended for local training)", value="4bit", variable=self.quant_var)
        self.radio_q_4.pack(pady=3, padx=25, anchor="w")

        # Output save path
        ctk.CTkLabel(model_frame, text="Output directory for fine-tuned model:").pack(pady=15, padx=20, anchor="w")
        self.entry_output_dir = ctk.CTkEntry(model_frame, placeholder_text="Save folder")
        self.entry_output_dir.insert(0, os.path.join(os.getcwd(), "fine_tuned_model"))
        self.entry_output_dir.pack(pady=5, padx=20, fill="x")

        # RIGHT FRAME: Hyperparameters and LoRA Settings
        hyper_frame = ctk.CTkFrame(tab)
        hyper_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        hyper_frame.grid_columnconfigure(0, weight=1)
        hyper_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(hyper_frame, text="Training Parameters & LoRA", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, columnspan=2, pady=10)

        # Standard training settings (col 0)
        ctk.CTkLabel(hyper_frame, text="Epochs:").grid(row=1, column=0, padx=15, pady=5, sticky="w")
        self.entry_epochs = ctk.CTkEntry(hyper_frame, width=120)
        self.entry_epochs.insert(0, "3.0")
        self.entry_epochs.grid(row=1, column=0, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="Batch Size:").grid(row=2, column=0, padx=15, pady=5, sticky="w")
        self.opt_batch = ctk.CTkOptionMenu(hyper_frame, values=["1", "2", "4", "8", "16", "32"], width=120)
        self.opt_batch.set("4")
        self.opt_batch.grid(row=2, column=0, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="Grad Accum:").grid(row=3, column=0, padx=15, pady=5, sticky="w")
        self.opt_grad_accum = ctk.CTkOptionMenu(hyper_frame, values=["1", "2", "4", "8"], width=120)
        self.opt_grad_accum.set("1")
        self.opt_grad_accum.grid(row=3, column=0, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="Learning Rate:").grid(row=4, column=0, padx=15, pady=5, sticky="w")
        self.entry_lr = ctk.CTkEntry(hyper_frame, width=120)
        self.entry_lr.insert(0, "2e-4")
        self.entry_lr.grid(row=4, column=0, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="Max Seq Length:").grid(row=5, column=0, padx=15, pady=5, sticky="w")
        self.entry_seq_len = ctk.CTkEntry(hyper_frame, width=120)
        self.entry_seq_len.insert(0, "512")
        self.entry_seq_len.grid(row=5, column=0, padx=15, pady=2, sticky="e")

        # LoRA parameters (col 1)
        self.switch_lora = ctk.CTkSwitch(hyper_frame, text="Use LoRA Adapter")
        self.switch_lora.select()
        self.switch_lora.grid(row=1, column=1, padx=15, pady=10, columnspan=2, sticky="w")

        ctk.CTkLabel(hyper_frame, text="LoRA Rank (r):").grid(row=2, column=1, padx=15, pady=5, sticky="w")
        self.opt_lora_r = ctk.CTkOptionMenu(hyper_frame, values=["8", "16", "32", "64"], width=120)
        self.opt_lora_r.set("16")
        self.opt_lora_r.grid(row=2, column=1, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="LoRA Alpha:").grid(row=3, column=1, padx=15, pady=5, sticky="w")
        self.opt_lora_alpha = ctk.CTkOptionMenu(hyper_frame, values=["16", "32", "64", "128"], width=120)
        self.opt_lora_alpha.set("32")
        self.opt_lora_alpha.grid(row=3, column=1, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="LoRA Dropout:").grid(row=4, column=1, padx=15, pady=5, sticky="w")
        self.entry_lora_drop = ctk.CTkEntry(hyper_frame, width=120)
        self.entry_lora_drop.insert(0, "0.05")
        self.entry_lora_drop.grid(row=4, column=1, padx=15, pady=2, sticky="e")

        ctk.CTkLabel(hyper_frame, text="Target Modules:").grid(row=5, column=1, padx=15, pady=5, sticky="w")
        self.entry_target_modules = ctk.CTkEntry(hyper_frame, width=120, placeholder_text="e.g. q_proj,v_proj")
        self.entry_target_modules.insert(0, "q_proj,v_proj")
        self.entry_target_modules.grid(row=5, column=1, padx=15, pady=2, sticky="e")

    # ----------------------------------------------------
    # TAB 3: TRAINING & MONITORING (LOGS)
    # ----------------------------------------------------
    def setup_training_tab(self):
        tab = self.tab_view.tab("Training & Logs")
        
        tab.grid_columnconfigure(0, weight=3)
        tab.grid_columnconfigure(1, weight=2)
        tab.grid_rowconfigure(0, weight=1)

        # LEFT SIDE: Process control & Console output
        console_frame = ctk.CTkFrame(tab)
        console_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        console_frame.grid_rowconfigure(2, weight=1)
        console_frame.grid_columnconfigure(0, weight=1)

        # Control subframe
        control_subframe = ctk.CTkFrame(console_frame, fg_color="transparent")
        control_subframe.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        
        self.btn_start_train = ctk.CTkButton(control_subframe, text="Start Fine-tuning", fg_color="green", hover_color="darkgreen", command=self.start_training)
        self.btn_start_train.pack(side="left", padx=5)
        
        self.btn_stop_train = ctk.CTkButton(control_subframe, text="Stop Training", fg_color="red", hover_color="darkred", state="disabled", command=self.stop_training)
        self.btn_stop_train.pack(side="left", padx=5)

        self.lbl_train_status = ctk.CTkLabel(control_subframe, text="Status: Idle", font=ctk.CTkFont(weight="bold"))
        self.lbl_train_status.pack(side="right", padx=10)

        # Progress bar
        self.progress_bar = ctk.CTkProgressBar(console_frame)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=1, column=0, padx=10, pady=5, sticky="ew")

        # Text Console box
        self.console_box = ctk.CTkTextbox(console_frame, font=ctk.CTkFont(family="Consolas", size=10))
        self.console_box.grid(row=2, column=0, padx=10, pady=10, sticky="nsew")
        self.console_box.insert("0.0", "Console logs ready.\nStart training to view process logs...\n")
        self.console_box.configure(state="disabled")

        # RIGHT SIDE: Matplotlib Loss curve
        self.plot_frame = ctk.CTkFrame(tab)
        self.plot_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        ctk.CTkLabel(self.plot_frame, text="Loss Curve (SFTTrainer)", font=ctk.CTkFont(size=14, weight="bold")).pack(pady=10)

        # Matplotlib plot initialization
        self.fig = Figure(figsize=(4, 3), dpi=100)
        self.fig.patch.set_facecolor('#2b2b2b') # match customtkinter background
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e')
        self.ax.set_xlabel("Steps", color="white")
        self.ax.set_ylabel("Loss", color="white")
        self.ax.tick_params(colors='white')
        self.ax.spines['bottom'].set_color('white')
        self.ax.spines['left'].set_color('white')
        self.ax.spines['top'].set_color('#2b2b2b')
        self.ax.spines['right'].set_color('#2b2b2b')
        self.ax.grid(True, color="#444444", linestyle="--")
        
        # Loss line properties
        self.loss_line, = self.ax.plot([], [], color="#00d2ff", linewidth=2, label="Train Loss")
        self.ax.legend(loc="upper right", facecolor="#2b2b2b", labelcolor="white")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def log_to_console(self, text):
        self.console_box.configure(state="normal")
        self.console_box.insert("end", text)
        self.console_box.see("end")
        self.console_box.configure(state="disabled")

    def start_training(self):
        if self.train_df is None:
            messagebox.showwarning("Missing dataset", "Please load and process a dataset in the 'Dataset Manager' tab first.")
            return

        # Prepare configuration dict
        config = {
            "model_name": self.entry_model_name.get().strip(),
            "hf_token": self.entry_hf_token.get().strip() or None,
            "train_file": self.train_data_file,
            "val_file": self.val_data_file if self.val_df is not None else None,
            "output_dir": self.entry_output_dir.get().strip(),
            "epochs": self.entry_epochs.get().strip(),
            "batch_size": self.opt_batch.get(),
            "grad_accum": self.opt_grad_accum.get(),
            "lr": self.entry_lr.get().strip(),
            "max_seq_length": int(self.entry_seq_len.get().strip()),
            "use_lora": self.switch_lora.get(),
            "lora_r": self.opt_lora_r.get(),
            "lora_alpha": self.opt_lora_alpha.get(),
            "lora_dropout": float(self.entry_lora_drop.get().strip()),
            "lora_target_modules": self.entry_target_modules.get().strip(),
            "quantization": self.quant_var.get(),
            "format_type": self.format_var.get()
        }

        # Write config file locally
        with open(self.config_file, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)

        # Clear legacy progress files
        if os.path.exists(self.progress_file):
            os.remove(self.progress_file)

        # Reset plot and console text
        self.loss_line.set_data([], [])
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw()
        
        self.console_box.configure(state="normal")
        self.console_box.delete("0.0", "end")
        self.console_box.configure(state="disabled")
        
        self.log_to_console("Preparing environment and starting fine-tuning process...\n")

        # Disable/Enable buttons
        self.btn_start_train.configure(state="disabled")
        self.btn_stop_train.configure(state="normal")
        self.lbl_train_status.configure(text="Status: Training...", text_color="#00d2ff")

        # Spawn subprocess in a separate Thread to keep GUI responsive
        self.training_thread = threading.Thread(target=self.run_training_subprocess)
        self.training_thread.daemon = True
        self.training_thread.start()

    def run_training_subprocess(self):
        cmd = [
            sys.executable,
            "train_engine.py",
            "--config", self.config_file,
            "--progress", self.progress_file
        ]
        
        try:
            # Popen reads stdout and stderr safely. Added errors='replace' to avoid UnicodeDecodeErrors on Windows
            self.training_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )
            
            for line in self.training_process.stdout:
                self.log_to_console(line)
                
            self.training_process.wait()
            rc = self.training_process.returncode
            
            if rc == 0:
                self.lbl_train_status.configure(text="Status: Success!", text_color="green")
                messagebox.showinfo("Success", "Fine-tuning completed successfully! The model has been saved to the output folder.")
            else:
                self.lbl_train_status.configure(text="Status: Error", text_color="red")
                messagebox.showerror("Error", f"Training process failed (Exit Code: {rc}). Please check the logs above.")
                
        except Exception as e:
            self.lbl_train_status.configure(text="Status: Error", text_color="red")
            self.log_to_console(f"\n[APP ERROR] Could not start training process:\n{str(e)}\n")
            
        finally:
            self.btn_start_train.configure(state="normal")
            self.btn_stop_train.configure(state="disabled")
            self.training_process = None

    def stop_training(self):
        if self.training_process:
            if messagebox.askyesno("Abort Training", "Are you sure you want to abort the running fine-tuning process?"):
                self.training_process.terminate()
                self.lbl_train_status.configure(text="Status: Aborted", text_color="orange")
                self.log_to_console("\n[TRAINING ABORTED BY USER]\n")

    def check_training_progress_loop(self):
        """Periodically check progress.json to update loss plot and progress bar."""
        if self.training_process is not None and os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    progress = json.load(f)
                
                # Update progress bar
                step = progress.get("step", 0)
                max_steps = progress.get("max_steps", 1)
                self.progress_bar.set(step / max_steps)
                
                # Update Loss chart
                history = progress.get("history", [])
                if history:
                    steps = [item["step"] for item in history]
                    losses = [item["loss"] for item in history]
                    
                    self.loss_line.set_data(steps, losses)
                    self.ax.relim()
                    self.ax.autoscale_view()
                    self.canvas.draw()
                    
            except Exception:
                # Ignore temporary read collisions if file is currently being modified by subprocess
                pass
                
        # Loop every 1 second
        self.after(1000, self.check_training_progress_loop)

    # ----------------------------------------------------
    # TAB 4: CHAT WITH MODEL (INFERENCE)
    # ----------------------------------------------------
    def setup_chat_tab(self):
        tab = self.tab_view.tab("Model Chat")
        
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=3)
        tab.grid_rowconfigure(0, weight=1)

        # LEFT SIDE: Model Loading Settings
        load_frame = ctk.CTkFrame(tab)
        load_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        ctk.CTkLabel(load_frame, text="Chat Configuration", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)

        # Base model entry
        ctk.CTkLabel(load_frame, text="Base Model (Hugging Face / local path):").pack(pady=5, padx=20, anchor="w")
        self.chat_base_model = ctk.CTkEntry(load_frame)
        self.chat_base_model.insert(0, "gpt2")
        self.chat_base_model.pack(pady=5, padx=20, fill="x")

        # LoRA Adapter path entry
        ctk.CTkLabel(load_frame, text="LoRA Adapter Directory (optional):").pack(pady=5, padx=20, anchor="w")
        self.chat_adapter_dir = ctk.CTkEntry(load_frame)
        self.chat_adapter_dir.insert(0, os.path.join(os.getcwd(), "fine_tuned_model"))
        self.chat_adapter_dir.pack(pady=5, padx=20, fill="x")
        
        self.btn_select_adapter = ctk.CTkButton(load_frame, text="Select adapter folder", fg_color="gray", command=self.select_adapter_folder)
        self.btn_select_adapter.pack(pady=5, padx=20, fill="x")

        # Quantization selectors
        ctk.CTkLabel(load_frame, text="Quantization (Inference):").pack(pady=5, padx=20, anchor="w")
        self.chat_quant_var = ctk.StringVar(value="none")
        self.chat_radio_none = ctk.CTkRadioButton(load_frame, text="None", value="none", variable=self.chat_quant_var)
        self.chat_radio_none.pack(pady=3, padx=25, anchor="w")
        self.chat_radio_8 = ctk.CTkRadioButton(load_frame, text="8-bit", value="8bit", variable=self.chat_quant_var)
        self.chat_radio_8.pack(pady=3, padx=25, anchor="w")
        self.chat_radio_4 = ctk.CTkRadioButton(load_frame, text="4-bit (QLoRA)", value="4bit", variable=self.chat_quant_var)
        self.chat_radio_4.pack(pady=3, padx=25, anchor="w")

        # Control buttons
        self.btn_load_chat_model = ctk.CTkButton(load_frame, text="Load Model for Chat", fg_color="green", hover_color="darkgreen", command=self.load_model_for_chat)
        self.btn_load_chat_model.pack(pady=20, padx=20, fill="x")

        self.btn_unload_chat_model = ctk.CTkButton(load_frame, text="Unload Model from RAM/VRAM", fg_color="red", hover_color="darkred", state="disabled", command=self.unload_model_for_chat)
        self.btn_unload_chat_model.pack(pady=5, padx=20, fill="x")

        self.lbl_chat_status = ctk.CTkLabel(load_frame, text="Status: No model loaded", text_color="gray", font=ctk.CTkFont(size=12))
        self.lbl_chat_status.pack(pady=10, padx=20)

        # RIGHT SIDE: Chat Window interface
        chat_frame = ctk.CTkFrame(tab)
        chat_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        chat_frame.grid_rowconfigure(0, weight=1)
        chat_frame.grid_columnconfigure(0, weight=1)

        # Message display box
        self.chat_box = ctk.CTkTextbox(chat_frame, font=ctk.CTkFont(size=12))
        self.chat_box.grid(row=0, column=0, columnspan=2, padx=10, pady=10, sticky="nsew")
        self.chat_box.insert("0.0", "[System] Chat with model ready. Load a model to start talking.\n\n")
        self.chat_box.configure(state="disabled")

        # User message input
        self.entry_message = ctk.CTkEntry(chat_frame, placeholder_text="Type a message... (Press Enter or click Send)")
        self.entry_message.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.entry_message.bind("<Return>", lambda event: self.send_chat_message())

        self.btn_send = ctk.CTkButton(chat_frame, text="Send", width=100, command=self.send_chat_message, state="disabled")
        self.btn_send.grid(row=1, column=1, padx=10, pady=10)

    def select_adapter_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.chat_adapter_dir.delete(0, "end")
            self.chat_adapter_dir.insert(0, folder)

    def load_model_for_chat(self):
        base_model = self.chat_base_model.get().strip()
        adapter = self.chat_adapter_dir.get().strip() or None
        quant = self.chat_quant_var.get()
        hf_token = self.entry_hf_token.get().strip() or None
        
        self.btn_load_chat_model.configure(state="disabled", text="Loading...")
        self.lbl_chat_status.configure(text="Status: Loading model...", text_color="#00d2ff")
        
        def bg_load():
            try:
                success = self.inference_engine.load_model(base_model, adapter, quantization=quant, hf_token=hf_token)
                if success:
                    self.lbl_chat_status.configure(text="Status: Model loaded!", text_color="green")
                    self.btn_unload_chat_model.configure(state="normal")
                    self.btn_send.configure(state="normal")
                    self.chat_box.configure(state="normal")
                    self.chat_box.insert("end", f"[System] Model {base_model} loaded successfully. You can start typing.\n\n")
                    self.chat_box.configure(state="disabled")
                    self.chat_box.see("end")
                else:
                    self.lbl_chat_status.configure(text="Status: Loading error", text_color="red")
                    self.btn_load_chat_model.configure(state="normal", text="Load Model for Chat")
            except Exception as e:
                self.lbl_chat_status.configure(text="Status: Loading error", text_color="red")
                self.btn_load_chat_model.configure(state="normal", text="Load Model for Chat")
                messagebox.showerror("Loading error", f"Could not load model:\n{str(e)}")
        
        threading.Thread(target=bg_load, daemon=True).start()

    def unload_model_for_chat(self):
        self.inference_engine.unload_model()
        self.lbl_chat_status.configure(text="Status: No model loaded", text_color="gray")
        self.btn_load_chat_model.configure(state="normal", text="Load Model for Chat")
        self.btn_unload_chat_model.configure(state="disabled")
        self.btn_send.configure(state="disabled")
        
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", "[System] Model has been unloaded from RAM/VRAM.\n\n")
        self.chat_box.configure(state="disabled")
        self.chat_box.see("end")

    def send_chat_message(self):
        if not self.inference_engine.is_loaded:
            return
            
        message = self.entry_message.get().strip()
        if not message:
            return
            
        self.entry_message.delete(0, "end")
        self.btn_send.configure(state="disabled")
        
        # Display user message
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", f"User: {message}\n\nModel: ")
        self.chat_box.configure(state="disabled")
        self.chat_box.see("end")
        
        # Build prompt based on selected template format
        fmt = self.format_var.get()
        if fmt == "alpaca":
            prompt = (
                "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{message}\n\n"
                "### Response:\n"
            )
        elif fmt == "chatml":
            prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
        else:
            prompt = message

        def bg_generate():
            try:
                # Read generated tokens streamingly
                for token in self.inference_engine.generate_response_stream(prompt):
                    self.chat_box.configure(state="normal")
                    self.chat_box.insert("end", token)
                    self.chat_box.configure(state="disabled")
                    self.chat_box.see("end")
                
                # Extra newline when generation is done
                self.chat_box.configure(state="normal")
                self.chat_box.insert("end", "\n\n")
                self.chat_box.configure(state="disabled")
                self.chat_box.see("end")
            except Exception as e:
                self.chat_box.configure(state="normal")
                self.chat_box.insert("end", f"\n[GENERATION ERROR]: {str(e)}\n\n")
                self.chat_box.configure(state="disabled")
                self.chat_box.see("end")
            finally:
                self.btn_send.configure(state="normal")

        threading.Thread(target=bg_generate, daemon=True).start()

    def on_closing(self):
        # Cleanup child process on window exit
        if self.training_process:
            if messagebox.askyesno("Training in progress", "Fine-tuning is in progress. Do you want to terminate it and exit?"):
                self.training_process.terminate()
            else:
                return
                
        # Remove temporary json/jsonl config/data files
        for temp_file in [self.progress_file, self.config_file, self.train_data_file, self.val_data_file]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass
                    
        self.destroy()

if __name__ == "__main__":
    app = FinetuningApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
