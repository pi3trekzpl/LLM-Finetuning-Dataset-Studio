import os
import pandas as pd
from sklearn.model_selection import train_test_split

class DatasetProcessor:
    def __init__(self):
        self.df = None
        self.file_path = None
        self.file_type = None

    def load_file(self, file_path):
        """Wczytuje plik CSV, JSON lub JSONL do obiektu pandas DataFrame."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Plik nie istnieje: {file_path}")
        
        self.file_path = file_path
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.csv':
            self.df = pd.read_csv(file_path)
            self.file_type = 'csv'
        elif ext == '.json':
            self.df = pd.read_json(file_path)
            self.file_type = 'json'
        elif ext in ['.jsonl', '.jsonlines']:
            self.df = pd.read_json(file_path, lines=True)
            self.file_type = 'jsonl'
        else:
            raise ValueError("Nieobsługiwany format pliku. Wybierz plik .csv, .json lub .jsonl")
        
        return self.df

    def get_info(self):
        """Zwraca podstawowe informacje o wczytanym zbiorze danych."""
        if self.df is None:
            return {}
        
        return {
            "rows": len(self.df),
            "columns": list(self.df.columns),
            "missing_values": self.df.isnull().sum().to_dict(),
            "sample": self.df.head(5).to_dict(orient='records')
        }

    def clean_data(self, drop_duplicates=True, drop_na_cols=None):
        """Czyści dane z duplikatów i pustych wartości w wybranych kolumnach."""
        if self.df is None:
            return
        
        if drop_duplicates:
            self.df.drop_duplicates(inplace=True)
            
        if drop_na_cols:
            self.df.dropna(subset=drop_na_cols, inplace=True)
            
        self.df.reset_index(drop=True, inplace=True)
        return self.df

    def split_dataset(self, val_ratio=0.1, random_state=42):
        """Dzieli DataFrame na część treningową i walidacyjną."""
        if self.df is None:
            raise ValueError("Brak załadowanych danych do podziału.")
        
        if val_ratio <= 0.0 or val_ratio >= 1.0:
            # Brak podziału, tylko train
            return self.df, None
            
        train_df, val_df = train_test_split(self.df, test_size=val_ratio, random_state=random_state)
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        return train_df, val_df

    def format_to_alpaca(self, instruction_col, input_col, output_col):
        """Mapuje kolumny na standardowy format Alpaca (instruction, input, output)."""
        if self.df is None:
            raise ValueError("Brak danych.")
            
        formatted_df = pd.DataFrame()
        formatted_df['instruction'] = self.df[instruction_col].astype(str)
        
        if input_col and input_col in self.df.columns:
            formatted_df['input'] = self.df[input_col].astype(str)
            # Upewniamy się, że puste wartości to pusty string
            formatted_df['input'] = formatted_df['input'].replace('nan', '')
        else:
            formatted_df['input'] = ""
            
        formatted_df['output'] = self.df[output_col].astype(str)
        return formatted_df

    def format_to_chatml(self, prompt_col, response_col):
        """Mapuje kolumny na format prostego czatu (prompt, response)."""
        if self.df is None:
            raise ValueError("Brak danych.")
            
        formatted_df = pd.DataFrame()
        formatted_df['prompt'] = self.df[prompt_col].astype(str)
        formatted_df['response'] = self.df[response_col].astype(str)
        return formatted_df
