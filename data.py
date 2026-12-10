"""Contains custom pytorch datasets for training and testing"""

import torch
import json
import os
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from tqdm import tqdm


class LLMDataset(Dataset):
    def __init__(self, split: str, tokenizer_path: str, context_length: int, vocab_size: int, run_name: str, save_path: str):
        super().__init__()
        self.split = split
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.tokenizer_path = tokenizer_path
        self.run_name = run_name
        self.save_path = save_path

        if not os.path.exists("data"):
            print("data directory not found, making it...")
            os.mkdir("data")
        
        if os.path.exists(self.save_path):
            print("Found pre-tokenized dataset. Loading it now...")
            with open(self.save_path, "rb") as f:
                self.data = torch.load(f)
        else:
            self.prepare_data()
    
    def train_and_tokenize(self, json_data: dict):
        if os.path.exists(self.tokenizer_path):
            self.tokenizer = Tokenizer.from_file(self.tokenizer_path)
        else:
            full_text = "<|endoftext|>\n".join(json_data["train"]["text"]) + "<|endoftext|>\n"

            with open(f"data/{self.run_name}_tokenizer_train_text.txt", "w") as f:
                f.write(full_text)
            
            self.tokenizer = Tokenizer(models.BPE())

            self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
            self.tokenizer.decoder = decoders.ByteLevel()

            tokenizer_trainer = trainers.BpeTrainer(
                vocab_size=self.vocab_size,
                special_tokens=["<|endoftext|>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
            )
            self.tokenizer.train(
                files=[f"data/{self.run_name}_tokenizer_train_text.txt"],
                trainer=tokenizer_trainer,
            )
            os.remove(f"data/{self.run_name}_tokenizer_train_text.txt")
            self.tokenizer.save(self.tokenizer_path)
        tokens = []
        print("Tokenizing dataset...")
        for text in tqdm(json_data[self.split]["text"]):
            tokens += list(self.tokenizer.encode(text + "<|endoftext|>\n").ids)
        self.data = torch.tensor(tokens, dtype=torch.uint16)
        with open(self.save_path, "wb") as f:
            torch.save(self.data, f)

    def prepare_data(self):
        raise Exception("LLMDataset.prepare_data must be overriden by child class.")
    
    def __len__(self):
        return (len(self.data)-1)//self.context_length
    
    def __getitem__(self, idx):
        return self.data[idx*self.context_length:idx*self.context_length+self.context_length].long(), self.data[idx*self.context_length+1:idx*self.context_length+self.context_length+1].long()


class WikiText103(LLMDataset):
    def __init__(self, split: str, context_length: int, vocab_size: int, run_name: str):
        super().__init__(
            split=split,
            tokenizer_path=f"tokenizers/{run_name}_tokenizer.json",
            context_length=context_length,
            vocab_size=vocab_size,
            run_name=run_name,
            save_path=f"data/{run_name}_wikitext_{split}_data.pt"
        )
    
    def prepare_data(self):
        if os.path.exists("data/wikitext_data.json"):
            print("data/wikitext_data.json found, loading it...")
            with open("data/wikitext_data.json", "rb") as f:
                json_data = json.load(f)
                self.train_and_tokenize(json_data)
        else:
            print("data/wikitext_data.json not found, downloading it...")
            dataset = load_dataset("iohadrubin/wikitext-103-raw-v1")
            json_data = {
                "train": dataset["train"].to_dict(),
                "validation": dataset["validation"].to_dict(),
                "test": dataset["test"].to_dict(),
            }
            with open("data/wikitext_data.json", "w") as f:
                json.dump(json_data, f)
            self.train_and_tokenize(json_data)


class OpenWebText(LLMDataset):
    def __init__(self, split: str, context_length: int, vocab_size: int, run_name: str, train_proportion: float=0.9, validation_proportion: float=0.05):
        self.train_proportion = train_proportion
        self.validation_proportion = validation_proportion
        assert self.validation_proportion != 0 and self.train_proportion != 0 and self.validation_proportion + self.train_proportion < 1
        super().__init__(
            split=split,
            tokenizer_path=f"tokenizers/{run_name}_tokenizer.json",
            context_length=context_length,
            vocab_size=vocab_size,
            run_name=run_name,
            save_path=f"data/{run_name}_openwebtext_{split}_data.pt"
        )
    
    def prepare_data(self):
        if os.path.exists("data/openwebtext_data.json"):
            print("data/openwebtext_data.json found, loading it...")
            with open("data/openwebtext_data.json", "rb") as f:
                json_data = json.load(f)
                self.train_and_tokenize(json_data)
        else:
            print("data/openwebtext_data.json not found, downloading it...")
            dataset = load_dataset("Skylion007/openwebtext")
            texts = dataset["train"]["text"]
            json_data = {
                "train": {
                    "text": texts[:int(len(texts)*self.train_proportion)]
                },
                "validation": {
                    "text": texts[int(len(texts)*self.train_proportion):int(len(texts)*(self.train_proportion+self.validation_proportion))]
                },
                "test": {
                    "text": texts[int(len(texts)*(self.train_proportion+self.validation_proportion)):]
                }
            }
            with open("data/openwebtext_data.json", "w") as f:
                json.dump(json_data, f)
            self.train_and_tokenize(json_data)