"""Contains custom pytorch datasets for training and testing"""

import torch
import json
import os
from datasets import load_dataset
from functools import partial
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from tqdm import tqdm

if not os.path.exists("data"):
    print("data directory not found, making it...")
    os.mkdir("data")

class LLMDataset(Dataset):
    def __init__(self, split: str, tokenizer_path: str, context_length: int, vocab_size: int, run_name: str, save_path: str):
        super().__init__()
        self.split = split
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.tokenizer_path = tokenizer_path
        self.run_name = run_name
        self.save_path = save_path
        
        if os.path.exists(self.save_path):
            print("Found pre-tokenized dataset. Loading it now...")
            with open(self.save_path, "rb") as f:
                self.data = torch.load(f)
        else:
            self.prepare_data()
    
    def train_and_tokenize(self, data_path: str):
        if os.path.exists(self.tokenizer_path):
            self.tokenizer = Tokenizer.from_file(self.tokenizer_path)
        else:
            self.tokenizer = Tokenizer(models.BPE())

            self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
            self.tokenizer.decoder = decoders.ByteLevel()

            tokenizer_trainer = trainers.BpeTrainer(
                vocab_size=self.vocab_size,
                special_tokens=["<|endoftext|>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
            )
            self.tokenizer.train(
                files=[(data_path+"/" if not data_path.endswith("/") else data_path) + "train.txt"],
                trainer=tokenizer_trainer,
            )
            self.tokenizer.save(self.tokenizer_path)
        token_chunks = []
        print("Tokenizing dataset...")
        with open(os.path.join(data_path, f"{self.split}.txt"), "r", encoding="utf-8") as f:
            for chunk in tqdm(iter(partial(f.read, 50_000_000), "")):
                token_chunks.append(torch.tensor(self.tokenizer.encode(chunk).ids, dtype=torch.uint16))
        self.data = torch.cat(token_chunks)
        with open(self.save_path, "wb") as f:
            torch.save(self.data, f)

    def prepare_data(self):
        raise Exception("LLMDataset.prepare_data must be overriden by child class.")
    
    def __len__(self):
        return (len(self.data)-1)//self.context_length
    
    def __getitem__(self, idx):
        return self.data[idx*self.context_length:idx*self.context_length+self.context_length].long(), self.data[idx*self.context_length+1:idx*self.context_length+self.context_length+1].long()

### DEPRECATED DO NOT USE ###
class WikiText103(LLMDataset):
    def __init__(self, split: str, context_length: int, vocab_size: int, run_name: str):
        super().__init__(
            split=split,
            tokenizer_path=f"tokenizers/{run_name}_tokenizer.json",
            context_length=context_length,
            vocab_size=vocab_size,
            run_name=run_name,
            save_path=f"data/{run_name}_wikitext_{split}.pt"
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
    def __init__(self, split: str, context_length: int, vocab_size: int, run_name: str, train_proportion: float=0.95, validation_proportion: float=0.025):
        self.train_proportion = train_proportion
        self.validation_proportion = validation_proportion
        assert self.validation_proportion != 0 and self.train_proportion != 0 and self.validation_proportion + self.train_proportion < 1
        super().__init__(
            split=split,
            tokenizer_path=f"tokenizers/{run_name}_tokenizer.json",
            context_length=context_length,
            vocab_size=vocab_size,
            run_name=run_name,
            save_path=f"data/{run_name}_openwebtext_{split}.pt"
        )
    
    def prepare_data(self):
        if not os.path.exists("data/openwebtext"):
            os.mkdir("data/openwebtext")
        if not (os.path.exists("data/openwebtext/train.txt") and os.path.exists("data/openwebtext/validation.txt") and os.path.exists("data/openwebtext/test.txt")):
            print("Data not found, downloading it...")
            print("Creating train.txt")
            dataset = load_dataset("Skylion007/openwebtext", split=f"train[:{int(self.train_proportion*100)}%]")
            texts = dataset.iter(batch_size=32)
            with open("data/openwebtext/train.txt", "w", encoding="utf-8", newline="\n") as f:
                for batch in tqdm(texts):
                    for text in batch["text"]:
                        f.write(text+"<|endoftext|>\n")
            print("Creating validation.txt")
            dataset = load_dataset("Skylion007/openwebtext", split=f"train[{int(self.train_proportion*100)}%:{int((self.train_proportion+self.validation_proportion)*100)}%]")
            texts = dataset.iter(batch_size=32)
            with open("data/openwebtext/validation.txt", "w", encoding="utf-8", newline="\n") as f:
                for batch in tqdm(texts):
                    for text in batch["text"]:
                        f.write(text+"<|endoftext|>\n")
            print("Creating test.txt")
            dataset = load_dataset("Skylion007/openwebtext", split=f"train[{int((self.train_proportion+self.validation_proportion)*100)}%:]")
            texts = dataset.iter(batch_size=32)
            with open("data/openwebtext/test.txt", "w", encoding="utf-8", newline="\n") as f:
                for batch in tqdm(texts):
                    for text in batch["text"]:
                        f.write(text+"<|endoftext|>\n")
        self.train_and_tokenize("data/openwebtext")