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

class DollyChatDataset(Dataset):
    def __init__(self, split: str, tokenizer_path: str, context_length: int, vocab_size: int, run_name: str, train_proportion: float=0.95, validation_proportion: float=0.025, user_token="<|user|>", assisant_token="<|assistant|>", end_token="<|end|>"):
        super().__init__()
        self.split = split
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.tokenizer_path = tokenizer_path
        self.run_name = run_name
        self.input_save_path = f"data/{self.run_name}_dolly_{split}_inputs.pt"
        self.label_save_path = f"data/{self.run_name}_dolly_{split}_labels.pt"
        self.tokenizer = Tokenizer.from_file(self.tokenizer_path)
        self.user_token = user_token
        self.assistant_token = assisant_token
        self.end_token = end_token
        assert len(self.tokenizer.encode(self.user_token).ids) == 1, "user token not in tokenizer vocaabulary"
        assert len(self.tokenizer.encode(self.assistant_token).ids) == 1, "assistant token not in tokenizer vocaabulary"
        assert len(self.tokenizer.encode(self.end_token).ids) == 1, "end token not in tokenizer vocaabulary"
        self.user_token_id = self.tokenizer.encode(self.user_token).ids[0]
        self.assistant_token_id = self.tokenizer.encode(self.assistant_token).ids[0]
        self.end_token_id = self.tokenizer.encode(self.end_token).ids[0]

        if os.path.exists(self.input_save_path) and os.path.exists(self.label_save_path):
            print("Found pre-processed dataset. Loading it now...")
            with open(self.input_save_path, "rb") as f:
                self.inputs = torch.load(f)
            with open(self.label_save_path, "rb") as f:
                self.labels = torch.load(f)
        else:
            dataset = load_dataset("databricks/databricks-dolly-15k")
            chat_texts = []
            if self.split == "train":
                split_data = dataset["train"][:int(len(dataset["train"])*train_proportion)]
            elif self.split == "validation":
                split_data = dataset["train"][int(len(dataset["train"])*train_proportion):int(len(dataset["train"])*(train_proportion+validation_proportion))]
            elif self.split == "test":
                split_data = dataset["train"][int(len(dataset["train"])*(train_proportion+validation_proportion)):]
            else:
                raise Exception("Split must be either \"train\", \"validation\", or \"test\".")
            for idx in range(len(split_data["response"])):
                if split_data["category"][idx] not in ["summarization", "information_extraction", "closed_qa"]:
                    chat_text = self._format_chat(split_data["instruction"][idx], split_data["response"][idx])
                    chat_texts.append(chat_text)
            self.inputs = []
            self.labels = []
            self.masks = []
            for text in chat_texts:
                tokenized_text = self.tokenizer.encode(text).ids
                if len(tokenized_text) <= self.context_length+1:
                    new_input, new_label, new_mask = self.parse_tokenized_chat(tokenized_text)
                    self.inputs.append(new_input)
                    self.labels.append(new_label)
                    self.masks.append(new_mask)
            self.inputs = torch.nn.utils.rnn.pad_sequence(self.inputs, batch_first=True)
            self.labels = torch.nn.utils.rnn.pad_sequence(self.labels, batch_first=True)
            self.masks = torch.nn.utils.rnn.pad_sequence(self.masks, batch_first=True, padding_value=True)
            self.labels[self.masks[:, 1:]] = -1
            torch.save(self.inputs, self.input_save_path)
            torch.save(self.labels, self.label_save_path)
    
    def parse_tokenized_chat(self, tokenized_chat: torch.Tensor):
        assert len(tokenized_chat) <= self.context_length + 1, "tokenized_chat must be of length context_length+1 or less"
        parsed_input = torch.tensor(tokenized_chat[:-1], dtype=torch.long)
        parsed_label = torch.tensor(tokenized_chat[1:], dtype=torch.long)
        mask = []
        is_masking = False
        for token in tokenized_chat:
            if token == self.user_token_id:
                is_masking = True
                mask.append(True)
            elif token == self.assistant_token_id:
                is_masking = False
                mask.append(True)
            else:
                mask.append(is_masking)
        parsed_mask = torch.tensor(mask, dtype=torch.bool)
        return parsed_input, parsed_label, parsed_mask

    def _format_chat(self, instruction: str, response: str):
        return self.user_token+instruction+self.end_token+self.assistant_token+response+self.end_token
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]