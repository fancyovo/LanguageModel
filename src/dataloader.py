import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
import yaml
import os
import glob

class PackedDataset(IterableDataset):
    def __init__(self, dataset, tokenizer, max_seq_len):
        """
        Args:
            dataset: text data
            tokenizer: a Hugging Face tokenizer, like "Qwen/Qwen3-8B"
            max_seq_len: maximum sequence length
        """
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.eos_token_id = tokenizer.eos_token_id

    def __iter__(self):
        buffer = []
        for sample in self.dataset:
            text = sample['text']
            token_ids = self.tokenizer.encode(text)
            token_ids.append(self.tokenizer.eos_token_id)
            buffer.extend(token_ids)
            if len(buffer) >= self.max_seq_len:
                yield torch.tensor(buffer[:self.max_seq_len], dtype=torch.long)
                buffer = buffer[self.max_seq_len:]

        return None
    
def create_dataloader(config):
    """
    Args:
        config: a dictionary of configuration parameters
    Returns:
        a DataLoader object
        tokenizer
    """
    data_dir = config['data_dir']
    print(f"data_dir: {data_dir}")
    tokenizer_name = config['tokenizer']
    max_seq_len = config['max_seq_len']

    data_files = glob.glob(os.path.join(data_dir, "**/*.jsonl"), recursive=True)
    dataset = load_dataset("json", data_files=data_files, split="train", streaming=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    pd = PackedDataset(dataset, tokenizer, max_seq_len)
    dl = DataLoader(pd, batch_size=config['batch_size'], num_workers=4)

    return dl, tokenizer

if __name__ == '__main__':
    with open('../config.yaml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for i, batch in enumerate(create_dataloader(config)):
        print(f"Batch {i}: {batch.shape}")
        if i == 10:
            break
        







    
