import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from utils.logger import setup_logging
import yaml
from model import Transformer
from dataloader import create_dataloader
from utils.tester import text_generator
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os

class Trainer:
    def __init__(self, model, dataloader, tokenizer, config):
        self.model = model
        self.dataloader = dataloader
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.logger = setup_logging(config['output_dir'])

        self.scaler = torch.amp.GradScaler('cuda')

    def train(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config['lr'])
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=2000, 
            num_training_steps=25000
        )
        criterion = nn.CrossEntropyLoss()
        total_token = 0
        tester = text_generator(self.model, self.tokenizer, self.config)
        mean_loss = 0
        accumulated_steps = self.config['accum_steps']
        loss_list = []
        token_count_list = []
        
        for epoch in range(self.config['num_epochs']):
            self.logger.info(f"Epoch {epoch+1}/{self.config['num_epochs']}")
            for i, x in enumerate(self.dataloader):
                x = x.to(self.device)  # (B, n)
                inputs = x[:, :-1]  # (B, n-1)
                labels = x[:, 1:]  # (B, n-1)
                with torch.amp.autocast('cuda'):
                    hidden_states = self.model(inputs, target=labels)   # (B, n-1, V)
                    
                    
                    hidden_flat = hidden_states.reshape(-1, hidden_states.size(-1))
                    labels_flat = labels.reshape(-1)
                    
                    hidden_flat_leaf = hidden_flat.detach()
                    hidden_flat_leaf.requires_grad = True

                    chunk_size = 1024

                #    print(f'hidden_flat.shape: {hidden_flat.shape}, labels_flat.shape: {labels_flat.shape}')
                    for l in range(0, hidden_flat.size(0), chunk_size):
                    #    print(f"l = {l}, r = {r}")
                        r = min(l+chunk_size, hidden_flat_leaf.size(0))
                        chunk_hidden = hidden_flat_leaf[l:r]
                        chunk_logits = chunk_hidden @ self.model.embedding.weight.T
                        chunk_labels = labels_flat[l:r]
                        loss = criterion(chunk_logits, chunk_labels) * (r-l) / hidden_flat.size(0) / accumulated_steps
                        self.scaler.scale(loss).backward()
                        mean_loss += loss.item()

                hidden_flat.backward(hidden_flat_leaf.grad)
                    
                total_token += x.size(0) * x.size(1)
                if (i+1) % accumulated_steps == 0:
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    
                    self.logger.info(f"i: {i+1}, token_count: {total_token / (2**30):.6f} B, Loss: {mean_loss:.4f}")
                    text = tester.generate(prompt=None, max_len=100)
                    self.logger.info(f"Generated text: {text}")

                    loss_list.append(mean_loss)
                    token_count_list.append(total_token/(2**30))
                    plt.plot(token_count_list, loss_list)
                    plt.xlabel('total_training_token(B)')
                    plt.ylabel('loss')
                    plt.savefig(os.path.join(self.config['output_dir'], 'loss_curve.png'))
                    plt.close()

                    mean_loss = 0

                if (i+1) % config['save_steps'] == 0:
                    torch.save(self.model.state_dict(), os.path.join(self.config['output_dir'], f"model.pth"))
                    self.logger.info(f"Model saved to {os.path.join(self.config['output_dir'], f'model.pth')}")

if __name__ == '__main__':
    with open('../config.yaml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    model = Transformer(config)
    dataloader, tokenizer = create_dataloader(config)
    trainer = Trainer(model, dataloader, tokenizer, config)
    trainer.train()