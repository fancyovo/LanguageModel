import torch

class text_generator:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def generate(self, prompt, max_len=100):
        if prompt is None:
            prompt = "这"
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        input_ids = input_ids.reshape(1, -1)
        output_ids = input_ids
        for i in range(max_len):
            output = self.model(output_ids)
            output = output[:, -1, :]
            output = torch.softmax(output, dim=-1)  
            # 依赖output的概率来随机
            output_id = torch.multinomial(output, 1)
            output_ids = torch.cat([output_ids, output_id], dim=1)
        output_text = self.tokenizer.decode(output_ids.squeeze().tolist(), skip_special_tokens=True)
        return output_text