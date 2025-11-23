from datasets import load_dataset
import glob
import os

# 1. 找到所有下载的 jsonl.zst 文件

import yaml

with open("../config.yaml", "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

data_dir = os.path.join(config['data_dir'], "data") 
print(f"数据目录: {data_dir}")
# 注意：hf_hub_download 可能会保留原始目录结构，比如 ./data/skypile/data/...
# 使用递归查找
data_files = glob.glob(os.path.join(data_dir, "**/*.jsonl"), recursive=True)

if not data_files:
    print("错误：没有找到数据文件，请检查下载路径。")
    exit()

print(f"找到 {len(data_files)} 个数据文件。")

# 2. 使用 Hugging Face datasets 加载
# streaming=True 允许我们不把所有数据加载到内存中，而是像流水线一样读取
# 这对于在 4090 上预览大数据集非常重要
print("正在加载数据集 (Streaming模式)...")
dataset = load_dataset("json", data_files=data_files, split="train", streaming=True)

# 3. 预览前 5 条数据
print("\n" + "="*20 + " 数据预览 " + "="*20 + "\n")

iterator = iter(dataset)
for i in range(5):
    sample = next(iterator)
    text = sample['text']  # SkyPile 的主要字段通常是 'text'
    
    print(f"--- 样本 {i+1} ---")
    print(f"长度: {len(text)} 字符")
    print(f"内容 (前200字): {text[:1000]}...")
    print("-" * 50)

# 4. (可选) 配合 Tokenizer 查看 Token 数量
# 如果你已经下载了 Tokenizer (比如 Qwen/Qwen2.5-1.5B)
try:
    from transformers import AutoTokenizer
    model_id = "Qwen/Qwen2.5-0.5B" # 假设你用 Qwen 的 Tokenizer
    print(f"\n正在加载 Tokenizer: {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    sample_text = next(iterator)['text']
    tokens = tokenizer.encode(sample_text)
    print(f"\n--- Tokenizer 测试 ---")
    print(f"原文长度: {len(sample_text)}")
    print(f"Token 数量: {len(tokens)}")
    print(f"压缩比 (Char/Token): {len(sample_text)/len(tokens):.2f}")
    print(f"词汇量：{tokenizer.vocab_size}")
    print(f"[EOS] : {tokenizer.eos_token_id}")
    
except Exception as e:
    print(f"\n未检测到 Tokenizer 或加载失败，跳过 Token 测试。({e})")
