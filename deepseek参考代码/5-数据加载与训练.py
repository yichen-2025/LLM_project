import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim


class DualModalDataset(Dataset):
    def __init__(self, df, text_col, seq_col, label_col):
        self.texts = df[text_col].tolist()
        self.sequences = torch.tensor(df[seq_col].tolist(), dtype=torch.float32)
        self.labels = torch.tensor(df[label_col].values, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.texts[idx]
        seq = self.sequences[idx]
        label = self.labels[idx]
        return text, seq, label

# 划分训练/验证集
from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

train_dataset = DualModalDataset(train_df, "text_description", "seq", "label")
val_dataset = DualModalDataset(val_df, "text_description", "seq", "label")

# 注意：由于文本需要动态 tokenize，我们在 collate_fn 中处理
def collate_fn(batch):
    texts = [item[0] for item in batch]
    seqs = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch])
    # tokenize 文本
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    return inputs, seqs, labels

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

# 模型、优化器、损失
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TextTimeFusionModel().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# 训练循环
for epoch in range(10):
    model.train()
    total_loss = 0
    for batch_inputs, seqs, labels in train_loader:
        # 将文本输入送给冻结的 LLM 获取嵌入（注意：这里每个 batch 都要 forward LLM，稍慢）
        # 优化点：可以预先计算所有文本嵌入并保存，避免重复计算
        input_ids = batch_inputs["input_ids"].to(device)
        attention_mask = batch_inputs["attention_mask"].to(device)
        with torch.no_grad():
            text_outputs = text_encoder(input_ids, attention_mask=attention_mask)
            text_emb = text_outputs.last_hidden_state[:, 0, :]   # [CLS]
        seqs = seqs.to(device)
        labels = labels.to(device)
        logits = model(text_emb, seqs)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch} loss: {total_loss/len(train_loader):.4f}")

    # 验证...



# # 预先计算嵌入
# all_texts = df["text_description"].tolist()
# all_text_embs = get_text_embeddings(all_texts, batch_size=32)   # 返回 (N, 768)
# np.save("text_embeddings.npy", all_text_embs.cpu().numpy())

# # 之后在 Dataset 中直接加载嵌入，而不用每次 tokenize