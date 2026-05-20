from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn as nn

LINE = "-" * 25

MODEL_NAME = "Qwen/qwen2.5-1.5b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
text_encoder = AutoModel.from_pretrained(MODEL_NAME)



# # 冻结或微调？建议先冻结（训练快），之后可以解冻最后几层
# for param in text_encoder.parameters():
#     param.requires_grad = False


# 定义函数获取文本嵌入（取 [CLS] 向量或平均池化）
def get_text_embeddings(text_list, batch_size=16):
    all_embs = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = text_encoder(**inputs)
        # 使用 [CLS] 向量 (batch_size, hidden_dim)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        all_embs.append(cls_emb)
    return torch.cat(all_embs, dim=0)