import torch.nn as nn
import torch.optim as optim

class TextTimeFusionModel(nn.Module):
    def __init__(self, text_hidden_size=768, seq_len=128, seq_feat_dim=1, num_classes=2, fusion_dim=256):
        super().__init__()
        # 时序编码器：简单的 1D CNN + LSTM
        self.seq_encoder = nn.Sequential(
            nn.Conv1d(seq_feat_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Flatten()
        )   # 输出 32*64 = 2048
        self.seq_fc = nn.Linear(2048, 256)

        # 文本投影（因为 LLM 嵌入维度较高，降维）
        self.text_proj = nn.Linear(text_hidden_size, 256)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(256+256, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, num_classes)
        )

    def forward(self, text_emb, seq_input):
        # text_emb: (batch, text_hidden_size)
        # seq_input: (batch, seq_len) -> 加一个特征维度 (batch, 1, seq_len)
        seq_input = seq_input.unsqueeze(1)   # (batch, 1, seq_len)
        seq_feat = self.seq_encoder(seq_input)  # (batch, 2048)
        seq_feat = self.seq_fc(seq_feat)        # (batch, 256)
        text_feat = self.text_proj(text_emb)    # (batch, 256)
        combined = torch.cat([text_feat, seq_feat], dim=1)
        logits = self.fusion(combined)
        return logits
