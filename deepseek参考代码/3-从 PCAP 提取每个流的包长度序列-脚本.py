from scapy.all import rdpcap, IP, TCP, UDP
from collections import defaultdict

pcap_file = "traffic.pcap"
flows = defaultdict(list)   # key: (src_ip, dst_ip, src_port, dst_port, proto)

for pkt in rdpcap(pcap_file):
    if IP in pkt:
        ip_layer = pkt[IP]
        proto = ip_layer.proto
        if proto == 6 and TCP in pkt:
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
        elif proto == 17 and UDP in pkt:
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
        else:
            continue
        flow_key = (ip_layer.src, ip_layer.dst, src_port, dst_port, proto)
        flows[flow_key].append(len(pkt))   # 包长度（字节）

# 将每个流的序列截断/补零到固定长度 L=128
L = 128
X_seq = []
flow_ids = []
for key, seq in flows.items():
    if len(seq) > L:
        seq = seq[:L]
    else:
        seq = seq + [0] * (L - len(seq))
    X_seq.append(seq)
    flow_ids.append(key)

# 保存为 numpy 数组，同时保存 flow_id 与 CSV 中样本的对应关系
# 你需要一个映射文件，因为 CSV 中的每一行也应该对应一个 flow_key

# 对齐两个模态

import pandas as pd
import numpy as np

df = pd.read_csv("your_data.csv")
flow_id_col = "flow_id"   # 例如 "192.168.1.1_10.0.0.1_12345_80_6"

# 读取预先保存的序列 numpy 数组
seq_array = np.load("pkt_sequences.npy")   # shape (N_flows, L)

# 确保 df 的行序与 seq_array 对齐，或者通过 flow_id 构建字典
flow_to_seq = {fid: seq_array[i] for i, fid in enumerate(flow_ids)}
df["seq"] = df[flow_id_col].map(flow_to_seq)

# 删除没有对应序列的行（如果有）
df = df.dropna(subset=["seq"])