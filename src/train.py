import json
import matplotlib.pyplot as plt
import pandas as pd
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from collections import Counter
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from model import Transformer


device: str = ""
if torch.cuda.is_available():
    device = "cuda"
elif torch.xpu.is_available():
    device = "xpu"
else:
    device = "cpu"

assert device != ""


WORK_DIR = (Path(__file__).parent).as_posix()
DATASET_DIR = f"{WORK_DIR}/dataset"


def load_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                data.append(json.loads(line))
    return data


# 查看数据集结构
train_data = load_jsonl(f"{DATASET_DIR}/translation2019zh_train_tiny.jsonl")
print(f"[INFO] 训练数据共 {len(train_data)} 条翻译对")
print(f"> 示例：{train_data[0]}")
print()

valid_data = load_jsonl(f"{DATASET_DIR}/translation2019zh_valid_tiny.jsonl")
print(f"[INFO] 测试数据共 {len(valid_data)} 条翻译对")
print(f"> 示例：{valid_data[0]}")
print()


def extract_sentences(jsonl_path, src_out, tgt_out):
    with open(jsonl_path, "r", encoding="utf-8") as fin, open(
        src_out, "w", encoding="utf-8"
    ) as f_src, open(tgt_out, "w", encoding="utf-8") as f_tgt:
        for line in fin:
            if line.strip():
                item = json.loads(line)
                f_src.write(item["english"] + "\n")
                f_tgt.write(item["chinese"] + "\n")


# 提取中英语料
if not (
    Path(f"{DATASET_DIR}/train.en").exists()
    and Path(f"{DATASET_DIR}/train.zh").exists()
):
    print("[INFO] 提取训练语料到：")
    print(f"> {DATASET_DIR}/train.en")
    print(f"> {DATASET_DIR}/train.zh")
    extract_sentences(
        f"{DATASET_DIR}/translation2019zh_train_tiny.jsonl",
        f"{DATASET_DIR}/train.en",
        f"{DATASET_DIR}/train.zh",
    )
    assert Path(f"{DATASET_DIR}/train.en").exists()
    print(f"[INFO] {DATASET_DIR}/train.en 构造成功")
    assert Path(f"{DATASET_DIR}/train.zh").exists()
    print(f"[INFO] {DATASET_DIR}/train.zh 构造成功")
else:
    print(f"[INFO] {DATASET_DIR}/train.en 已存在")
    print(f"[INFO] {DATASET_DIR}/train.zh 已存在")
print()

if not (
    Path(f"{DATASET_DIR}/valid.en").exists()
    and Path(f"{DATASET_DIR}/valid.zh").exists()
):
    print("[INFO] 提取验证语料到：")
    print(f"> {DATASET_DIR}/valid.en")
    print(f"> {DATASET_DIR}/valid.zh")
    extract_sentences(
        f"{DATASET_DIR}/translation2019zh_valid_tiny.jsonl",
        f"{DATASET_DIR}/valid.en",
        f"{DATASET_DIR}/valid.zh",
    )
    assert Path(f"{DATASET_DIR}/valid.en").exists()
    print(f"[INFO] {DATASET_DIR}/valid.en 构造成功")
    assert Path(f"{DATASET_DIR}/valid.zh").exists()
    print(f"[INFO] {DATASET_DIR}/valid.zh 构造成功")
else:
    print(f"[INFO] {DATASET_DIR}/valid.en 已存在")
    print(f"[INFO] {DATASET_DIR}/valid.zh 已存在")
print()


# 训练英文分词模型，采用 BPE 算法
en_vocab_size = 32_000
input_file = f"{DATASET_DIR}/train.en"
model_prefix = "bpe_en"

if not Path(f"{WORK_DIR}/{model_prefix}.model").exists():
    print("[INFO] 训练英文分词器...")
    train_args = (
        f"--input={input_file} "
        f"--model_prefix={model_prefix} "
        f"--vocab_size={en_vocab_size} "
        "--model_type=bpe "
        "--character_coverage=1.0 "
        "--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
        "--pad_piece=<pad> --unk_piece=<unk> --bos_piece=<s> --eos_piece=</s> "
    )
    spm.SentencePieceTrainer.Train(train_args)
    print("[INFO] 英文分词器训练结束")
    print(f"> 模型保存在 {WORK_DIR}/{model_prefix}.model")
    print(f"> 词汇表保存在 {WORK_DIR}/{model_prefix}.vocab")
else:
    assert Path(f"{WORK_DIR}/{model_prefix}.vocab").exists()
    print("[INFO] 英文分词器已存在，无需训练")
print()


# 构建中文词汇表，直接按字分词
def build_char_vocab(txt_file, min_freq=1):
    counter = Counter()
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            for char in line.strip():
                if char.strip():  # 跳过空格（中文通常无空格）
                    counter[char] += 1

    # 过滤低频字
    chars = [char for char, freq in counter.items() if freq >= min_freq]
    chars = ["<pad>", "<unk>", "<s>", "</s>"] + sorted(chars)
    return chars


# 保存词汇表
if not Path(f"{WORK_DIR}/vocab.zh").exists():
    print("[INFO] 构建中文词汇表...")
    chars = build_char_vocab(f"{DATASET_DIR}/train.zh", min_freq=2)
    with open(f"{WORK_DIR}/vocab.zh", "w", encoding="utf-8") as f:
        for char in chars:
            f.write(char + "\n")
    print(f"[INFO] 中文词汇表构建完成")
else:
    print("[INFO] 加载已存在的中文词汇表...")
    with open(f"{WORK_DIR}/vocab.zh", "r", encoding="utf-8") as f:
        chars = [line.strip() for line in f if line.strip()]
    print(f"[INFO] 中文词汇表加载完成")
print()


# 英文转 ID 序列
sp = spm.SentencePieceProcessor()
sp.Load(model_file=f"{WORK_DIR}/{model_prefix}.model")


def encode_en_sentence(sentence: str):
    ids = sp.Encode(input=sentence, out_type=int)
    return [2] + ids + [3]


# 中文转 ID 序列
char2id = {}
with open(f"{WORK_DIR}/vocab.zh", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        char2id[line.strip()] = i


def encode_zh_sentence(sentence: str):
    ids = []
    for char in sentence.strip():
        ids.append(char2id.get(char, char2id["<unk>"]))
    return [char2id["<s>"]] + ids + [char2id["</s>"]]


class TranslationDataset(Dataset):
    def __init__(self, src_file: str, tgt_file: str, encode_src, encode_tgt):
        with open(src_file, "r", encoding="utf-8") as f:
            self.src_sentences = [line.strip() for line in f if line.strip()]
        with open(tgt_file, "r", encoding="utf-8") as f:
            self.tgt_sentences = [line.strip() for line in f if line.strip()]

        assert len(self.src_sentences) == len(self.tgt_sentences)

        self.encode_src = encode_src
        self.encode_tgt = encode_tgt

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src_sentence = self.src_sentences[idx]
        tgt_sentence = self.tgt_sentences[idx]
        src_ids = self.encode_src(src_sentence)
        tgt_ids = self.encode_tgt(tgt_sentence)

        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(
            tgt_ids, dtype=torch.long
        )


def collate_fn(batch):
    src_seqs, tgt_seqs = zip(*batch)

    src_batch = pad_sequence(list(src_seqs), batch_first=True, padding_value=0)
    tgt_batch = pad_sequence(list(tgt_seqs), batch_first=True, padding_value=0)

    return src_batch, tgt_batch


print("[INFO] 构建训练集...")
train_dataset = TranslationDataset(
    f"{DATASET_DIR}/train.en",
    f"{DATASET_DIR}/train.zh",
    encode_en_sentence,
    encode_zh_sentence,
)
print("[INFO] 训练集构建完成")
print()

print("[INFO] 构建验证集...")
valid_dataset = TranslationDataset(
    f"{DATASET_DIR}/valid.en",
    f"{DATASET_DIR}/valid.zh",
    encode_en_sentence,
    encode_zh_sentence,
)
print("[INFO] 验证集构建完成")
print()

max_src_len = max(len(encode_en_sentence(s)) for s in train_dataset.src_sentences)
max_tgt_len = max(len(encode_zh_sentence(s)) for s in train_dataset.tgt_sentences)
print(f"[DEBUG] 最大英文长度: {max_src_len}, 最大中文长度: {max_tgt_len}")
print()


# 创建 DataLoader
batch_size = 64

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_fn,
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=collate_fn,
)

# 模型超参数
d_model = 512
num_heads = 8
num_encoder_layers = 6
num_decoder_layers = 6
d_ff = 2048
dropout = 0.1
max_len = 256
pad_token_id = 0


# 词汇表大小
en_vocab_size = sp.GetPieceSize()
zh_vocab_size = len(chars)

print(f"[INFO] 英文词汇表大小: {en_vocab_size}")
print(f"[INFO] 中文词汇表大小: {zh_vocab_size}")
print()

# 实例化模型
model = Transformer(
    src_vocab_size=en_vocab_size,
    tgt_vocab_size=zh_vocab_size,
    d_model=d_model,
    num_heads=num_heads,
    num_encoder_layers=num_encoder_layers,
    num_decoder_layers=num_decoder_layers,
    d_ff=d_ff,
    dropout=dropout,
    max_len=max_len,
    pad_token_id=pad_token_id,
)
model = model.to(device)

# 损失函数（忽略 pad_token_id）
criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)

# 优化器（Adam + 学习率调度）
optimizer = optim.Adam(
    model.parameters(),
    lr=0,
    betas=(0.9, 0.98),
    eps=1e-9,
)


# 学习率调度（Transformer 原论文的 warmup + decay）
def get_lr(step: int, d_model: int, warmup_steps: int = 4000):
    return d_model ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))


# ========== 初始化训练配置 ==========
num_epochs = 10
warmup_steps = 4000
global_step = 0

# 早停设置
patience = 3  # 连续3个epoch验证loss不下降就停止
trigger_times = 0

# 保存路径
(Path(WORK_DIR) / "model").mkdir(exist_ok=True)
(Path(WORK_DIR) / "results").mkdir(exist_ok=True)
best_model_path = f"{WORK_DIR}/model/best_transformer_model.pth"
metrics_csv_path = f"{WORK_DIR}/results/training_metrics.csv"
loss_plot_path = f"{WORK_DIR}/results/training_loss_curve.png"

# ========== 多 GPU 支持 ==========
if torch.cuda.device_count() > 1 and device == "cuda":
    print(f"[INFO] 使用 {torch.cuda.device_count()} 个 GPU!")
    model = nn.DataParallel(model)
elif torch.xpu.device_count() > 1 and device == "xpu":
    # 注意：DataParallel 对 XPU 支持有限，通常不推荐；此处仅做兼容提示
    print(f"[WARNING] 多 XPU 与 DataParallel 可能无法完全兼容")
    # 若使用 Intel GPU 且支持 `torch.xpu` 多卡，建议用 IPEX 或其他方案
    # 此处暂不启用 DataParallel for XPU
else:
    print(f"[INFO] 使用单个 {device.upper()}")

model = model.to(device)

# ========== 训练记录 ==========
train_losses = []
val_losses = []
best_val_loss = float("inf")

for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

    for src_batch, tgt_batch in progress_bar:
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)

        decoder_input = tgt_batch[:, :-1]
        decoder_target = tgt_batch[:, 1:]

        logits = model(src_batch, decoder_input)

        # 注意：若使用 DataParallel，logits 可能来自多个 GPU，但形状仍为 [B, L, V]
        loss = criterion(
            logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 更新学习率
        global_step += 1
        lr = get_lr(global_step, d_model, warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        total_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item(), "lr": f"{lr:.2e}"})

    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    print(f"[Epoch {epoch + 1}] Train Loss: {avg_train_loss:.4f}")

    # ========== 验证阶段 ==========
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for src_batch, tgt_batch in tqdm(valid_loader, desc="Validation"):
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            decoder_input = tgt_batch[:, :-1]
            decoder_target = tgt_batch[:, 1:]
            logits = model(src_batch, decoder_input)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1)
            )
            val_loss += loss.item()
    avg_val_loss = val_loss / len(valid_loader)
    val_losses.append(avg_val_loss)
    print(f"[Epoch {epoch + 1}] Val Loss: {avg_val_loss:.4f}")

    # ========== 保存最佳模型 ==========
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        # 保存时需处理 DataParallel
        raw_model: nn.Module = (
            model.module if isinstance(model, nn.DataParallel) else model
        )
        torch.save(raw_model.state_dict(), best_model_path)
        print(f"[INFO] 新最佳模型已保存，验证损失值: {best_val_loss:.4f}")
        trigger_times = 0  # 重置早停计数器
    else:
        trigger_times += 1
        print(f"[INFO] 早停计数器: {trigger_times} / {patience}")

    # ========== 早停判断 ==========
    if trigger_times >= patience:
        print(f"[INFO] 在第 {epoch + 1} 轮触发了早停机制")
        break

# ========== 保存训练曲线与指标 ==========
plt.figure(figsize=(10, 6))
epochs_range = range(1, len(train_losses) + 1)
plt.plot(epochs_range, train_losses, label="Train Loss", marker="o")
plt.plot(epochs_range, val_losses, label="Validation Loss", marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(loss_plot_path)
print(f"[INFO] 训练损失曲线已保存至：{loss_plot_path}")

metrics_df = pd.DataFrame(
    {"epoch": list(epochs_range), "train_loss": train_losses, "val_loss": val_losses}
)
metrics_df.to_csv(metrics_csv_path, index=False)
print(f"[INFO] 训练指标已保存至：{metrics_csv_path}")

print(f"[INFO] 最佳模型保存于：{best_model_path}")
print(f"[INFO] 最佳验证损失：{best_val_loss:.4f}")
