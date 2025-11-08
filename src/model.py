import math
import torch
import torch.nn as nn
import torch.nn.functional as F


device: str = ""
if torch.cuda.is_available():
    device = "cuda"
elif torch.xpu.is_available():
    device = "xpu"
else:
    device = "cpu"

assert device != ""


# 生成填充掩码，可用于：
# - 编码器的 Multi-Head Attention（训练和推理）；
# - 编码器-解码器交叉的 Multi-Head Attention（训练和推理）。
def create_padding_mask(seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    mask = (seq == pad_token_id).unsqueeze(1).unsqueeze(2)
    return mask


# 生成因果掩码，可用于：
# - 解码器的 Masked Multi-Head Attention（训练和推理）。
# 训练时：防止解码器在训练过程中"偷看"未来的目标序列token
# 推理时：保证自回归生成，每个时间步只能看到已生成的内容
def create_causal_mask(seq_len: int) -> torch.Tensor:
    mask = torch.triu(torch.ones((seq_len, seq_len), device=device), diagonal=1).bool()
    mask = mask.unsqueeze(0).unsqueeze(1)
    return mask


# 生成解码器掩码，可用于：
# - 解码器的 Masked Multi-Head Attention（主要训练时使用，推理时也可能需要）。
# 结合了填充掩码和因果掩码，确保解码器既不会关注填充token，也不会偷看未来信息
def create_decoder_mask(tgt_seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    _, seq_len = tgt_seq.shape
    padding_mask = create_padding_mask(tgt_seq, pad_token_id)
    look_ahead_mask = create_causal_mask(seq_len)
    combined_mask = padding_mask | look_ahead_mask
    return combined_mask


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % 2 == 0
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len_q, _ = q.shape
        _, seq_len_k, _ = k.shape
        _, seq_len_v, _ = v.shape

        Q: torch.Tensor = self.w_q(q)
        K: torch.Tensor = self.w_k(k)
        V: torch.Tensor = self.w_v(v)

        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len_v, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = torch.masked_fill(scores, mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attention_dropout(attn_weights)
        output = torch.matmul(attn_weights, V)
        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len_q, self.d_model)
        )

        return self.w_o(output)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.w_2(self.dropout(F.relu(self.w_1(x))))
        return output


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        assert d_model % 2 == 0
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.multihead_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm_1 = nn.LayerNorm(d_model)
        self.norm_2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_output = self.multihead_attention(x, x, x, mask)
        x = self.norm_1(x + self.dropout(attn_output))

        ff_output = self.feed_forward(x)
        x = self.norm_2(x + self.dropout(ff_output))

        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        assert d_model % 2 == 0
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.masked_multihead_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )
        self.multihead_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm_1 = nn.LayerNorm(d_model)
        self.norm_2 = nn.LayerNorm(d_model)
        self.norm_3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        decoder_input: torch.Tensor,
        encoder_output: torch.Tensor,
        decoder_masked_attention_mask: torch.Tensor,
        encoder_decoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        masked_attn_output = self.masked_multihead_attention(
            decoder_input, decoder_input, decoder_input, decoder_masked_attention_mask
        )
        x = self.norm_1(decoder_input + self.dropout(masked_attn_output))

        attn_output = self.multihead_attention(
            x, encoder_output, encoder_output, encoder_decoder_attention_mask
        )
        x = self.norm_2(x + self.dropout(attn_output))

        ff_output = self.feed_forward(x)
        x = self.norm_3(x + self.dropout(ff_output))

        return x


class Embeddings(nn.Module):
    pe: torch.Tensor  # 已注册在缓冲区

    def __init__(
        self, vocab_size: int, d_model: int, dropout: float, max_len: int
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        assert seq_len <= self.pe.size(1)

        token_emb = self.token_embedding(x) * math.sqrt(self.d_model)
        pos_emb = self.pe[:, :seq_len]

        return self.dropout(token_emb + pos_emb)


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int,
        num_heads: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        pad_token_id: int,
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0
        assert d_model % num_heads == 0

        self.pad_token_id = pad_token_id
        self.d_model = d_model

        self.src_embed = Embeddings(src_vocab_size, d_model, dropout, max_len)
        self.tgt_embed = Embeddings(tgt_vocab_size, d_model, dropout, max_len)

        self.encoder = nn.ModuleList(
            [
                EncoderLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_encoder_layers)
            ]
        )

        self.decoder = nn.ModuleList(
            [
                DecoderLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_decoder_layers)
            ]
        )

        self.final_proj = nn.Linear(d_model, tgt_vocab_size)

        self._init_params()

        self.final_proj.weight = self.tgt_embed.token_embedding.weight

    def _init_params(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src_seq: torch.Tensor, tgt_seq: torch.Tensor) -> torch.Tensor:
        encoder_padding_mask = create_padding_mask(src_seq, self.pad_token_id)
        decoder_mask = create_decoder_mask(tgt_seq, self.pad_token_id)
        cross_padding_mask = create_padding_mask(src_seq, self.pad_token_id)

        src_emb = self.src_embed(src_seq)
        tgt_emb = self.tgt_embed(tgt_seq)

        encoder_output = src_emb
        for encoder_layer in self.encoder:
            encoder_output = encoder_layer(encoder_output, encoder_padding_mask)

        decoder_output = tgt_emb
        for decoder_layer in self.decoder:
            decoder_output = decoder_layer(
                decoder_output, encoder_output, decoder_mask, cross_padding_mask
            )

        logits = self.final_proj(decoder_output)
        return logits
