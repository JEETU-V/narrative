# src/models/attention_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class HierarchicalAttention(nn.Module):
    """Hierarchical attention for long document processing"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Word-level attention
        self.word_attention = MultiHeadAttention(
            config.hidden_size,
            config.attention_heads,
            dropout=config.dropout
        )
        
        # Sentence-level attention
        self.sentence_attention = MultiHeadAttention(
            config.hidden_size,
            config.attention_heads,
            dropout=config.dropout
        )
        
        # Chunk-level attention
        self.chunk_attention = MultiHeadAttention(
            config.hidden_size,
            config.attention_heads,
            dropout=config.dropout
        )
        
        # Cross-attention between backstory and narrative
        self.cross_attention = MultiHeadAttention(
            config.hidden_size,
            config.attention_heads,
            dropout=config.dropout
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, 3),
            nn.Softmax(dim=-1)
        )
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(config.hidden_size)
        
    def forward(self, 
                word_embeddings: torch.Tensor,
                sentence_embeddings: torch.Tensor,
                chunk_embeddings: torch.Tensor,
                backstory_embeddings: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # Add positional encoding
        word_embeddings = self.positional_encoding(word_embeddings)
        sentence_embeddings = self.positional_encoding(sentence_embeddings)
        chunk_embeddings = self.positional_encoding(chunk_embeddings)
        
        # Word-level attention
        word_output, word_attn = self.word_attention(
            word_embeddings, word_embeddings, word_embeddings,
            mask=mask
        )
        
        # Sentence-level attention
        sentence_output, sentence_attn = self.sentence_attention(
            sentence_embeddings, sentence_embeddings, sentence_embeddings,
            mask=mask
        )
        
        # Chunk-level attention
        chunk_output, chunk_attn = self.chunk_attention(
            chunk_embeddings, chunk_embeddings, chunk_embeddings,
            mask=mask
        )
        
        # Cross-attention: backstory to narrative
        cross_output, cross_attn = self.cross_attention(
            backstory_embeddings, chunk_embeddings, chunk_embeddings,
            mask=mask
        )
        
        # Learn gating weights
        combined = torch.cat([word_output.mean(dim=1), 
                              sentence_output.mean(dim=1), 
                              chunk_output.mean(dim=1)], dim=-1)
        gate_weights = self.gate(combined)
        
        # Weighted combination
        weighted_word = gate_weights[:, 0:1].unsqueeze(-1) * word_output
        weighted_sentence = gate_weights[:, 1:2].unsqueeze(-1) * sentence_output
        weighted_chunk = gate_weights[:, 2:3].unsqueeze(-1) * chunk_output
        
        final_output = weighted_word + weighted_sentence + weighted_chunk + cross_output
        
        # Attention weights for interpretability
        attention_weights = {
            'word': word_attn,
            'sentence': sentence_attn,
            'chunk': chunk_attn,
            'cross': cross_attn,
            'gate': gate_weights
        }
        
        return final_output, attention_weights

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, hidden_size, num_heads, dropout=0.1):
        super().__init__()
        assert hidden_size % num_heads == 0
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.query(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.hidden_size
        )
        
        output = self.output(context)
        
        return output, attn_weights

class PositionalEncoding(nn.Module):
    """Positional encoding for sequence order"""
    
    def __init__(self, hidden_size, max_len=5000):
        super().__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2) * 
                           (-math.log(10000.0) / hidden_size))
        
        pe = torch.zeros(max_len, hidden_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(1), :].unsqueeze(0)

class SparseAttention(nn.Module):
    """Sparse attention for efficiency with long sequences"""
    
    def __init__(self, hidden_size, num_heads, block_size=64, num_rand_blocks=3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.block_size = block_size
        self.num_rand_blocks = num_rand_blocks
        
        self.attention = MultiHeadAttention(hidden_size, num_heads)
        
    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Split into blocks
        num_blocks = seq_len // self.block_size
        if seq_len % self.block_size != 0:
            num_blocks += 1
        
        # Local attention (within block)
        local_attention_mask = self._create_local_mask(seq_len, num_blocks)
        
        # Random block attention
        random_attention_mask = self._create_random_mask(seq_len, num_blocks)
        
        # Combine masks
        combined_mask = local_attention_mask | random_attention_mask
        
        if attention_mask is not None:
            combined_mask = combined_mask & attention_mask.bool()
        
        # Apply sparse attention
        output, attn_weights = self.attention(
            hidden_states, hidden_states, hidden_states,
            mask=combined_mask.float()
        )
        
        return output, attn_weights
    
    def _create_local_mask(self, seq_len, num_blocks):
        """Create mask for local attention within blocks"""
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool)
        
        for block_idx in range(num_blocks):
            start = block_idx * self.block_size
            end = min((block_idx + 1) * self.block_size, seq_len)
            
            mask[start:end, start:end] = True
        
        return mask
    
    def _create_random_mask(self, seq_len, num_blocks):
        """Create mask for random block attention"""
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool)
        
        for i in range(num_blocks):
            # Select random blocks to attend to
            rand_blocks = torch.randperm(num_blocks)[:self.num_rand_blocks]
            
            for rand_block in rand_blocks:
                start_i = i * self.block_size
                end_i = min((i + 1) * self.block_size, seq_len)
                
                start_j = rand_block * self.block_size
                end_j = min((rand_block + 1) * self.block_size, seq_len)
                
                mask[start_i:end_i, start_j:end_j] = True
        
        return mask