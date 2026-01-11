"""
Custom transformer architectures for narrative analysis.
Building on standard transformers with specialized attention mechanisms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math

class NarrativeAttention(nn.Module):
    """Attention mechanism specialized for narrative understanding."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # Narrative-specific attention parameters
        self.temporal_bias = nn.Parameter(torch.zeros(num_heads, 1, 1))
        self.causal_mask_bias = nn.Parameter(torch.zeros(num_heads, 1, 1))
        
    def forward(self, query, key, value, key_padding_mask=None, 
                need_weights=False, attn_mask=None, narrative_context=None):
        batch_size, seq_len, _ = query.shape
        
        # Project queries, keys, values
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply narrative-specific biases
        if narrative_context is not None:
            temporal_bias = self._compute_temporal_bias(seq_len, narrative_context)
            attn_scores = attn_scores + temporal_bias
        
        # Apply attention mask
        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(attn_mask == 0, float('-inf'))
        
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply to values
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.embed_dim
        )
        attn_output = self.out_proj(attn_output)
        
        if need_weights:
            return attn_output, attn_weights
        return attn_output
    
    def _compute_temporal_bias(self, seq_len, narrative_context):
        """Compute temporal bias based on narrative context."""
        # Create temporal decay bias (recent tokens more important)
        temporal_decay = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0)
        temporal_decay = torch.exp(-temporal_decay / seq_len * 5)  # Exponential decay
        
        # Reshape for heads
        temporal_decay = temporal_decay.view(1, 1, seq_len, 1)
        bias = temporal_decay * self.temporal_bias
        
        return bias

class NarrativeTransformerLayer(nn.Module):
    """Transformer layer with narrative-specific modifications."""
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, 
                 dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.self_attn = NarrativeAttention(d_model, nhead, dropout)
        self.cross_attn = NarrativeAttention(d_model, nhead, dropout)
        
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        self.activation = F.relu if activation == "relu" else F.gelu
        
        # Narrative memory gate
        self.memory_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
    def forward(self, src, memory=None, src_mask=None, src_key_padding_mask=None,
                memory_mask=None, memory_key_padding_mask=None, narrative_context=None):
        # Self attention
        src2 = self.self_attn(
            src, src, src,
            key_padding_mask=src_key_padding_mask,
            attn_mask=src_mask,
            narrative_context=narrative_context
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # Cross attention with memory (if provided)
        if memory is not None:
            src2 = self.cross_attn(
                src, memory, memory,
                key_padding_mask=memory_key_padding_mask,
                attn_mask=memory_mask,
                narrative_context=narrative_context
            )
            src = src + self.dropout2(src2)
            src = self.norm2(src)
            
            # Memory gating
            gate_input = torch.cat([src, memory.mean(dim=1, keepdim=True).expand_as(src)], dim=-1)
            memory_gate = self.memory_gate(gate_input)
            src = src * memory_gate
        
        # Feedforward
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm3(src)
        
        return src

class NarrativeTransformer(nn.Module):
    """Complete narrative transformer model."""
    
    def __init__(self, d_model: int = 512, nhead: int = 8, num_layers: int = 6,
                 dim_feedforward: int = 2048, dropout: float = 0.1,
                 vocab_size: int = 30522, max_seq_len: int = 512):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        self.layers = nn.ModuleList([
            NarrativeTransformerLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.nhead = nhead
        
        # Narrative-specific output heads
        self.consistency_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        self.temporal_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3)  # past, present, future
        )
        
    def forward(self, input_ids, attention_mask=None, narrative_context=None):
        seq_len = input_ids.shape[1]
        
        # Create embeddings
        embeddings = self.embedding(input_ids) * math.sqrt(self.d_model)
        embeddings = self.positional_encoding(embeddings)
        
        # Prepare mask
        if attention_mask is not None:
            padding_mask = (attention_mask == 0)
            attn_mask = self._generate_square_subsequent_mask(seq_len).to(input_ids.device)
        else:
            padding_mask = None
            attn_mask = None
        
        # Apply transformer layers
        x = embeddings
        for layer in self.layers:
            x = layer(x, src_mask=attn_mask, src_key_padding_mask=padding_mask,
                     narrative_context=narrative_context)
        
        # Get outputs
        logits = self.output_projection(x)
        consistency_scores = self.consistency_head(x[:, 0, :])  # Use [CLS] token
        temporal_predictions = self.temporal_head(x)
        
        return {
            'logits': logits,
            'consistency_scores': consistency_scores,
            'temporal_predictions': temporal_predictions,
            'hidden_states': x
        }
    
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class MultiScaleTransformer(nn.Module):
    """Multi-scale transformer for handling different narrative granularities."""
    
    def __init__(self, base_transformer_config, num_scales=3):
        super().__init__()
        
        self.scales = nn.ModuleList([
            NarrativeTransformer(**base_transformer_config)
            for _ in range(num_scales)
        ])
        
        self.scale_fusion = nn.Sequential(
            nn.Linear(base_transformer_config['d_model'] * num_scales, 
                     base_transformer_config['d_model']),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(base_transformer_config['d_model'], 
                     base_transformer_config['d_model'] // 2),
            nn.ReLU()
        )
        
        self.output_head = nn.Linear(base_transformer_config['d_model'] // 2, 1)
        
    def forward(self, input_ids_list, attention_masks=None):
        """Process input at multiple scales."""
        scale_outputs = []
        
        for i, (scale_model, scale_input) in enumerate(zip(self.scales, input_ids_list)):
            if attention_masks is not None:
                attn_mask = attention_masks[i] if i < len(attention_masks) else None
            else:
                attn_mask = None
            
            output = scale_model(scale_input, attn_mask)
            scale_outputs.append(output['hidden_states'][:, 0, :])  # [CLS] tokens
        
        # Fuse multi-scale representations
        fused = torch.cat(scale_outputs, dim=-1)
        fused = self.scale_fusion(fused)
        final_output = self.output_head(fused)
        
        return {
            'final_output': final_output,
            'scale_outputs': scale_outputs,
            'fused_representation': fused
        }