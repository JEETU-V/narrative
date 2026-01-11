"""
Contrastive learning module for learning robust narrative embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional
import numpy as np
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class ContrastiveBatch:
    """Batch for contrastive learning."""
    anchor_embeddings: torch.Tensor
    positive_embeddings: torch.Tensor
    negative_embeddings: torch.Tensor
    labels: Optional[torch.Tensor] = None

class ContrastiveLoss(nn.Module):
    """Contrastive loss functions."""
    
    def __init__(self, temperature: float = 0.07, margin: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.cross_entropy = nn.CrossEntropyLoss()
        
    def info_nce_loss(self, anchor: torch.Tensor, positive: torch.Tensor, 
                     negative: torch.Tensor = None) -> torch.Tensor:
        """
        InfoNCE (NT-Xent) loss for contrastive learning.
        
        Args:
            anchor: Anchor embeddings [batch_size, dim]
            positive: Positive embeddings [batch_size, dim]
            negative: Negative embeddings [batch_size, num_negatives, dim] or None
        
        Returns:
            Loss value
        """
        batch_size = anchor.size(0)
        
        # Normalize embeddings
        anchor = F.normalize(anchor, dim=1)
        positive = F.normalize(positive, dim=1)
        
        # Compute positive logits
        pos_logits = torch.sum(anchor * positive, dim=1) / self.temperature
        
        if negative is not None:
            # Normalize negatives
            negative = negative.view(-1, negative.size(-1))
            negative = F.normalize(negative, dim=1)
            
            # Compute negative logits
            neg_logits = torch.matmul(anchor, negative.t()) / self.temperature
            
            # Combine logits
            logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
        else:
            # Use other samples in batch as negatives
            logits = torch.matmul(anchor, positive.t()) / self.temperature
            # Mask out self-comparisons
            mask = torch.eye(batch_size, dtype=torch.bool).to(anchor.device)
            logits = logits.masked_fill(mask, float('-inf'))
        
        # Labels: 0 for positive pairs
        labels = torch.zeros(batch_size, dtype=torch.long).to(anchor.device)
        
        return self.cross_entropy(logits, labels)
    
    def triplet_loss(self, anchor: torch.Tensor, positive: torch.Tensor, 
                    negative: torch.Tensor) -> torch.Tensor:
        """
        Triplet loss for contrastive learning.
        
        Args:
            anchor: Anchor embeddings
            positive: Positive embeddings
            negative: Negative embeddings
        
        Returns:
            Loss value
        """
        pos_distance = F.pairwise_distance(anchor, positive)
        neg_distance = F.pairwise_distance(anchor, negative)
        
        loss = torch.relu(pos_distance - neg_distance + self.margin)
        return loss.mean()
    
    def supervised_contrastive_loss(self, embeddings: torch.Tensor, 
                                   labels: torch.Tensor) -> torch.Tensor:
        """
        Supervised contrastive loss.
        
        Args:
            embeddings: Input embeddings [batch_size, dim]
            labels: Class labels [batch_size]
        
        Returns:
            Loss value
        """
        batch_size = embeddings.size(0)
        
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(embeddings, embeddings.t()) / self.temperature
        
        # Create mask for positive pairs (same class)
        label_matrix = labels.unsqueeze(0) == labels.unsqueeze(1)
        # Exclude self
        label_matrix.fill_diagonal_(False)
        
        # Compute loss
        exp_sim = torch.exp(similarity_matrix)
        
        # Sum over positives
        pos_sum = torch.sum(exp_sim * label_matrix.float(), dim=1)
        
        # Sum over all pairs (excluding self)
        all_sum = torch.sum(exp_sim, dim=1) - torch.exp(similarity_matrix.diag())
        
        # Avoid division by zero
        pos_sum = torch.clamp(pos_sum, min=1e-8)
        all_sum = torch.clamp(all_sum, min=1e-8)
        
        loss = -torch.log(pos_sum / all_sum)
        
        return loss.mean()

class ContrastiveAugmenter:
    """Data augmentation for contrastive learning."""
    
    def __init__(self, vocab_size: int, mask_token_id: int = 103):
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        
    def augment_text(self, input_ids: torch.Tensor, 
                    augmentation_type: str = 'mask') -> torch.Tensor:
        """
        Apply augmentation to text input.
        
        Args:
            input_ids: Input token IDs
            augmentation_type: Type of augmentation
        
        Returns:
            Augmented input_ids
        """
        batch_size, seq_len = input_ids.shape
        augmented = input_ids.clone()
        
        if augmentation_type == 'mask':
            # Random masking
            mask_prob = torch.rand(batch_size, seq_len)
            mask = (mask_prob < 0.15) & (input_ids != 0)  # Don't mask padding
            augmented[mask] = self.mask_token_id
            
        elif augmentation_type == 'drop':
            # Random token dropping
            drop_prob = torch.rand(batch_size, seq_len)
            drop_mask = (drop_prob < 0.1) & (input_ids != 0)
            # Replace dropped tokens with random tokens
            random_tokens = torch.randint(0, self.vocab_size, (batch_size, seq_len))
            augmented[drop_mask] = random_tokens[drop_mask]
            
        elif augmentation_type == 'shuffle':
            # Random span shuffling
            for i in range(batch_size):
                non_pad = (input_ids[i] != 0).sum().item()
                if non_pad > 10:
                    # Shuffle random spans
                    span_len = max(3, non_pad // 10)
                    num_spans = non_pad // span_len
                    
                    for _ in range(2):  # Shuffle 2 spans
                        start = torch.randint(0, non_pad - span_len, (1,)).item()
                        end = start + span_len
                        
                        # Extract and shuffle span
                        span = augmented[i, start:end].clone()
                        shuffled_idx = torch.randperm(span_len)
                        augmented[i, start:end] = span[shuffled_idx]
        
        return augmented
    
    def create_contrastive_pairs(self, batch: Dict[str, torch.Tensor], 
                               num_negatives: int = 3) -> ContrastiveBatch:
        """
        Create contrastive pairs from a batch.
        
        Args:
            batch: Input batch
            num_negatives: Number of negative samples per anchor
        
        Returns:
            ContrastiveBatch
        """
        input_ids = batch['input_ids']
        batch_size = input_ids.size(0)
        
        # Create anchor and positive through augmentation
        anchor_ids = self.augment_text(input_ids, 'mask')
        positive_ids = self.augment_text(input_ids, 'drop')
        
        # Create negative samples (from other examples in batch)
        negative_ids_list = []
        for i in range(batch_size):
            # Get indices of other examples
            other_indices = [j for j in range(batch_size) if j != i]
            if len(other_indices) >= num_negatives:
                neg_indices = np.random.choice(other_indices, num_negatives, replace=False)
            else:
                neg_indices = np.random.choice(other_indices, num_negatives, replace=True)
            
            negatives = input_ids[neg_indices]
            negative_ids_list.append(negatives)
        
        # Stack negatives
        negative_ids = torch.stack(negative_ids_list, dim=0)
        
        return ContrastiveBatch(
            anchor_embeddings=anchor_ids,
            positive_embeddings=positive_ids,
            negative_embeddings=negative_ids,
            labels=batch.get('labels', None)
        )

class ContrastiveLearner(nn.Module):
    """Main contrastive learning model."""
    
    def __init__(self, encoder: nn.Module, projection_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        encoder_dim = encoder.config.hidden_size
        
        # Projection head (maps to contrastive space)
        self.projection_head = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim),
            nn.ReLU(),
            nn.Linear(encoder_dim, projection_dim)
        )
        
        # Prediction head (for online learning)
        self.prediction_head = nn.Sequential(
            nn.Linear(projection_dim, encoder_dim),
            nn.ReLU(),
            nn.Linear(encoder_dim, projection_dim)
        )
        
        self.loss_fn = ContrastiveLoss()
        
    def forward(self, input_ids, attention_mask=None, mode='train'):
        """
        Forward pass.
        
        Args:
            mode: 'train', 'extract', or 'project'
        """
        # Get encoder outputs
        encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask)
        embeddings = encoder_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        if mode == 'extract':
            return embeddings
        
        # Project to contrastive space
        projections = self.projection_head(embeddings)
        
        if mode == 'project':
            return projections
        
        # For training, also return predictions
        predictions = self.prediction_head(projections)
        
        return {
            'embeddings': embeddings,
            'projections': projections,
            'predictions': predictions
        }
    
    def compute_loss(self, anchor_outputs, positive_outputs, negative_outputs=None):
        """Compute contrastive loss."""
        anchor_proj = anchor_outputs['projections']
        positive_proj = positive_outputs['projections']
        
        if negative_outputs is not None:
            negative_proj = negative_outputs['projections']
            loss = self.loss_fn.info_nce_loss(
                anchor_proj, positive_proj, negative_proj
            )
        else:
            loss = self.loss_fn.info_nce_loss(anchor_proj, positive_proj)
        
        return loss
    
    def compute_similarity(self, embeddings1: torch.Tensor, 
                         embeddings2: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between embeddings."""
        embeddings1 = F.normalize(embeddings1, dim=1)
        embeddings2 = F.normalize(embeddings2, dim=1)
        
        similarity = torch.sum(embeddings1 * embeddings2, dim=1)
        return similarity

class MomentumContrastiveLearner(ContrastiveLearner):
    """Momentum contrastive learning with queue."""
    
    def __init__(self, encoder: nn.Module, projection_dim: int = 128,
                 queue_size: int = 65536, momentum: float = 0.999):
        super().__init__(encoder, projection_dim)
        
        # Momentum encoder
        self.momentum_encoder = self._clone_encoder(encoder)
        self.momentum_projection_head = self._clone_projection_head()
        
        # Queue for negative samples
        self.queue_size = queue_size
        self.register_buffer('queue', torch.randn(queue_size, projection_dim))
        self.queue = F.normalize(self.queue, dim=1)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))
        
        self.momentum = momentum
        
    def _clone_encoder(self, encoder):
        """Create a clone of the encoder for momentum updates."""
        # This is a simplified implementation
        # In practice, you'd need to properly clone the encoder architecture
        return type(encoder)(encoder.config)
    
    def _clone_projection_head(self):
        """Create a clone of the projection head."""
        projection_dim = self.projection_head[-1].out_features
        encoder_dim = self.projection_head[0].in_features
        
        return nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim),
            nn.ReLU(),
            nn.Linear(encoder_dim, projection_dim)
        )
    
    @torch.no_grad()
    def _momentum_update(self):
        """Momentum update of the key encoder."""
        for param_q, param_k in zip(self.encoder.parameters(), 
                                   self.momentum_encoder.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        
        for param_q, param_k in zip(self.projection_head.parameters(),
                                   self.momentum_projection_head.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """Update the queue."""
        batch_size = keys.shape[0]
        
        ptr = int(self.queue_ptr)
        
        # Replace the keys at ptr (dequeue and enqueue)
        if ptr + batch_size > self.queue_size:
            # Handle wrap-around
            first_part = self.queue_size - ptr
            self.queue[ptr:] = keys[:first_part]
            self.queue[:batch_size - first_part] = keys[first_part:]
        else:
            self.queue[ptr:ptr + batch_size] = keys
        
        # Move pointer
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr
    
    def forward(self, input_ids, attention_mask=None):
        """Forward pass for momentum contrast."""
        # Query embeddings
        query_outputs = super().forward(input_ids, attention_mask, mode='train')
        
        # Key embeddings (with momentum encoder, no gradient)
        with torch.no_grad():
            self._momentum_update()
            key_embeddings = self.momentum_encoder(input_ids, attention_mask=attention_mask)
            key_embeddings = key_embeddings.last_hidden_state[:, 0, :]
            key_projections = self.momentum_projection_head(key_embeddings)
            key_projections = F.normalize(key_projections, dim=1)
        
        # Update queue
        self._dequeue_and_enqueue(key_projections)
        
        return {
            'query_projections': query_outputs['projections'],
            'key_projections': key_projections,
            'queue': self.queue
        }
    
    def compute_moco_loss(self, query_projections, key_projections):
        """Compute MoCo loss."""
        # Normalize query projections
        query_projections = F.normalize(query_projections, dim=1)
        
        # Positive logits
        pos_logits = torch.sum(query_projections * key_projections, dim=1)
        pos_logits = torch.exp(pos_logits / self.loss_fn.temperature)
        
        # Negative logits (from queue)
        neg_logits = torch.matmul(query_projections, self.queue.t())
        neg_logits = torch.exp(neg_logits / self.loss_fn.temperature).sum(dim=1)
        
        # Compute loss
        loss = -torch.log(pos_logits / (pos_logits + neg_logits))
        
        return loss.mean()