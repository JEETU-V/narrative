"""
Multimodal encoder for combining text, images, and other modalities.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from dataclasses import dataclass
from PIL import Image
import torchvision.transforms as T
from transformers import AutoModel, AutoTokenizer, AutoImageProcessor

@dataclass
class MultimodalInput:
    """Container for multimodal input data."""
    text: Optional[str] = None
    text_tokens: Optional[torch.Tensor] = None
    image: Optional[Image.Image] = None
    image_features: Optional[torch.Tensor] = None
    audio: Optional[torch.Tensor] = None
    metadata: Optional[Dict] = None

class TextEncoder(nn.Module):
    """Text encoder module."""
    
    def __init__(self, model_name: str = "bert-base-uncased", 
                 pretrained: bool = True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(model_name)
        self.hidden_size = self.model.config.hidden_size
        
    def forward(self, text: Union[str, List[str]], 
                max_length: int = 512) -> Dict[str, torch.Tensor]:
        """Encode text input."""
        if isinstance(text, str):
            text = [text]
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Move to model device
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return {
            'embeddings': outputs.last_hidden_state,
            'pooled_output': outputs.pooler_output,
            'attention_mask': inputs['attention_mask']
        }
    
    def encode_batch(self, batch: List[str]) -> torch.Tensor:
        """Encode a batch of text."""
        outputs = self.forward(batch)
        return outputs['pooled_output']

class ImageEncoder(nn.Module):
    """Image encoder module."""
    
    def __init__(self, model_name: str = "google/vit-base-patch16-224",
                 pretrained: bool = True):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(model_name)
        self.hidden_size = self.model.config.hidden_size
        
        # Image transformations
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
        ])
    
    def forward(self, images: Union[Image.Image, List[Image.Image]]) -> Dict[str, torch.Tensor]:
        """Encode image input."""
        if isinstance(images, Image.Image):
            images = [images]
        
        # Preprocess images
        processed_images = []
        for img in images:
            if isinstance(img, Image.Image):
                processed_images.append(self.transform(img))
            else:
                # Assume already tensor
                processed_images.append(img)
        
        # Stack and move to device
        images_tensor = torch.stack(processed_images).to(self.model.device)
        
        # Get features
        with torch.no_grad():
            inputs = self.processor(images=images_tensor, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
        
        return {
            'embeddings': outputs.last_hidden_state,
            'pooled_output': outputs.pooler_output if hasattr(outputs, 'pooler_output') else outputs.last_hidden_state[:, 0, :]
        }
    
    def encode_batch(self, batch: List[Image.Image]) -> torch.Tensor:
        """Encode a batch of images."""
        outputs = self.forward(batch)
        return outputs['pooled_output']

class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism."""
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        # Query, Key, Value projections for cross-attention
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, 
                value: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """Cross-attention forward pass."""
        batch_size = query.size(0)
        
        # Project queries, keys, values
        Q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply attention mask
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(attention_mask == 0, float('-inf'))
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.dim
        )
        attn_output = self.out_proj(attn_output)
        
        return attn_output, attn_weights

class MultimodalFusion(nn.Module):
    """Fusion module for combining multiple modalities."""
    
    def __init__(self, text_dim: int, image_dim: int, hidden_dim: int = 512,
                 fusion_type: str = 'concat'):
        super().__init__()
        self.fusion_type = fusion_type
        
        if fusion_type == 'concat':
            self.fusion_layer = nn.Sequential(
                nn.Linear(text_dim + image_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim)
            )
        elif fusion_type == 'cross_attention':
            self.cross_attn = CrossModalAttention(hidden_dim)
            self.text_proj = nn.Linear(text_dim, hidden_dim)
            self.image_proj = nn.Linear(image_dim, hidden_dim)
            self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        elif fusion_type == 'gated':
            self.text_proj = nn.Linear(text_dim, hidden_dim)
            self.image_proj = nn.Linear(image_dim, hidden_dim)
            self.gate = nn.Sequential(
                nn.Linear(text_dim + image_dim, hidden_dim),
                nn.Sigmoid()
            )
            self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, text_features: torch.Tensor, 
                image_features: torch.Tensor) -> torch.Tensor:
        """Fuse text and image features."""
        if self.fusion_type == 'concat':
            combined = torch.cat([text_features, image_features], dim=-1)
            fused = self.fusion_layer(combined)
            
        elif self.fusion_type == 'cross_attention':
            text_proj = self.text_proj(text_features)
            image_proj = self.image_proj(image_features)
            
            # Cross-attention: text attends to image
            fused, _ = self.cross_attn(text_proj, image_proj, image_proj)
            fused = self.output_proj(fused)
            
        elif self.fusion_type == 'gated':
            text_proj = self.text_proj(text_features)
            image_proj = self.image_proj(image_features)
            
            # Compute gate
            gate_input = torch.cat([text_features, image_features], dim=-1)
            gate = self.gate(gate_input)
            
            # Gated fusion
            fused = gate * text_proj + (1 - gate) * image_proj
            fused = self.output_proj(fused)
        
        return fused

class MultimodalEncoder(nn.Module):
    """Main multimodal encoder class."""
    
    def __init__(self, text_model_name: str = "bert-base-uncased",
                 image_model_name: str = "google/vit-base-patch16-224",
                 fusion_type: str = 'gated',
                 hidden_dim: int = 512,
                 num_classes: int = None):
        super().__init__()
        
        # Initialize encoders
        self.text_encoder = TextEncoder(text_model_name)
        self.image_encoder = ImageEncoder(image_model_name)
        
        # Fusion module
        self.fusion = MultimodalFusion(
            text_dim=self.text_encoder.hidden_size,
            image_dim=self.image_encoder.hidden_size,
            hidden_dim=hidden_dim,
            fusion_type=fusion_type
        )
        
        # Classification head (if needed)
        if num_classes is not None:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, num_classes)
            )
        else:
            self.classifier = None
        
        # Projection heads for contrastive learning
        self.text_projection = nn.Sequential(
            nn.Linear(self.text_encoder.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.image_projection = nn.Sequential(
            nn.Linear(self.image_encoder.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.joint_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
    
    def forward(self, multimodal_input: MultimodalInput, 
                return_modalities: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass with multimodal input."""
        outputs = {}
        
        # Encode text if provided
        if multimodal_input.text is not None:
            text_outputs = self.text_encoder(multimodal_input.text)
            text_features = text_outputs['pooled_output']
            text_projected = self.text_projection(text_features)
            outputs['text_features'] = text_features
            outputs['text_projected'] = text_projected
        
        # Encode image if provided
        if multimodal_input.image is not None:
            image_outputs = self.image_encoder(multimodal_input.image)
            image_features = image_outputs['pooled_output']
            image_projected = self.image_projection(image_features)
            outputs['image_features'] = image_features
            outputs['image_projected'] = image_projected
        
        # Fuse modalities if both are present
        if multimodal_input.text is not None and multimodal_input.image is not None:
            fused_features = self.fusion(text_features, image_features)
            joint_projected = self.joint_projection(fused_features)
            
            outputs['fused_features'] = fused_features
            outputs['joint_projected'] = joint_projected
            
            # Classification if classifier exists
            if self.classifier is not None:
                outputs['logits'] = self.classifier(fused_features)
        
        # Return individual modalities if requested
        if return_modalities:
            return outputs
        
        # Return fused features by default
        return outputs.get('fused_features', 
                          outputs.get('text_features', 
                                     outputs.get('image_features', None)))
    
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """Encode only text."""
        outputs = self.text_encoder(text)
        return self.text_projection(outputs['pooled_output'])
    
    def encode_image(self, image: Union[Image.Image, List[Image.Image]]) -> torch.Tensor:
        """Encode only image."""
        outputs = self.image_encoder(image)
        return self.image_projection(outputs['pooled_output'])
    
    def compute_cross_modal_similarity(self, text: str, image: Image.Image) -> float:
        """Compute similarity between text and image."""
        text_features = self.encode_text(text)
        image_features = self.encode_image(image)
        
        # Normalize
        text_features = F.normalize(text_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)
        
        # Compute cosine similarity
        similarity = torch.sum(text_features * image_features, dim=-1)
        
        return similarity.item()
    
    def align_modalities(self, text_batch: List[str], image_batch: List[Image.Image],
                        temperature: float = 0.07) -> torch.Tensor:
        """Compute contrastive alignment loss between text and image batches."""
        text_features = self.encode_text(text_batch)
        image_features = self.encode_image(image_batch)
        
        # Normalize
        text_features = F.normalize(text_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)
        
        # Compute similarity matrix
        logits = torch.matmul(text_features, image_features.t()) / temperature
        
        # Create labels (diagonal is positive pairs)
        batch_size = len(text_batch)
        labels = torch.arange(batch_size).to(text_features.device)
        
        # Compute cross-entropy loss
        loss_text = F.cross_entropy(logits, labels)
        loss_image = F.cross_entropy(logits.t(), labels)
        
        return (loss_text + loss_image) / 2

class TemporalMultimodalEncoder(MultimodalEncoder):
    """Multimodal encoder with temporal awareness for sequential data."""
    
    def __init__(self, *args, temporal_dim: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Temporal encoding
        self.temporal_encoder = nn.LSTM(
            input_size=self.fusion.fusion_layer[-1].out_features
            if hasattr(self.fusion, 'fusion_layer') else 512,
            hidden_size=temporal_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        self.temporal_projection = nn.Linear(temporal_dim * 2, 512)
        
    def forward_sequence(self, text_sequence: List[List[str]], 
                        image_sequence: List[List[Image.Image]]) -> Dict[str, torch.Tensor]:
        """Process sequences of multimodal data."""
        batch_size = len(text_sequence)
        seq_len = len(text_sequence[0])
        
        # Encode each timestep
        sequence_features = []
        for t in range(seq_len):
            batch_text = [text_sequence[i][t] for i in range(batch_size)]
            batch_image = [image_sequence[i][t] for i in range(batch_size)]
            
            # Get multimodal features for this timestep
            with torch.no_grad():
                text_features = self.text_encoder.encode_batch(batch_text)
                image_features = self.image_encoder.encode_batch(batch_image)
            
            # Fuse
            fused = self.fusion(text_features, image_features)
            sequence_features.append(fused)
        
        # Stack along sequence dimension
        sequence_tensor = torch.stack(sequence_features, dim=1)
        
        # Temporal encoding
        temporal_output, (hidden, cell) = self.temporal_encoder(sequence_tensor)
        
        # Use last hidden state as sequence representation
        sequence_representation = self.temporal_projection(
            torch.cat([hidden[-2], hidden[-1]], dim=-1)
        )
        
        return {
            'sequence_features': sequence_tensor,
            'temporal_output': temporal_output,
            'sequence_representation': sequence_representation
        }