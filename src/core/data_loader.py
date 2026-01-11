"""Advanced data loader for narrative consistency checking"""
import json
import pickle
import csv
from typing import Dict, List, Optional, Any, Union, Generator
from pathlib import Path
from dataclasses import dataclass, asdict
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from tqdm import tqdm

from config.paths import paths
from config.settings import config
from config.constants import ConsistencyLabel

logger = logging.getLogger(__name__)

@dataclass
class NarrativeData:
    """Data class for narrative information"""
    story_id: str
    novel_text: str
    backstory: str
    consistency_label: Optional[ConsistencyLabel] = None
    metadata: Optional[Dict[str, Any]] = None
    chunks: Optional[List[Dict]] = None
    character_info: Optional[Dict] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = asdict(self)
        if self.consistency_label:
            result['consistency_label'] = self.consistency_label.value
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NarrativeData':
        """Create from dictionary"""
        if 'consistency_label' in data and isinstance(data['consistency_label'], int):
            data['consistency_label'] = ConsistencyLabel(data['consistency_label'])
        return cls(**data)

class EnhancedNarrativeLoader:
    """Enhanced data loader with multiple formats and streaming support"""
    
    def __init__(self, config):
        self.config = config
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_WORKERS)
        self.cache = {}
        logger.info("EnhancedNarrativeLoader initialized")
    
    def load_single_narrative(self, 
                            novel_text: str, 
                            backstory: str,
                            story_id: Optional[str] = None) -> NarrativeData:
        """Load single narrative"""
        if story_id is None:
            story_id = f"story_{hash(novel_text + backstory) % 1000000}"
        
        return NarrativeData(
            story_id=story_id,
            novel_text=novel_text,
            backstory=backstory,
            metadata={
                "novel_length": len(novel_text),
                "backstory_length": len(backstory),
                "chunk_count": len(novel_text) // self.config.CHUNK_SIZE + 1
            }
        )
    
    def load_from_file(self, file_path: Union[str, Path]) -> List[NarrativeData]:
        """Load narratives from file"""
        file_path = Path(file_path)
        logger.info(f"Loading narratives from {file_path}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_path.suffix == '.json':
            return self._load_from_json(file_path)
        elif file_path.suffix == '.csv':
            return self._load_from_csv(file_path)
        elif file_path.suffix == '.parquet':
            return self._load_from_parquet(file_path)
        elif file_path.suffix == '.pkl':
            return self._load_from_pickle(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def _load_from_json(self, file_path: Path) -> List[NarrativeData]:
        """Load from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        narratives = []
        if isinstance(data, list):
            for item in data:
                narratives.append(self._parse_json_item(item))
        elif isinstance(data, dict):
            if 'narratives' in data:
                for item in data['narratives']:
                    narratives.append(self._parse_json_item(item))
            else:
                # Assume each key is a story
                for story_id, item in data.items():
                    item['story_id'] = story_id
                    narratives.append(self._parse_json_item(item))
        
        logger.info(f"Loaded {len(narratives)} narratives from JSON")
        return narratives
    
    def _parse_json_item(self, item: Dict) -> NarrativeData:
        """Parse JSON item into NarrativeData"""
        try:
            return NarrativeData.from_dict(item)
        except Exception as e:
            logger.error(f"Failed to parse JSON item: {e}")
            raise
    
    def _load_from_csv(self, file_path: Path) -> List[NarrativeData]:
        """Load from CSV file"""
        df = pd.read_csv(file_path)
        narratives = []
        
        required_columns = ['novel_text', 'backstory']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        for idx, row in df.iterrows():
            narrative = NarrativeData(
                story_id=row.get('story_id', f"story_{idx}"),
                novel_text=row['novel_text'],
                backstory=row['backstory'],
                consistency_label=ConsistencyLabel(row['label']) if 'label' in row else None,
                metadata={k: v for k, v in row.items() 
                         if k not in ['novel_text', 'backstory', 'label', 'story_id']}
            )
            narratives.append(narrative)
        
        logger.info(f"Loaded {len(narratives)} narratives from CSV")
        return narratives
    
    def _load_from_parquet(self, file_path: Path) -> List[NarrativeData]:
        """Load from Parquet file"""
        df = pd.read_parquet(file_path)
        narratives = []
        
        for idx, row in df.iterrows():
            narrative = NarrativeData(
                story_id=row.get('story_id', f"story_{idx}"),
                novel_text=row['novel_text'],
                backstory=row['backstory'],
                consistency_label=ConsistencyLabel(row['label']) if 'label' in row else None
            )
            narratives.append(narrative)
        
        logger.info(f"Loaded {len(narratives)} narratives from Parquet")
        return narratives
    
    def _load_from_pickle(self, file_path: Path) -> List[NarrativeData]:
        """Load from Pickle file"""
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, list):
            return [NarrativeData.from_dict(item) for item in data]
        elif isinstance(data, dict):
            return [NarrativeData.from_dict(data)]
        else:
            raise ValueError(f"Unexpected data type in pickle: {type(data)}")
    
    async def load_async(self, file_path: Union[str, Path]) -> List[NarrativeData]:
        """Asynchronously load narratives"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.load_from_file, file_path)
    
    def stream_narratives(self, file_path: Union[str, Path]) -> Generator[NarrativeData, None, None]:
        """Stream narratives one by one (memory efficient)"""
        file_path = Path(file_path)
        
        if file_path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc="Loading narratives"):
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            yield NarrativeData.from_dict(data)
                        except json.JSONDecodeError as e:
                            logger.error(f"JSON decode error: {e}")
                            continue
        elif file_path.suffix == '.csv':
            df = pd.read_csv(file_path, chunksize=100)
            for chunk in df:
                for _, row in chunk.iterrows():
                    yield NarrativeData(
                        story_id=row.get('story_id', f"story_{hash(row['novel_text'])}"),
                        novel_text=row['novel_text'],
                        backstory=row['backstory'],
                        consistency_label=ConsistencyLabel(row['label']) if 'label' in row else None
                    )
        else:
            # Fallback to batch loading
            narratives = self.load_from_file(file_path)
            for narrative in narratives:
                yield narrative
    
    def validate_narrative(self, narrative: NarrativeData) -> Dict[str, Any]:
        """Validate narrative data"""
        issues = []
        
        # Check text length
        if len(narrative.novel_text) > config.MAX_NOVEL_LENGTH:
            issues.append(f"Novel too long: {len(narrative.novel_text)} chars")
        
        if len(narrative.novel_text) < 100:
            issues.append(f"Novel too short: {len(narrative.novel_text)} chars")
        
        if len(narrative.backstory) < 10:
            issues.append(f"Backstory too short: {len(narrative.backstory)} chars")
        
        # Check for empty or nonsense text
        if not narrative.novel_text.strip():
            issues.append("Novel text is empty")
        
        if not narrative.backstory.strip():
            issues.append("Backstory is empty")
        
        # Check for common issues
        if narrative.novel_text.count(' ') < 10:
            issues.append("Novel appears to have insufficient content")
        
        # Security checks
        if 'http://' in narrative.novel_text or 'https://' in narrative.novel_text:
            issues.append("Novel contains URLs")
        
        if '<script>' in narrative.novel_text.lower():
            issues.append("Novel contains potential script tags")
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "novel_length": len(narrative.novel_text),
            "backstory_length": len(narrative.backstory)
        }
    
    def save_dataset(self, narratives: List[NarrativeData], 
                    output_path: Union[str, Path],
                    format: str = 'json'):
        """Save dataset to file"""
        output_path = Path(output_path)
        
        data = [narrative.to_dict() for narrative in narratives]
        
        if format == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        elif format == 'jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        elif format == 'csv':
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False, encoding='utf-8')
        elif format == 'parquet':
            df = pd.DataFrame(data)
            df.to_parquet(output_path, index=False)
        elif format == 'pkl':
            with open(output_path, 'wb') as f:
                pickle.dump(data, f)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Saved {len(narratives)} narratives to {output_path}")
    
    def create_train_val_split(self, narratives: List[NarrativeData],
                             train_ratio: float = 0.8,
                             shuffle: bool = True,
                             seed: int = 42) -> Dict[str, List[NarrativeData]]:
        """Create train/validation split"""
        if shuffle:
            import random
            random.seed(seed)
            random.shuffle(narratives)
        
        split_idx = int(len(narratives) * train_ratio)
        train_data = narratives[:split_idx]
        val_data = narratives[split_idx:]
        
        return {
            "train": train_data,
            "val": val_data
        }
    
    def get_statistics(self, narratives: List[NarrativeData]) -> Dict[str, Any]:
        """Get dataset statistics"""
        stats = {
            "total_narratives": len(narratives),
            "novel_lengths": [],
            "backstory_lengths": [],
            "labels": {},
            "avg_novel_length": 0,
            "avg_backstory_length": 0
        }
        
        if narratives:
            stats["novel_lengths"] = [len(n.novel_text) for n in narratives]
            stats["backstory_lengths"] = [len(n.backstory) for n in narratives]
            stats["avg_novel_length"] = sum(stats["novel_lengths"]) / len(narratives)
            stats["avg_backstory_length"] = sum(stats["backstory_lengths"]) / len(narratives)
            
            # Label distribution
            for narrative in narratives:
                if narrative.consistency_label:
                    label = narrative.consistency_label.value
                    stats["labels"][label] = stats["labels"].get(label, 0) + 1
        
        return stats
    
    def __del__(self):
        """Cleanup"""
        self.executor.shutdown(wait=False)