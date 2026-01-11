"""Advanced cache manager with multiple backends and intelligent eviction"""
import pickle
import json
import hashlib
import time
from typing import Any, Optional, Dict, List, Union, Callable
from pathlib import Path
import logging
from dataclasses import dataclass, field
from collections import OrderedDict
from enum import Enum
import redis
import diskcache

from config.paths import paths
from config.settings import config

logger = logging.getLogger(__name__)

@dataclass
class CacheEntry:
    """Cache entry with metadata"""
    key: str
    value: Any
    timestamp: float = field(default_factory=time.time)
    access_count: int = 1
    size: int = 0
    tags: List[str] = field(default_factory=list)
    
    def update_access(self):
        """Update access statistics"""
        self.access_count += 1
        self.timestamp = time.time()
    
    def estimate_size(self) -> int:
        """Estimate size of cached value"""
        try:
            return len(pickle.dumps(self.value))
        except:
            return 0

class CachePolicy(Enum):
    LRU = "lru"  # Least Recently Used
    LFU = "lfu"  # Least Frequently Used
    FIFO = "fifo"  # First In First Out
    ARC = "arc"  # Adaptive Replacement Cache

class AdvancedCacheManager:
    """Advanced cache manager with multiple backends and policies"""
    
    def __init__(self, 
                 backend: str = "memory",
                 max_size: int = 10000,
                 ttl: int = 3600,
                 policy: CachePolicy = CachePolicy.LRU):
        """
        Initialize cache manager
        
        Args:
            backend: Cache backend ("memory", "redis", "diskcache")
            max_size: Maximum number of entries
            ttl: Time to live in seconds
            policy: Eviction policy
        """
        self.backend = backend
        self.max_size = max_size
        self.ttl = ttl
        self.policy = policy
        
        # Initialize backend
        if backend == "memory":
            self.cache = OrderedDict()
            self.metadata: Dict[str, CacheEntry] = {}
        elif backend == "redis":
            self.redis_client = redis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                db=config.REDIS_DB,
                decode_responses=False
            )
            # Test connection
            try:
                self.redis_client.ping()
                logger.info("Connected to Redis cache")
            except redis.ConnectionError:
                logger.warning("Redis not available, falling back to memory cache")
                self.backend = "memory"
                self.cache = OrderedDict()
                self.metadata = {}
        elif backend == "diskcache":
            cache_dir = paths.CACHE / "diskcache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.disk_cache = diskcache.Cache(str(cache_dir))
        else:
            raise ValueError(f"Unknown cache backend: {backend}")
        
        # Statistics
        self.stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "evictions": 0,
            "size": 0
        }
        
        logger.info(f"CacheManager initialized with {backend} backend, "
                   f"max_size={max_size}, ttl={ttl}, policy={policy}")
    
    def _generate_key(self, *args, **kwargs) -> str:
        """Generate cache key from function arguments"""
        # Create a string representation
        key_parts = []
        
        # Add positional args
        for arg in args:
            if isinstance(arg, (str, int, float, bool, type(None))):
                key_parts.append(str(arg))
            else:
                key_parts.append(hashlib.md5(pickle.dumps(arg)).hexdigest())
        
        # Add keyword args
        for k, v in sorted(kwargs.items()):
            if isinstance(v, (str, int, float, bool, type(None))):
                key_parts.append(f"{k}={v}")
            else:
                key_parts.append(f"{k}={hashlib.md5(pickle.dumps(v)).hexdigest()}")
        
        # Combine and hash
        key_string = ":".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from cache"""
        value = None
        found = False
        
        if self.backend == "memory":
            if key in self.cache:
                entry = self.metadata[key]
                # Check TTL
                if time.time() - entry.timestamp < self.ttl:
                    entry.update_access()
                    value = self.cache[key]
                    found = True
                else:
                    # Expired, remove
                    self.delete(key)
        
        elif self.backend == "redis":
            try:
                cached = self.redis_client.get(f"cache:{key}")
                if cached:
                    entry_data = pickle.loads(cached)
                    # Check TTL
                    if time.time() - entry_data['timestamp'] < self.ttl:
                        value = entry_data['value']
                        found = True
                        # Update access time
                        entry_data['timestamp'] = time.time()
                        self.redis_client.setex(
                            f"cache:{key}",
                            self.ttl,
                            pickle.dumps(entry_data)
                        )
                    else:
                        self.redis_client.delete(f"cache:{key}")
            except redis.RedisError as e:
                logger.error(f"Redis error: {e}")
        
        elif self.backend == "diskcache":
            if key in self.disk_cache:
                entry = self.disk_cache[key]
                if time.time() - entry['timestamp'] < self.ttl:
                    value = entry['value']
                    found = True
                    # Update access time
                    entry['timestamp'] = time.time()
                    self.disk_cache[key] = entry
                else:
                    del self.disk_cache[key]
        
        # Update statistics
        if found:
            self.stats["hits"] += 1
            return value
        else:
            self.stats["misses"] += 1
            return default
    
    def set(self, key: str, value: Any, tags: List[str] = None):
        """Set value in cache"""
        entry = CacheEntry(key=key, value=value, tags=tags or [])
        entry.size = entry.estimate_size()
        
        if self.backend == "memory":
            # Check if we need to evict
            if len(self.cache) >= self.max_size:
                self._evict()
            
            self.cache[key] = value
            self.metadata[key] = entry
            self.stats["size"] = len(self.cache)
        
        elif self.backend == "redis":
            try:
                entry_data = {
                    'value': value,
                    'timestamp': entry.timestamp,
                    'tags': entry.tags,
                    'access_count': entry.access_count
                }
                self.redis_client.setex(
                    f"cache:{key}",
                    self.ttl,
                    pickle.dumps(entry_data)
                )
            except redis.RedisError as e:
                logger.error(f"Redis error: {e}")
        
        elif self.backend == "diskcache":
            if len(self.disk_cache) >= self.max_size:
                self._evict_diskcache()
            
            self.disk_cache[key] = {
                'value': value,
                'timestamp': entry.timestamp,
                'tags': entry.tags,
                'access_count': entry.access_count
            }
        
        self.stats["sets"] += 1
    
    def delete(self, key: str):
        """Delete value from cache"""
        if self.backend == "memory":
            if key in self.cache:
                del self.cache[key]
                del self.metadata[key]
                self.stats["size"] = len(self.cache)
        
        elif self.backend == "redis":
            try:
                self.redis_client.delete(f"cache:{key}")
            except redis.RedisError as e:
                logger.error(f"Redis error: {e}")
        
        elif self.backend == "diskcache":
            if key in self.disk_cache:
                del self.disk_cache[key]
    
    def clear(self, pattern: str = "*"):
        """Clear cache entries matching pattern"""
        if self.backend == "memory":
            keys_to_delete = [k for k in self.cache.keys() if pattern in k]
            for key in keys_to_delete:
                self.delete(key)
        
        elif self.backend == "redis":
            try:
                keys = self.redis_client.keys(f"cache:{pattern}")
                if keys:
                    self.redis_client.delete(*keys)
            except redis.RedisError as e:
                logger.error(f"Redis error: {e}")
        
        elif self.backend == "diskcache":
            keys_to_delete = [k for k in self.disk_cache if pattern in k]
            for key in keys_to_delete:
                del self.disk_cache[key]
        
        logger.info(f"Cleared cache entries matching pattern: {pattern}")
    
    def clear_by_tag(self, tag: str):
        """Clear cache entries with specific tag"""
        count = 0
        
        if self.backend == "memory":
            keys_to_delete = [
                k for k, entry in self.metadata.items()
                if tag in entry.tags
            ]
            for key in keys_to_delete:
                self.delete(key)
                count += 1
        
        elif self.backend == "redis":
            try:
                # This is inefficient for Redis - consider using Redis sets for tags
                cursor = 0
                while True:
                    cursor, keys = self.redis_client.scan(
                        cursor=cursor,
                        match="cache:*"
                    )
                    for key in keys:
                        entry_data = pickle.loads(self.redis_client.get(key))
                        if tag in entry_data.get('tags', []):
                            self.redis_client.delete(key)
                            count += 1
                    if cursor == 0:
                        break
            except redis.RedisError as e:
                logger.error(f"Redis error: {e}")
        
        elif self.backend == "diskcache":
            for key in self.disk_cache:
                entry = self.disk_cache[key]
                if tag in entry.get('tags', []):
                    del self.disk_cache[key]
                    count += 1
        
        logger.info(f"Cleared {count} cache entries with tag: {tag}")
    
    def _evict(self):
        """Evict entries based on policy"""
        if not self.cache:
            return
        
        if self.policy == CachePolicy.LRU:
            # Remove least recently used
            key_to_remove = next(iter(self.cache))
        elif self.policy == CachePolicy.LFU:
            # Remove least frequently used
            key_to_remove = min(
                self.metadata.items(),
                key=lambda x: x[1].access_count
            )[0]
        elif self.policy == CachePolicy.FIFO:
            # Remove oldest
            key_to_remove = next(iter(self.cache))
        elif self.policy == CachePolicy.ARC:
            # Adaptive Replacement Cache - simplified version
            # Track both recent and frequent entries
            if len(self.cache) >= self.max_size:
                # Simple LRU for now
                key_to_remove = next(iter(self.cache))
        
        self.delete(key_to_remove)
        self.stats["evictions"] += 1
    
    def _evict_diskcache(self):
        """Evict entries from diskcache"""
        # Simple LRU eviction for diskcache
        if len(self.disk_cache) >= self.max_size:
            # Get oldest key (approximation)
            for key in self.disk_cache:
                del self.disk_cache[key]
                self.stats["evictions"] += 1
                break
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        stats = self.stats.copy()
        
        # Add backend-specific stats
        if self.backend == "memory":
            stats["backend"] = "memory"
            stats["current_size"] = len(self.cache)
            stats["metadata_size"] = len(self.metadata)
        
        elif self.backend == "redis":
            stats["backend"] = "redis"
            try:
                stats["redis_info"] = self.redis_client.info()
            except:
                stats["redis_info"] = "unavailable"
        
        elif self.backend == "diskcache":
            stats["backend"] = "diskcache"
            stats["disk_size"] = len(self.disk_cache)
        
        # Calculate hit rate
        total = stats["hits"] + stats["misses"]
        stats["hit_rate"] = stats["hits"] / total if total > 0 else 0
        
        return stats
    
    def cached(self, 
              ttl: Optional[int] = None,
              tags: Optional[List[str]] = None,
              key_func: Optional[Callable] = None):
        """
        Decorator for caching function results
        
        Args:
            ttl: Time to live in seconds (overrides instance ttl)
            tags: Tags for cache entry
            key_func: Custom key generation function
        """
        def decorator(func):
            def wrapper(*args, **kwargs):
                # Generate cache key
                if key_func:
                    cache_key = key_func(*args, **kwargs)
                else:
                    cache_key = self._generate_key(func.__name__, *args, **kwargs)
                
                # Try to get from cache
                cached_result = self.get(cache_key)
                if cached_result is not None:
                    return cached_result
                
                # Execute function
                result = func(*args, **kwargs)
                
                # Store in cache
                self.set(cache_key, result, tags or [])
                
                return result
            
            return wrapper
        
        return decorator
    
    def prefetch(self, keys: List[str], loader_func: Callable) -> Dict[str, Any]:
        """
        Prefetch multiple keys, loading missing ones
        
        Args:
            keys: List of cache keys
            loader_func: Function to load missing keys (takes list of missing keys)
            
        Returns:
            Dictionary of key -> value
        """
        results = {}
        missing_keys = []
        
        # Try to get from cache
        for key in keys:
            value = self.get(key)
            if value is not None:
                results[key] = value
            else:
                missing_keys.append(key)
        
        # Load missing keys
        if missing_keys:
            loaded = loader_func(missing_keys)
            for key in missing_keys:
                if key in loaded:
                    results[key] = loaded[key]
                    self.set(key, loaded[key])
        
        return results
    
    def save_to_disk(self, file_path: Path):
        """Save memory cache to disk"""
        if self.backend != "memory":
            logger.warning("save_to_disk only works with memory backend")
            return
        
        data = {
            'cache': dict(self.cache),
            'metadata': self.metadata,
            'stats': self.stats
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved cache to {file_path}")
    
    def load_from_disk(self, file_path: Path):
        """Load memory cache from disk"""
        if self.backend != "memory":
            logger.warning("load_from_disk only works with memory backend")
            return
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        self.cache = OrderedDict(data['cache'])
        self.metadata = data['metadata']
        self.stats = data['stats']
        
        logger.info(f"Loaded cache from {file_path}")