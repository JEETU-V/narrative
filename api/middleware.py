"""Custom middleware for Narrative Analysis API."""

import time
import logging
from typing import Callable, Any
import json

logger = logging.getLogger(__name__)

class LoggingMiddleware:
    """Middleware for logging API requests and responses."""
    
    def __init__(self, app):
        self.app = app
    
    async def __call__(self, scope, receive, send):
        """Process ASGI scope, receive, send."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        
        start_time = time.time()
        
        # Wrap send to capture response status
        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                process_time = time.time() - start_time
                status_code = message["status"]
                path = scope.get("path", "unknown")
                method = scope.get("method", "unknown")
                
                logger.info(
                    f"{method} {path} - "
                    f"Status: {status_code} - "
                    f"Duration: {process_time:.3f}s"
                )
            
            await send(message)
        
        await self.app(scope, receive, send_wrapper)
