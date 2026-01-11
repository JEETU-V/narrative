"""Advanced parallel execution manager"""
import asyncio
import concurrent.futures
from concurrent.futures import TimeoutError
from typing import List, Dict, Any, Callable, Optional, Union
import logging
from dataclasses import dataclass, field
import time
from enum import Enum
import traceback
import queue
import threading

from config.settings import config

logger = logging.getLogger(__name__)

class TaskPriority(Enum):
    HIGH = 3
    MEDIUM = 2
    LOW = 1

class ExecutionMode(Enum):
    THREAD = "thread"
    PROCESS = "process"
    ASYNC = "async"

@dataclass
class Task:
    """Task representation"""
    id: str
    func: Callable
    args: tuple
    kwargs: dict
    priority: TaskPriority = TaskPriority.MEDIUM
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    
    def execute(self):
        """Execute the task"""
        return self.func(*self.args, **self.kwargs)

@dataclass
class TaskResult:
    """Task execution result"""
    task_id: str
    success: bool
    result: Any
    error: Optional[str] = None
    traceback: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

class AdvancedParallelExecutor:
    """Advanced parallel executor with task prioritization and resource management"""
    
    def __init__(self, 
                 max_workers: int = None,
                 mode: ExecutionMode = ExecutionMode.THREAD,
                 priority_enabled: bool = True):
        """
        Initialize parallel executor
        
        Args:
            max_workers: Maximum number of workers
            mode: Execution mode (thread, process, async)
            priority_enabled: Whether to enable task prioritization
        """
        self.max_workers = max_workers or config.MAX_WORKERS
        self.mode = mode
        self.priority_enabled = priority_enabled
        
        # Task management
        self.task_queue = queue.PriorityQueue() if priority_enabled else queue.Queue()
        self.results: Dict[str, TaskResult] = {}
        self.running_tasks: Dict[str, threading.Thread] = {}
        
        # Execution pools
        self.thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="ParallelExecutor"
        )
        self.process_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=self.max_workers
        )
        
        # Statistics
        self.stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "total_execution_time": 0.0,
            "avg_execution_time": 0.0,
            "queue_size": 0,
            "active_workers": 0
        }
        
        # Control flags
        self.is_running = False
        self.worker_threads: List[threading.Thread] = []
        
        logger.info(f"ParallelExecutor initialized with {self.max_workers} workers, "
                   f"mode={mode}, priority={priority_enabled}")
    
    def submit(self, 
               func: Callable, 
               *args, 
               priority: TaskPriority = TaskPriority.MEDIUM,
               timeout: Optional[float] = None,
               task_id: Optional[str] = None,
               **kwargs) -> str:
        """
        Submit a task for execution
        
        Args:
            func: Function to execute
            args: Positional arguments
            priority: Task priority
            timeout: Execution timeout in seconds
            task_id: Custom task ID
            kwargs: Keyword arguments
            
        Returns:
            Task ID
        """
        if task_id is None:
            task_id = f"task_{self.stats['total_tasks']}_{hash(func) % 1000000}"
        
        task = Task(
            id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            priority=priority,
            timeout=timeout
        )
        
        if self.priority_enabled:
            # Priority queue uses tuple (priority, insertion_order, task)
            insertion_order = self.stats["total_tasks"]
            self.task_queue.put((priority.value, insertion_order, task))
        else:
            self.task_queue.put(task)
        
        self.stats["total_tasks"] += 1
        self.stats["queue_size"] = self.task_queue.qsize()
        
        logger.debug(f"Submitted task {task_id} with priority {priority}")
        return task_id
    
    def submit_batch(self, 
                    tasks: List[Dict[str, Any]]) -> List[str]:
        """
        Submit batch of tasks
        
        Args:
            tasks: List of task specifications
            
        Returns:
            List of task IDs
        """
        task_ids = []
        for task_spec in tasks:
            task_id = self.submit(**task_spec)
            task_ids.append(task_id)
        
        logger.info(f"Submitted batch of {len(tasks)} tasks")
        return task_ids
    
    def execute_sync(self, 
                    func: Callable, 
                    *args, 
                    timeout: Optional[float] = None,
                    **kwargs) -> TaskResult:
        """
        Execute task synchronously
        
        Args:
            func: Function to execute
            args: Positional arguments
            timeout: Execution timeout
            kwargs: Keyword arguments
            
        Returns:
            TaskResult
        """
        task_id = f"sync_{hash(func) % 1000000}"
        start_time = time.time()
        
        try:
            if timeout:
                # Execute with timeout
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(func, *args, **kwargs)
                    result = future.result(timeout=timeout)
            else:
                result = func(*args, **kwargs)
            
            execution_time = time.time() - start_time
            
            task_result = TaskResult(
                task_id=task_id,
                success=True,
                result=result,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            
            task_result = TaskResult(
                task_id=task_id,
                success=False,
                result=None,
                error=str(e),
                traceback=traceback.format_exc(),
                execution_time=execution_time
            )
            
            logger.error(f"Task {task_id} failed: {e}")
        
        self._update_stats(task_result)
        return task_result
    
    async def execute_async(self, 
                          func: Callable, 
                          *args, 
                          timeout: Optional[float] = None,
                          **kwargs) -> TaskResult:
        """
        Execute task asynchronously
        
        Args:
            func: Function to execute
            args: Positional arguments
            timeout: Execution timeout
            kwargs: Keyword arguments
            
        Returns:
            TaskResult
        """
        task_id = f"async_{hash(func) % 1000000}"
        start_time = time.time()
        
        try:
            if timeout:
                # Execute with timeout
                result = await asyncio.wait_for(
                    asyncio.to_thread(func, *args, **kwargs),
                    timeout=timeout
                )
            else:
                result = await asyncio.to_thread(func, *args, **kwargs)
            
            execution_time = time.time() - start_time
            
            task_result = TaskResult(
                task_id=task_id,
                success=True,
                result=result,
                execution_time=execution_time
            )
            
        except asyncio.TimeoutError:
            execution_time = time.time() - start_time
            
            task_result = TaskResult(
                task_id=task_id,
                success=False,
                result=None,
                error="Task timeout",
                execution_time=execution_time
            )
            
            logger.error(f"Task {task_id} timed out after {timeout} seconds")
            
        except Exception as e:
            execution_time = time.time() - start_time
            
            task_result = TaskResult(
                task_id=task_id,
                success=False,
                result=None,
                error=str(e),
                traceback=traceback.format_exc(),
                execution_time=execution_time
            )
            
            logger.error(f"Task {task_id} failed: {e}")
        
        self._update_stats(task_result)
        return task_result
    
    def _worker_loop(self):
        """Worker thread that processes tasks from queue"""
        while self.is_running:
            try:
                # Get task from queue
                if self.priority_enabled:
                    _, _, task = self.task_queue.get(timeout=1)
                else:
                    task = self.task_queue.get(timeout=1)
                
                self.stats["active_workers"] += 1
                self.stats["queue_size"] = self.task_queue.qsize()
                
                # Execute task
                start_time = time.time()
                
                try:
                    if task.timeout:
                        # Execute with timeout
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                            future = executor.submit(task.execute)
                            result = future.result(timeout=task.timeout)
                    else:
                        result = task.execute()
                    
                    execution_time = time.time() - start_time
                    
                    task_result = TaskResult(
                        task_id=task.id,
                        success=True,
                        result=result,
                        execution_time=execution_time,
                        metadata=task.metadata
                    )
                    
                    logger.debug(f"Task {task.id} completed in {execution_time:.2f}s")
                    
                except concurrent.futures.TimeoutError:
                    execution_time = time.time() - start_time
                    
                    task_result = TaskResult(
                        task_id=task.id,
                        success=False,
                        result=None,
                        error="Task timeout",
                        execution_time=execution_time,
                        metadata=task.metadata
                    )
                    
                    logger.error(f"Task {task.id} timed out after {task.timeout} seconds")
                    
                except Exception as e:
                    execution_time = time.time() - start_time
                    
                    task_result = TaskResult(
                        task_id=task.id,
                        success=False,
                        result=None,
                        error=str(e),
                        traceback=traceback.format_exc(),
                        execution_time=execution_time,
                        metadata=task.metadata
                    )
                    
                    logger.error(f"Task {task.id} failed: {e}")
                
                # Store result
                self.results[task.id] = task_result
                self._update_stats(task_result)
                
                # Mark task as done
                self.task_queue.task_done()
                
                self.stats["active_workers"] -= 1
                
            except queue.Empty:
                # No tasks in queue, continue
                continue
            except Exception as e:
                logger.error(f"Worker error: {e}")
                self.stats["active_workers"] -= 1
    
    def _update_stats(self, task_result: TaskResult):
        """Update statistics with task result"""
        self.stats["completed_tasks"] += 1
        
        if not task_result.success:
            self.stats["failed_tasks"] += 1
        
        self.stats["total_execution_time"] += task_result.execution_time
        self.stats["avg_execution_time"] = (
            self.stats["total_execution_time"] / self.stats["completed_tasks"]
            if self.stats["completed_tasks"] > 0 else 0
        )
    
    def start(self):
        """Start the executor"""
        if self.is_running:
            logger.warning("Executor is already running")
            return
        
        self.is_running = True
        
        # Start worker threads
        for i in range(self.max_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"ExecutorWorker-{i}",
                daemon=True
            )
            worker.start()
            self.worker_threads.append(worker)
        
        logger.info(f"Started executor with {self.max_workers} workers")
    
    def stop(self, wait: bool = True, timeout: Optional[float] = None):
        """Stop the executor"""
        if not self.is_running:
            return
        
        self.is_running = False
        
        # Wait for workers to finish
        if wait:
            for worker in self.worker_threads:
                worker.join(timeout=timeout)
        
        # Shutdown thread pools
        self.thread_pool.shutdown(wait=wait)
        self.process_pool.shutdown(wait=wait)
        
        logger.info("Executor stopped")
    
    def wait_completion(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for all tasks to complete
        
        Args:
            timeout: Maximum time to wait
            
        Returns:
            True if all tasks completed, False if timeout
        """
        try:
            self.task_queue.join()
            return True
        except Exception:
            return False
    
    def get_result(self, task_id: str, wait: bool = False) -> Optional[TaskResult]:
        """
        Get result for a task
        
        Args:
            task_id: Task ID
            wait: Whether to wait if task not completed
            
        Returns:
            TaskResult or None
        """
        if task_id in self.results:
            return self.results[task_id]
        
        if wait:
            # Wait for task to complete
            start_time = time.time()
            while task_id not in self.results:
                if timeout and time.time() - start_time > timeout:
                    return None
                time.sleep(0.1)
            
            return self.results.get(task_id)
        
        return None
    
    def get_results(self, task_ids: List[str]) -> Dict[str, TaskResult]:
        """Get results for multiple tasks"""
        results = {}
        for task_id in task_ids:
            result = self.get_result(task_id)
            if result:
                results[task_id] = result
        return results
    
    def map(self, 
           func: Callable, 
           iterable: List,
           max_concurrent: Optional[int] = None,
           timeout: Optional[float] = None) -> List[TaskResult]:
        """
        Map function over iterable in parallel
        
        Args:
            func: Function to apply
            iterable: Items to process
            max_concurrent: Maximum concurrent executions
            timeout: Timeout per item
            
        Returns:
            List of TaskResults
        """
        if max_concurrent is None:
            max_concurrent = self.max_workers
        
        # Submit tasks
        task_ids = []
        for item in iterable:
            task_id = self.submit(func, item, timeout=timeout)
            task_ids.append(task_id)
        
        # Wait for completion
        self.wait_completion()
        
        # Collect results
        results = []
        for task_id in task_ids:
            result = self.get_result(task_id)
            if result:
                results.append(result)
        
        return results
    
    async def map_async(self, 
                       func: Callable, 
                       iterable: List,
                       max_concurrent: Optional[int] = None,
                       timeout: Optional[float] = None) -> List[TaskResult]:
        """
        Map function over iterable asynchronously
        
        Args:
            func: Function to apply
            iterable: Items to process
            max_concurrent: Maximum concurrent executions
            timeout: Timeout per item
            
        Returns:
            List of TaskResults
        """
        if max_concurrent is None:
            max_concurrent = self.max_workers
        
        # Create semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_item(item):
            async with semaphore:
                return await self.execute_async(func, item, timeout=timeout)
        
        # Process all items
        tasks = [process_item(item) for item in iterable]
        results = await asyncio.gather(*tasks)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get executor statistics"""
        stats = self.stats.copy()
        stats["is_running"] = self.is_running
        stats["worker_count"] = len(self.worker_threads)
        stats["pending_tasks"] = self.task_queue.qsize()
        return stats
    
    def clear_results(self):
        """Clear stored results"""
        self.results.clear()
        logger.info("Cleared all results")
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop(wait=True)