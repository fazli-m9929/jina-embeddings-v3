import base64
import threading
from concurrent.futures import Future
from queue import Queue
from typing import List
from transformers import AutoModel
from .config import settings
from torch.cuda import device_count

class _EmbeddingJob:
    """
    Job Embedding to store request params and a Future for result.
    """
    def __init__(self, input_texts: List[str], future: Future, kwargs: dict):
        self.input_texts = input_texts
        self.future = future
        self.kwargs = kwargs

class EmbeddingWorker:
    """
    A singleton embedding worker that runs a model on specific device.
    Each worker loads model on cpu or specific gpu, has a private job queue and 
    runs a background thread to process jobs.  
    """
    def __init__(self, worker_idx: int):
        # Assign device: spread workers across GPUs (round-robin). 
        num_gpus = device_count()
        if num_gpus > 0:
            self.device = f"cuda:{worker_idx % num_gpus}"
        else:
            self.device = "cpu"
        
        # Load model on assigned device
        self.model = AutoModel.from_pretrained(
            settings.MODEL,
            trust_remote_code=True,
            local_files_only=True,
        ).to(self.device)
        
        # Private queue + thread for this worker
        self._queue = Queue(maxsize=settings.MAX_QUEUE_SIZE)
        self._thread = threading.Thread(target=self._process_queue, daemon=True)
        self._thread.start()
    
    def _process_queue(self):
        """
        Continpusly process jobs from queue.
        """
        while True:
            job: _EmbeddingJob = self._queue.get()
            try:
                # Compute embeddings
                embeddings = self._cumpute_embeddings(job.input_texts, **job.kwargs)
                
                # Fulfill the future with results
                job.future.set_result(embeddings)
            except Exception as e:
                job.future.set_exception(e)
            finally:
                self._queue.task_done()
    
    def _cumpute_embeddings(self, input_texts: List[str], **kwargs) -> List[float|str]:
        """
        Compute embeddings for the givven input texts.
        """
        # Map input arguments to model.encode() parameters
        encode_kwargs = {
            "sentences": input_texts,
            "task": kwargs.get("task", None),
            "truncate_dim": kwargs.get("dimentions", None),
            "truncation": kwargs.get("truncate", None),
        }
        encode_kwargs = {k: v for k, v in encode_kwargs.items() if v is not None}
        
        # Compute encoddings
        embeddings = self.model.encode(**encode_kwargs)
        
        # Handle `embedding_type`
        embedding_type = kwargs.get("embedding_type", None)
        if embedding_type == 'base64':
            embeddings = [base64.b64encode(embedding).decode("utf-8") for embedding in embeddings]
        
        return embeddings
    
    def submit(self, input_texts: List[str], **kwargs) -> Future:
        """
        Submit a batch if embedding tasks to the queue.
        """
        future = Future()
        
        # Create a job and add it to the queue
        job = _EmbeddingJob(input_texts, future, kwargs)
        self._queue.put(job)
        
        return future

class EmbeddingPool:
    """
    Manages Embedding tasks using a thread pool and a task quere
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize_worker_threads()
        return cls._instance
    
    def _initialize_worker_threads(self):
        """
        Init worker threads to process tasks.
        """
        num_workers = settings.THREAD_NUM
        self.workers = [EmbeddingWorker(i) for i in range(num_workers)]
        self._counter = 0
        self._num_workers = num_workers
    
    def submit(self, input_texts: List[str], **kwargs) -> Future:
        """
        Submit a batch of texts to the pool for embedding.
        """
        worker = self.workers[self._counter]
        self._counter = (self._counter + 1) % self._num_workers
        return worker.submit(input_texts, **kwargs)
