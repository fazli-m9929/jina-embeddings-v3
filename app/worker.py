import base64
import threading
from concurrent.futures import Future
from queue import Queue
from typing import List
import numpy as np
from .config import settings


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
        from transformers import AutoModel
        from torch.cuda import device_count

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
                embeddings = self._compute_embeddings(job.input_texts, **job.kwargs)
                
                # Fulfill the future with results
                job.future.set_result(embeddings)
            except Exception as e:
                job.future.set_exception(e)
            finally:
                self._queue.task_done()
    
    def _compute_embeddings(self, input_texts, task, truncate, dimensions, encoding_format):
        options = {"task": task, "truncate_dim": dimensions, "truncation": truncate}
        options = {k: v for k, v in options.items() if v is not None}
        embeddings = self.model.encode(sentences=input_texts, **options)
        tokenizer = self.model.tokenizer
        tokens = tokenizer(
            input_texts,
            truncation=True if truncate is None else truncate,
            max_length=tokenizer.init_kwargs.get("model_max_length", 8192),
        )
        count = sum(map(len, tokens["input_ids"]))
        if encoding_format == "base64":
            embeddings = [
                base64.b64encode(np.asarray(row, dtype="<f4").tobytes()).decode("ascii")
                for row in embeddings
            ]
        return embeddings, count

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
    def __init__(self):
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
