"""
Task tracking for active downloads and generations.
"""

from typing import Optional, Dict, List
from datetime import UTC, datetime
from dataclasses import dataclass, field


@dataclass
class DownloadTask:
    """Represents an active download task."""
    model_name: str
    status: str = "downloading"  # downloading, extracting, complete, error
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    error: Optional[str] = None


@dataclass
class GenerationTask:
    """Represents an active generation task."""
    task_id: str
    profile_id: str
    text_preview: str  # First 50 chars of text
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    stage: str = "queued"
    chunks_done: int = 0
    chunks_total: int = 0
    tokens_generated: int = 0
    generated_seconds: float = 0.0
    expected_seconds: Optional[float] = None
    progress_pct: Optional[float] = None


class TaskManager:
    """Manages active downloads and generations."""
    
    def __init__(self):
        self._active_downloads: Dict[str, DownloadTask] = {}
        self._active_generations: Dict[str, GenerationTask] = {}
    
    def start_download(self, model_name: str) -> None:
        """Mark a download as started."""
        self._active_downloads[model_name] = DownloadTask(
            model_name=model_name,
            status="downloading",
        )
    
    def complete_download(self, model_name: str) -> None:
        """Mark a download as complete."""
        if model_name in self._active_downloads:
            del self._active_downloads[model_name]
    
    def error_download(self, model_name: str, error: str) -> None:
        """Mark a download as failed."""
        if model_name in self._active_downloads:
            self._active_downloads[model_name].status = "error"
            self._active_downloads[model_name].error = error
    
    def start_generation(self, task_id: str, profile_id: str, text: str) -> None:
        """Mark a generation as started."""
        text_preview = text[:50] + "..." if len(text) > 50 else text
        self._active_generations[task_id] = GenerationTask(
            task_id=task_id,
            profile_id=profile_id,
            text_preview=text_preview,
        )
    
    def complete_generation(self, task_id: str) -> None:
        """Mark a generation as complete."""
        if task_id in self._active_generations:
            del self._active_generations[task_id]

    def update_generation_progress(
        self,
        task_id: str,
        *,
        chunks_done: Optional[int] = None,
        chunks_total: Optional[int] = None,
        tokens_generated: Optional[int] = None,
        generated_seconds: Optional[float] = None,
        expected_seconds: Optional[float] = None,
        progress_pct: Optional[float] = None,
        stage: Optional[str] = None,
    ) -> None:
        """Update live per-chunk / per-token progress for an active generation."""
        task = self._active_generations.get(task_id)
        if task is None:
            return
        if stage is not None:
            task.stage = stage
        if chunks_total is not None:
            task.chunks_total = max(0, int(chunks_total))
        if chunks_done is not None:
            task.chunks_done = max(0, int(chunks_done))
        if tokens_generated is not None:
            task.tokens_generated = max(0, int(tokens_generated))
        if generated_seconds is not None:
            task.generated_seconds = round(max(0.0, float(generated_seconds)), 1)
        if expected_seconds is not None:
            task.expected_seconds = round(max(0.1, float(expected_seconds)), 1)
        if progress_pct is not None:
            task.progress_pct = round(min(100.0, max(0.0, float(progress_pct))), 1)
        elif task.chunks_total > 0:
            task.progress_pct = round(
                min(100.0, max(0.0, (task.chunks_done / task.chunks_total) * 100.0)),
                1,
            )

    def get_generation_progress(self, task_id: str) -> Optional[Dict]:
        """Return live progress dict for an active generation, if tracked."""
        task = self._active_generations.get(task_id)
        if task is None:
            return None
        return {
            "stage": task.stage,
            "chunks_done": task.chunks_done,
            "chunks_total": task.chunks_total,
            "tokens_generated": task.tokens_generated,
            "generated_seconds": task.generated_seconds,
            "expected_seconds": task.expected_seconds,
            "progress_pct": task.progress_pct,
        }
    
    def get_active_downloads(self) -> List[DownloadTask]:
        """Get all active downloads."""
        return list(self._active_downloads.values())

    def get_pending_downloads(self) -> List[DownloadTask]:
        """Get downloads that are still in flight.

        Excludes errored tasks, which stay in the active list so the
        error/retry UI can show them but must not be reported as
        "downloading" by /models/status.
        """
        return [
            task
            for task in self._active_downloads.values()
            if task.status in ("downloading", "extracting")
        ]
    
    def get_active_generations(self) -> List[GenerationTask]:
        """Get all active generations."""
        return list(self._active_generations.values())
    
    def cancel_download(self, model_name: str) -> bool:
        """Cancel/dismiss a download task (removes it from active list)."""
        return self._active_downloads.pop(model_name, None) is not None

    def clear_all(self) -> None:
        """Clear all download and generation tasks."""
        self._active_downloads.clear()
        self._active_generations.clear()

    def is_download_active(self, model_name: str) -> bool:
        """Check if a download is active."""
        return model_name in self._active_downloads
    
    def is_generation_active(self, task_id: str) -> bool:
        """Check if a generation is active."""
        return task_id in self._active_generations


# Global task manager instance
_task_manager: Optional[TaskManager] = None


def get_task_manager() -> TaskManager:
    """Get or create the global task manager."""
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager
