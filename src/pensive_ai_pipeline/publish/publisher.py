from __future__ import annotations

from abc import ABC, abstractmethod

from pensive_ai_pipeline.publish.models import PublishResult, QueueManifest


class Publisher(ABC):
    @abstractmethod
    def publish(self, item: QueueManifest, markdown: str, overwrite: bool = False) -> PublishResult:
        raise NotImplementedError
