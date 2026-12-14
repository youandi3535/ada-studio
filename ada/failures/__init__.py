"""ada.failures — 실패 기록 (failure_logs). 고치지 않고 남기기만 한다."""

from ada.failures.record import fingerprint, record_failure

__all__ = ["fingerprint", "record_failure"]
