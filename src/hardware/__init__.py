"""硬件探测、张量迁移与后端兼容算子抽象层."""

from .device_manager import DeviceInfo, DeviceManager

__all__ = ["DeviceInfo", "DeviceManager"]
