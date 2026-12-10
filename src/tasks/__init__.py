"""可扩展多任务插件适配层 (Task Adapter Layer).

使 BioChain-Net 核心脉冲联想网络可零侵入式扩展到任意结构化信息提取、意图槽位填充或序列关联任务。
"""

from .base_task import (
    BaseTaskAdapter,
    GenericRegexSlotTask,
    PriorSynapseRule,
    PulseReadoutContext,
    SlotRuleSpec,
    TaskOutput,
    TaskRegistry,
)
from .recipient_task import RecipientExtractionTask

__all__ = [
    "BaseTaskAdapter",
    "GenericRegexSlotTask",
    "PriorSynapseRule",
    "PulseReadoutContext",
    "SlotRuleSpec",
    "TaskOutput",
    "TaskRegistry",
    "RecipientExtractionTask",
]
