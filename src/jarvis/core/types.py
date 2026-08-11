"""JARVIS Core Types - Shared data structures across the system."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    WAITING_CONFIRMATION = "waiting_confirmation"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RiskLevel(str, Enum):
    """Risk assessment for tools/actions."""
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PermissionDecision(str, Enum):
    """User permission decision on a sensitive action."""
    APPROVED = "approved"
    DENIED = "denied"
    DEFERRED = "deferred"


class AgentType(str, Enum):
    """Types of agents in the system."""
    GENERAL = "general"
    COMPUTER_USE = "computer_use"
    CODING = "coding"
    RESEARCH = "research"
    BROWSER = "browser"
    VISION = "vision"
    FILE_MANAGEMENT = "file_management"
    SYSTEM_ADMIN = "system_admin"
    DATA_ANALYSIS = "data_analysis"
    EMAIL = "email"
    CALENDAR = "calendar"


class ConversationRole(str, Enum):
    """Role in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ConversationMessage(BaseModel):
    """A single message in conversation history."""
    role: ConversationRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    agent_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """A tool invocation requested by the LLM."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    tool_name: str
    args: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)


class ToolResult(BaseModel):
    """Result from tool execution."""
    tool_call_id: str
    success: bool
    output: Any
    error: Optional[str] = None
    execution_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)


class TaskResult(BaseModel):
    """Final result of a task."""
    task_id: str
    status: TaskStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)
    tool_results: List[ToolResult] = Field(default_factory=list)
    started_at: datetime
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None


@dataclass
class TaskState:
    """Mutable task state during execution."""
    task_id: str
    status: TaskStatus
    command: str
    agent_type: AgentType
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    conversation_history: List[ConversationMessage] = field(default_factory=list)
    screen_context: Optional["ScreenContext"] = None
    memory_retrieved: List["MemoryEntry"] = field(default_factory=list)
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    cancelled: bool = False

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()

    def mark_completed(self) -> None:
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now()

    def mark_failed(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.completed_at = datetime.now()

    def mark_cancelled(self) -> None:
        self.status = TaskStatus.CANCELLED
        self.completed_at = datetime.now()

    def waiting_confirmation(self) -> None:
        self.status = TaskStatus.WAITING_CONFIRMATION

    @property
    def duration(self) -> Optional[float]:
        if self.completed_at and self.started_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None


@dataclass
class ScreenContext:
    """Current screen state captured for perception."""
    screenshot: Optional[bytes] = None
    active_window: Optional[str] = None
    active_window_title: Optional[str] = None
    ocr_text: Optional[str] = None
    elements: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    changed_since_last: bool = False


@dataclass
class MemoryEntry:
    """Single entry in the memory system."""
    id: str = field(default_factory=lambda: str(uuid4()))
    entry_type: str = "general"  # task, preference, pattern, knowledge, etc.
    content: str = ""
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: Optional[datetime] = None
    relevance_score: float = 1.0
    tags: List[str] = field(default_factory=list)

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, MemoryEntry):
            return self.id == other.id
        return False
