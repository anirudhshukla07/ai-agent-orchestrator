from datetime import datetime, timezone
import hashlib
import json
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, model_validator, ConfigDict


class EventType(str, Enum):
    NODE_STARTED = "node_started"
    THOUGHT = "thought"
    TOOL_CALL = "tool_call"
    TOOL_RESPONSE = "tool_response"
    NODE_COMPLETED = "node_completed"
    NODE_SKIPPED = "node_skipped"
    ERROR = "error"


class LedgerEvent(BaseModel):
    index: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    node_id: str
    event_type: EventType
    payload: Dict[str, Any]
    previous_hash: Optional[str] = None
    event_hash: Optional[str] = None

    model_config = ConfigDict(frozen=True)

    def calculate_hash(self) -> str:
        """Calculate SHA-256 hash of the event's components."""
        # Convert timestamp to ISO string in UTC
        ts_str = self.timestamp.isoformat()
        
        # Serialize payload deterministically
        payload_json = json.dumps(self.payload, sort_keys=True)
        
        raw_data = f"{self.index}|{ts_str}|{self.node_id}|{self.event_type.value}|{payload_json}|{self.previous_hash or ''}"
        return hashlib.sha256(raw_data.encode("utf-8")).hexdigest()

    def with_hash(self, prev_hash: Optional[str]) -> "LedgerEvent":
        """Returns a new LedgerEvent instance with the hashes computed and populated."""
        # Create a new dictionary representation to rebuild
        data = self.model_dump()
        data["previous_hash"] = prev_hash
        # Re-initialize to validate
        temp_event = LedgerEvent(**data)
        computed_hash = temp_event.calculate_hash()
        
        data["event_hash"] = computed_hash
        return LedgerEvent(**data)


class Ledger(BaseModel):
    events: Tuple[LedgerEvent, ...] = Field(default_factory=tuple)
    state: Dict[str, Any] = Field(default_factory=dict)
    checkpoints: Dict[int, Dict[str, Any]] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)

    def append(self, event_type: EventType, node_id: str, payload: Dict[str, Any]) -> "Ledger":
        """Appends a new event, calculates its hash, updates state and returns a new Ledger checkpoint."""
        next_index = len(self.events)
        prev_hash = self.events[-1].event_hash if self.events else None
        
        # Instantiate raw event
        raw_event = LedgerEvent(
            index=next_index,
            node_id=node_id,
            event_type=event_type,
            payload=payload
        )
        
        # Compute proper hash link
        hashed_event = raw_event.with_hash(prev_hash)
        
        # Build new events tuple
        new_events = self.events + (hashed_event,)
        
        # Compute new state delta
        new_state = dict(self.state)
        if event_type == EventType.NODE_COMPLETED:
            # Merge output delta into state
            outputs = payload.get("outputs", {})
            if isinstance(outputs, dict):
                new_state.update(outputs)
                
        # Record checkpoint
        new_checkpoints = dict(self.checkpoints)
        new_checkpoints[next_index] = new_state
        
        return Ledger(
            events=new_events,
            state=new_state,
            checkpoints=new_checkpoints
        )

    def get_slice(self, start_index: int, end_index: Optional[int] = None) -> List[LedgerEvent]:
        """Returns a list of events in the specified range [start_index, end_index)."""
        if end_index is None:
            return list(self.events[start_index:])
        return list(self.events[start_index:end_index])

    def verify(self) -> bool:
        """Verifies the integrity of the hash chain."""
        expected_prev_hash = None
        for i, event in enumerate(self.events):
            if event.index != i:
                return False
            if event.previous_hash != expected_prev_hash:
                return False
            computed_hash = event.calculate_hash()
            if event.event_hash != computed_hash:
                return False
            expected_prev_hash = computed_hash
        return True

    def get_state_at(self, index: int) -> Dict[str, Any]:
        """Returns the state snapshot exactly after the event at index was processed."""
        if index < 0 or index >= len(self.events):
            raise IndexError("Event index out of range")
        return self.checkpoints[index]
