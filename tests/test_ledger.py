from datetime import datetime, timezone
import pytest
from orchestrator.ledger import Ledger, EventType, LedgerEvent

def test_ledger_immutability():
    ledger = Ledger()
    assert len(ledger.events) == 0
    assert ledger.state == {}

    ledger2 = ledger.append(
        event_type=EventType.NODE_STARTED,
        node_id="node_1",
        payload={"input": "test_input"}
    )
    
    # Old ledger is untouched
    assert len(ledger.events) == 0
    assert ledger.state == {}
    
    # New ledger has the event
    assert len(ledger2.events) == 1
    assert ledger2.events[0].node_id == "node_1"
    assert ledger2.events[0].index == 0


def test_ledger_hash_chain():
    ledger = Ledger()
    ledger = ledger.append(EventType.NODE_STARTED, "node_1", {"key": "val1"})
    ledger = ledger.append(EventType.THOUGHT, "node_1", {"thought": "thinking"})
    ledger = ledger.append(EventType.NODE_COMPLETED, "node_1", {"outputs": {"result": 42}})
    
    assert len(ledger.events) == 3
    
    # Hash of second event should have previous_hash pointing to first event's hash
    assert ledger.events[1].previous_hash == ledger.events[0].event_hash
    assert ledger.events[2].previous_hash == ledger.events[1].event_hash
    
    # Verify method
    assert ledger.verify() is True


def test_ledger_verification_failure():
    ledger = Ledger()
    ledger = ledger.append(EventType.NODE_STARTED, "node_1", {"key": "val1"})
    ledger = ledger.append(EventType.THOUGHT, "node_1", {"thought": "thinking"})
    
    assert ledger.verify() is True
    
    # Manually tamper with an event's payload in the tuple (needs object.__setattr__ since Pydantic model config has frozen=True)
    tampered_events = list(ledger.events)
    # Recreate the event with modified payload
    tampered_event = LedgerEvent(
        index=tampered_events[1].index,
        timestamp=tampered_events[1].timestamp,
        node_id=tampered_events[1].node_id,
        event_type=tampered_events[1].event_type,
        payload={"thought": "tampered_thought"},
        previous_hash=tampered_events[1].previous_hash,
        event_hash=tampered_events[1].event_hash # Keep the old hash to check signature validation
    )
    tampered_events[1] = tampered_event
    
    tampered_ledger = Ledger(
        events=tuple(tampered_events),
        state=ledger.state,
        checkpoints=ledger.checkpoints
    )
    
    assert tampered_ledger.verify() is False


def test_ledger_state_aggregation_and_checkpoints():
    ledger = Ledger()
    
    # Start node
    ledger = ledger.append(EventType.NODE_STARTED, "node_1", {})
    assert ledger.state == {}
    
    # Complete node with outputs
    ledger = ledger.append(EventType.NODE_COMPLETED, "node_1", {"outputs": {"x": 10, "y": 20}})
    assert ledger.state == {"x": 10, "y": 20}
    
    # Start second node
    ledger = ledger.append(EventType.NODE_STARTED, "node_2", {})
    assert ledger.state == {"x": 10, "y": 20}
    
    # Complete second node with overlapping output
    ledger = ledger.append(EventType.NODE_COMPLETED, "node_2", {"outputs": {"y": 99, "z": 300}})
    assert ledger.state == {"x": 10, "y": 99, "z": 300}
    
    # Test checkpoints
    assert ledger.get_state_at(0) == {}
    assert ledger.get_state_at(1) == {"x": 10, "y": 20}
    assert ledger.get_state_at(2) == {"x": 10, "y": 20}
    assert ledger.get_state_at(3) == {"x": 10, "y": 99, "z": 300}
    
    with pytest.raises(IndexError):
        ledger.get_state_at(4)
