import pytest
from orchestrator.interpreter import CodeInterpreter


def test_interpreter_basic_execution():
    interpreter = CodeInterpreter()
    code = "print('Hello from sandbox!')"
    result = interpreter.execute(code, {})
    
    assert result.exit_code == 0
    assert "Hello from sandbox!" in result.stdout.strip()
    assert result.error is None


def test_interpreter_inputs_and_outputs():
    interpreter = CodeInterpreter()
    code = """
x = inputs.get('x', 0)
y = inputs.get('y', 0)
print(f"Adding {x} and {y}")
outputs = {'result': x + y}
"""
    result = interpreter.execute(code, {"x": 10, "y": 32})
    
    assert result.exit_code == 0
    assert "Adding 10 and 32" in result.stdout
    assert result.outputs == {"result": 42}


def test_interpreter_sandbox_import_restriction():
    interpreter = CodeInterpreter()
    
    # Try importing os (blocked)
    code = """
import os
print(os.getcwd())
"""
    result = interpreter.execute(code, {})
    assert result.exit_code != 0
    assert "Security Policy" in result.stderr
    assert "ImportError" in result.stderr

    # Try importing sys (not blocked, but custom override check)
    code = """
import math
print(math.sqrt(16))
"""
    result = interpreter.execute(code, {})
    assert result.exit_code == 0
    assert "4.0" in result.stdout


def test_interpreter_timeout():
    interpreter = CodeInterpreter(timeout_seconds=1.0)
    code = """
import time
print("Starting sleep...")
time.sleep(5)
print("Finished sleep.")
"""
    result = interpreter.execute(code, {})
    assert result.exit_code == -1
    assert "Timeout" in result.error
    assert "Finished sleep." not in result.stdout
