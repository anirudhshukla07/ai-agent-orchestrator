import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InterpreterResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    outputs: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class CodeInterpreter(BaseModel):
    timeout_seconds: float = 10.0
    blocked_modules: List[str] = Field(default_factory=lambda: ["os", "subprocess", "shutil", "socket", "urllib"])

    def execute(self, code: str, inputs: Dict[str, Any]) -> InterpreterResult:
        """Executes python code in an isolated subprocess sandbox.
        
        Injects the `inputs` dict as a global variable.
        Restricts blocked modules via built-in import override.
        Captures `outputs` variable if defined in the script.
        """
        # Create a temp directory for execution
        with tempfile.TemporaryDirectory() as temp_dir:
            script_path = os.path.join(temp_dir, "sandbox_script.py")
            output_json_path = os.path.join(temp_dir, "output.json")
            
            # Build wrapper code
            # 1. Setup restriction on import
            # 2. Inject inputs
            # 3. User code
            # 4. Save outputs
            serialized_inputs = json.dumps(inputs)
            blocked_modules_repr = repr(self.blocked_modules)
            
            wrapper_code = f"""
# Sandbox Setup
import json
import sys

# Define blocked modules
blocked = set({blocked_modules_repr})
original_import = __builtins__.__import__

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    # Check if importing a blocked module
    if name in blocked:
        raise ImportError(f"Security Policy: Import of module '{{name}}' is restricted.")
    # Check sub-modules (e.g. os.path)
    base_name = name.split('.')[0]
    if base_name in blocked:
        raise ImportError(f"Security Policy: Import of module '{{base_name}}' is restricted.")
    return original_import(name, globals, locals, fromlist, level)

# Override import
__builtins__.__import__ = restricted_import

# Inject inputs
inputs = json.loads({repr(serialized_inputs)})

# --- USER CODE BEGIN ---
{code}
# --- USER CODE END ---

# Sandbox Output Capture
try:
    if 'outputs' in globals():
        with open({repr(output_json_path)}, 'w') as f:
            json.dump(globals()['outputs'], f)
    elif 'outputs' in locals():
        with open({repr(output_json_path)}, 'w') as f:
            json.dump(locals()['outputs'], f)
except Exception as e:
    sys.stderr.write(f"Error serializing sandbox outputs: {{e}}\\n")
"""
            
            # Write script
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(wrapper_code)
                
            try:
                # Run the subprocess
                # We use sys.executable to run with the same python interpreter
                result = subprocess.run(
                    [subprocess.sys.executable, script_path],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    cwd=temp_dir
                )
                
                # Check for outputs
                outputs = {}
                if os.path.exists(output_json_path):
                    try:
                        with open(output_json_path, "r") as f:
                            outputs = json.load(f)
                    except Exception as e:
                        stderr_extra = f"\nFailed to load output JSON: {e}"
                        result.stderr += stderr_extra
                
                err_msg = None
                if result.returncode != 0:
                    err_msg = f"Process exited with code {result.returncode}"
                    
                return InterpreterResult(
                    stdout=result.stdout,
                    stderr=result.stderr,
                    exit_code=result.returncode,
                    outputs=outputs,
                    error=err_msg
                )
                
            except subprocess.TimeoutExpired as e:
                return InterpreterResult(
                    stdout=e.stdout or "",
                    stderr=e.stderr or "",
                    exit_code=-1,
                    error=f"Timeout: Code execution exceeded limit of {self.timeout_seconds} seconds."
                )
            except Exception as e:
                return InterpreterResult(
                    stdout="",
                    stderr="",
                    exit_code=-2,
                    error=f"Sandbox execution system error: {e}"
                )
