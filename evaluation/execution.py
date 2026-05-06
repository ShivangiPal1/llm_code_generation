import os
import tempfile
import subprocess

def execute_code_safely(prompt: str, generated_code: str, test_code: str, entry_point: str) -> bool:
    """
    Safely executes the generated code along with the provided test cases.
    Returns True if the execution passes all tests, False otherwise.
    """
    # Create a temporary Python file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp_file:
        temp_filename = temp_file.name
        
        # We need to construct the complete code to run
        # Note: Depending on the dataset format, the prompt often contains the function signature
        # and docstring. However, generated_code might also include the signature if the model didn't
        # strictly follow instructions. A robust way is to just combine them. 
        # For humaneval, the generated code is usually just the body, or it might include the def.
        # We'll just concatenate them and let Python figure it out, but usually generated_code is meant 
        # to be appended to the prompt.
        
        # Combine prompt, generated code, and test cases
        full_code = f"{prompt}\n{generated_code}\n\n{test_code}\n\ncheck({entry_point})\n"
        temp_file.write(full_code)

    try:
        # Execute the temporary file in a separate subprocess
        result = subprocess.run(
            ['python3', temp_filename],
            capture_output=True,
            text=True,
            timeout=10  # 10 second timeout
        )
        
        # Check if execution was successful (exit code 0)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        # Execution timed out
        return False
    except Exception:
        # Some other error occurred
        return False
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
