import re
from openai import OpenAI
from .llm_interface import LLMInterface
import time

class OpenRouterModel(LLMInterface):
    """
    A model implementation that uses the OpenRouter API to generate code.
    """
    def __init__(self, model_name: str, api_key: str):
        super().__init__(model_name)
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    def generate_code(self, prompt: str) -> str:
        """
        Generates code using the OpenRouter API.
        Extracts only the code block if the model wraps it in markdown.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert Python programmer. You must complete the given Python code. Provide ONLY the raw Python code to complete the function body. Do not include markdown formatting like ```python, and do not provide explanations."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,
                    max_tokens=512
                )
                
                content = response.choices[0].message.content
                
                # Clean up the output if the model still outputs markdown
                # Regex to match code within ```python ... ``` or just ``` ... ```
                code_block_match = re.search(r"```(?:python)?\s*(.*?)```", content, re.DOTALL)
                if code_block_match:
                    content = code_block_match.group(1).strip()
                else:
                    content = content.strip()
                    
                return content
            
            except Exception as e:
                print(f"Error calling API for model {self.model_name}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt) # Exponential backoff
                else:
                    print(f"Failed to generate code after {max_retries} attempts.")
                    return "    pass\n"

