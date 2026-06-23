import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY", "dummy-key")
LLM_MODEL = os.getenv("LLM_MODEL", "kr/claude-sonnet-4.5")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:20128/v1")

client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)

def get_llm_response(prompt: str):
    import time
    time.sleep(0.5)  # Global sleep reduced to 0.5s for Gemini Flash speed
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content, response.usage.total_tokens
