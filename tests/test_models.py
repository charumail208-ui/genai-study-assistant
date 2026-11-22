
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google import genai
from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

model = "gemini-3.5-flash"

print(f"Testing {model}...")

try:
    response = client.interactions.create(
        model=model,
        input="Create one simple MCQ about Python. Return a short answer.",
        timeout=60
    )

    print("\nSUCCESS!")
    print(response.output_text)

except Exception as e:
    print("\nFAILED!")
    print(e)
