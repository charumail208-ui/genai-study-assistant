
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

print("Connecting to Gemini AI...")

try:
    interaction = client.interactions.create(
        model=GEMINI_MODEL,
        input="Introduce yourself as the AI assistant of a GenAI Study Analyzer project."
    )

    print("\n========== GEMINI RESPONSE ==========\n")
    print(interaction.output_text)
    print("\n=====================================")

    print("\nGemini connection successful!")

except Exception as e:
    print("\nGemini connection failed!")
    print("Error:", e)
