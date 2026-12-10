from dotenv import load_dotenv
from groq import Groq
import os

# Load API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

# Connect to Groq
client = Groq(api_key=api_key)

# Create chatbot
messages = []

print("🤖 Groq Chatbot Started!")
print("Type 'exit' to stop.")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Groq: Goodbye! Have a nice day!")
        break

    # Store user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Get AI response
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages
    )

    bot_reply = response.choices[0].message.content

    # Store assistant response
    messages.append({
        "role": "assistant",
        "content": bot_reply
    })

    print("\nGroq:", bot_reply)
