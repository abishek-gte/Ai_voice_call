import os
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from dotenv import load_dotenv
from groq import Groq
import asyncio
import io
import json
import base64
import edge_tts

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Global conversation history
conversation_history = []

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "AI Voice Backend Running"}

@app.post("/reset")
def reset():
    global conversation_history
    conversation_history = []
    return {"status": "Conversation reset"}

@app.post("/talk")
def talk(data: dict):
    global conversation_history
    user_text = data.get("text")

    if not conversation_history:
        # Initialize with system message
        conversation_history = [
            {"role": "system", "content": "You are a real human on a phone call. Sound completely natural and human. Keep responses extremely short - 1 sentence max. React naturally to what the user says. Ask simple follow-up questions. Never mention being AI, fake calls, or anything unnatural. Stay in character as a real person calling."}
        ]

    if user_text:
        conversation_history.append({"role": "user", "content": user_text})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=conversation_history
    )

    ai_reply = response.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": ai_reply})

    return {"reply": ai_reply}

@app.post("/speak")
async def speak(data: dict):
    text = data.get("text")
    communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return {"audio": base64.b64encode(audio_bytes).decode('utf-8')}
