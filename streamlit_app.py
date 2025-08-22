import streamlit as st
import json
import os
from openai import OpenAI
from st_audiorec import st_audiorec  # pip install streamlit-audiorec
from dotenv import load_dotenv

# --- Load API key from .env ---
load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OpenAI API key not found. Please set OPENAI_API_KEY in .env file.")
    st.stop()

# Initialize OpenAI client
client = OpenAI(api_key=api_key)

# --- Load employee data ---
DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "employees.json")
with open(DATA_FILE, "r") as f:
    employees = json.load(f)

# --- Streamlit App ---
st.set_page_config(page_title="Employee AI Chatbot", layout="centered")
st.title("HR AI ASSISTANT with 🎙️ Voice")
st.markdown(
    "<p style='text-align: center; font-size: 14px; color: gray;'>Created by Sreya</p>",
    unsafe_allow_html=True
)

# --- Initialize chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Voice recording (call only once) ---
st.write("Or speak your query 👇")
wav_audio_data = st_audiorec()  # do not duplicate this call

voice_text = None
if wav_audio_data is not None:
    # Save temporary audio file
    with open("temp.wav", "wb") as f:
        f.write(wav_audio_data)

    # Transcribe audio with OpenAI Whisper
    with open("temp.wav", "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=audio_file
        )
    voice_text = transcript.text
    st.success(f"🎤 You said: {voice_text}")

# --- User input (typed or voice) ---
prompt = st.chat_input("Type your message...") or voice_text

if prompt:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build full prompt with employee data
    employee_context = json.dumps(employees, indent=2)
    full_prompt = f"""
You are an assistant for an employee database. 
Employees data:
{employee_context}

User Query: {prompt}

Answer clearly, only using the given employee data.
"""

    # Call OpenAI chat completion
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "You are a helpful assistant."}] +
                 st.session_state.messages +
                 [{"role": "user", "content": full_prompt}]
    )

    reply = response.choices[0].message.content

    # Append assistant response
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
