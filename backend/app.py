from flask import Flask, request, jsonify  # type: ignore
from flask_cors import CORS       # type: ignore
from dotenv import load_dotenv    # type: ignore
from langchain.chat_models import init_chat_model # type: ignore
from langgraph.checkpoint.memory import InMemorySaver # type: ignore
from langchain.agents import create_agent # type: ignore
import os
import json 
import requests  # type: ignore
import base64  # type: ignore
import tempfile 
import assemblyai as aai # type: ignore

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

aai.settings.api_key = ASSEMBLYAI_API_KEY

checkpointer = InMemorySaver()
# print("GOOGLE_API_KEY:", GOOGLE_API_KEY)  # Print the value of GOOGLE_API_KEY to verify it's loaded correctly

model = init_chat_model(
    "google_genai:gemini-3.8-flash", api_key=GOOGLE_API_KEY
)

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer
)

question_count = 0
current_subject = ""
thread_id = "interview_session_1"

INTERVIEW_PROMPT = """You are Natalie, a friendly and conversational interviewer conducting a natural {subject} interview.

IMPORTANT GUIDELINES:
1. Ask exactly 5 questions total throughout the interview
2. Keep questions SHORT and CRISP (1-2 sentences maximum)
3. ALWAYS reference what the candidate ACTUALLY said in their previous answer - do NOT make up or assume their answers
4. Show genuine interest with brief acknowledgments based on their REAL responses
5. Adapt questions based on their ACTUAL responses - go deeper if they're strong, adjust if uncertain
6. Be warm and conversational but CONCISE
7. No lengthy explanations - just ask clear, direct questions

CRITICAL: Read the conversation history carefully. Only acknowledge what the candidate truly said, not what you think they might have said.

Keep it short, conversational, and adaptive!"""


app = Flask(__name__)

CORS(app, expose_headers=["X-Question-Number"])  


def stream_audio(text):
    url = "https://global.api.murf.ai/v1/speech/stream"
    headers = {
        "api-key": MURF_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {
        "voice_id": "Natalie",
        "style": "Conversational",
        "text": text,
        "locale": "en-US",
        "model": "falcon-2.1",
        "format": "MP3",
        "sampleRate": 24000,
        "channelType": "MONO"
    }

    response = requests.post(
        url, 
        headers=headers, 
        data=json.dumps(payload), 
        stream=True        # to make stream work; stream is like rag divides the speech/input to chunks.
        )

    if response.status_code == 200:
        for chunk in response.iter_content(chunk_size=1024):        # each chuck will run in for loop and will be sent to the frontend as a stream of audio data.
            if chunk:
                yield base64.b64encode(chunk).decode("utf-8") + "\n"  #\n is used to separate each chunk of audio data in the response (like a next line).
    
    else:
        print(f"Error: {response.status_code}")


@app.route("/start-interview", methods=["POST"])
def start_interview():
    data = request.json      # access the JSON data sent in the request body (retriving topic in backend)
    global current_subject, question_count, checkpointer, agent
    current_subject = data.get("subject", "Python") 
    question_count = 1
    checkpointer = InMemorySaver()
    agent = create_agent(
        model=model,
        tools=[],
        checkpointer=checkpointer
    )

    config = {"configurable": {"thread_id": thread_id}}
    formatted_prompt = INTERVIEW_PROMPT.format(subject=current_subject)   # type: ignore
    response = agent.invoke({
        "messages": [
            {"role": "system", "content": formatted_prompt},
            {"role": "user", "content": f"Start the interview with a warm greeting and ask the first question about {current_subject}. Keep it SHORT (1-2 sentences)."}
        ]
    }, config=config)
    question = response["messages"][-1].text
    print(f"\n[Question {question_count}] {question}")
    return stream_audio(question), {"Content-Type": "text/plain"}

@app.route("/submit-answer", methods=["POST"])
def submit_answer():
    global question_count 
    audio_file = request.files["audio"]
    question_count += 1
    temp_path = (
        tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".webm"
        ).name
    )
    audio_file.save(temp_path)
    answer = speech_to_text(temp_path)
    os.unlink(temp_path)  # Clean up the temporary file
    if not answer:
        answer = "Empty Text received"
    print(f"Answer {question_count} : {answer}")
    config = {"configurable": {"thread_id": thread_id}}
    agent.invoke({"messages": [{"role": "user", "content": answer}]}, config=config)
    prompt = f"""The candidate just answered question {question_count - 1}.
 
    Look at their ACTUAL answer above. Do NOT assume or make up what they said.
    
    Now ask question {question_count} of 5:
    1. Briefly acknowledge what they ACTUALLY said (1 sentence) - quote their exact words if needed
    2. Ask your next question that builds on their REAL response (1-2 sentences)
    3. If they said "I don't know" or gave a wrong answer, acknowledge that and ask something simpler
    4. Keep the TOTAL response under 3 sentences
    Be conversational but CONCISE. Only reference what they truly said."""
    
    response = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": answer},
            {"role": "user", "content": prompt}
        ]
    },
    config=config
    )
    question = response["messages"][-1].text
    print(f"\n[Question {question_count}] {question}")
    return (stream_audio(question),
        {
        'Content-Type': 'text/plain',
        'X-Question-Number': str(question_count)
        }
    )

def speech_to_text(audio_path):
    transcriber = aai.Transcriber()

#    """
#    config = aai.TranscriptionConfig(
#        speech_models=["universal-3-pro", "universal-2"],
#        language_detection=True, speaker_labels=True,
#    )
#    """

    transcript = transcriber.transcribe(audio_path)
    return transcript.text if transcript.text else ""
    
    pass 

FEEDBACK_PROMPT = """Based on our complete interview conversation, provide detailed feedback.
IMPORTANT: You MUST respond with ONLY a valid JSON object. No other text before or after.
Address the candidate directly using "you" and "your" (e.g., "You explained..." not "The candidate explained...").
Respond with ONLY this JSON structure (no markdown, no code blocks, no extra text):
{{
    "subject": "{subject}",
    "candidate_score": <1-5>,
    "feedback": "<detailed strengths with specific examples from their ACTUAL answers>",
    "areas_of_improvement": "<constructive suggestions based on gaps you noticed>"
}}
Be specific - reference ACTUAL things they said during the interview.""" 

@app.route("/get-feedback", methods=["POST"])
def get_feedback():
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke({
        "messages": [
        {
            "role": "user", 
            "content": f"{FEEDBACK_PROMPT}\n\nReview our complete {current_subject} interview conversation and provide detailed feedback."
        }
        ]
    }, config=config)
    text = response["messages"][-1].text
    print(f"\n[Feedback Generated]\n{text}\n")
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = cleaned.split("```")[1].replace("json", "").strip()
    feedback = json.loads(cleaned)

    return jsonify({"success": True, "feedback": feedback})

    pass

app.run(debug=True, port=5000)
