import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from a .env file
load_dotenv()

# Initializing OpenAI client using API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Generate motivational response based on user input 
def generate_motivational_response(user_input, probability=None, model="gpt-3.5-turbo"):
    if probability is not None:
        probability = float(probability)  

        if probability > 0.7:
            severity_note = (
                "The user may be experiencing a high level of emotional distress. "
                "Respond with extra empathy, focus on mental well-being, and offer strong encouragement. "
                "Avoid suggesting solutions directly; instead, offer hope and support."
            )
        elif 0.4 <= probability <= 0.7:
            severity_note = (
                "The user might be going through moderate stress. Respond with supportive and kind encouragement. "
                "Remind them that it's okay to feel this way and that they're not alone."
            )
        else:
            severity_note = (
                "The user appears to be in a relatively stable mental state. Provide a light, encouraging, and positive motivational response."
            )
    else:
        severity_note = (
            "Provide a general motivational response. Be kind, uplifting, and supportive."
        )

    # Construct structured user query
    user_query_structured = f"""
    User Post:
    {user_input}

    Response Context:
    {severity_note}

    Motivational Response:
    """

    # Prepare the chat messages
    messages = [
        {
            "role": "system",
            "content": (
                "You are a kind and supportive mental health assistant. "
                "Always be uplifting and motivational. Your responses should be empathetic, encouraging, "
                "and focused on positive coping mechanisms."
            )
        },
        {"role": "user", "content": user_query_structured},
    ]

    # Send to OpenAI API
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
        max_tokens=200
    )

    return response.choices[0].message.content.strip()

