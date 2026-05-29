import re
from groq import Groq
from src.config import RESPONSE_MODEL, GROQ_API_KEY

groq_client = Groq(api_key=GROQ_API_KEY)


def get_response(prompt):
    stream = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": prompt[0]},
            {"role": "user", "content": prompt[1]}],
        model=RESPONSE_MODEL,
        temperature=0.6,
        max_completion_tokens=1024,
        stream=True,
        include_reasoning=False,
    )

    buffer = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            buffer += chunk.choices[0].delta.content
            sentences = re.split(r'(?<=[.!?])\s+|\n+', buffer)

            remaining_buffer = ""
            for sentence in sentences[:-1]:
                if sentence.strip():
                    if sentence.rstrip().endswith(".."):
                        # Multiple periods - keep buffering, don't yield
                        remaining_buffer += sentence + " "
                    else:
                        yield sentence.strip().rstrip(".")

            buffer = remaining_buffer + sentences[-1]

    if buffer.strip():
        yield buffer.strip().rstrip(".")
