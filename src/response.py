import re
from groq import Groq
from src.config import GOOGLE_API_KEY, RESPONSE_MODEL, IMAGE_MODEL, GROQ_API_KEY
import json
from src.tools import execute_tool_call
from google import genai


groq_client = Groq(api_key=GROQ_API_KEY)
google_client = genai.Client(api_key=GOOGLE_API_KEY)
with open("src/tools.json", "r", encoding="utf-8") as f:
    tools = json.load(f)

async def get_response(prompt):
    message = prompt[2]

    completion = google_client.interactions.create(
        model = RESPONSE_MODEL,
        system_instruction=prompt[0],
        input = prompt[1],
        generation_config={
            "thinking_summaries": "auto",
        },
        tools=[
            {"type": "google_search"},
            {"type": "code_execution"}
        ]
    )
    print(f"[TOKENS]: INPUT: {completion.usage.total_input_tokens} OUTPUT: {completion.usage.total_output_tokens}")
    buffer = completion.output_text.strip()
    sentences = re.split(r'(?<=[.!?])\s+|\n+', buffer)
    output = []
    remaining = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if sentence.rstrip().endswith(".."):
            remaining += sentence + " "
            continue

        full_sentence = (remaining + sentence).strip()
        remaining = ""
        if full_sentence:
            output.append(full_sentence.rstrip("."))

    if remaining.strip():
        output.append(remaining.strip().rstrip("."))
    
    for step in completion.steps:
        if step.type == "thought":
            print("Thought summary:")
            if step.summary:
                for content_block in step.summary:
                    if content_block.type == "text":
                        print(content_block.text)
            print()

    return output


async def groq_get_response(prompt):
    message = prompt[2]

    messages = [
            {"role": "system", "content": prompt[0]},
            {"role": "user", "content": prompt[1]}]
    completion = groq_client.chat.completions.create(
        messages=messages,
        model=RESPONSE_MODEL,
        temperature=0.6,
        stream=False,
        include_reasoning=False,
        reasoning_effort="none",
        tools=tools,
    )

    messages.append(completion.choices[0].message)
    final = None

    # Check for tool calls
    if completion.choices[0].message.tool_calls:
        # Execute each tool call
        for tool_call in completion.choices[0].message.tool_calls:
            function_response = await execute_tool_call(message, tool_call)
            
            # Add tool result to messages
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": str(function_response)
            })
        
        # Send results back and get final response
        final = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages
        )
    if final:
        text = final.choices[0].message.content.strip()
        print(f"[TOKENS]: completion:{completion.usage.total_tokens}")
        print(f"[TOKENS]: final:{final.usage.total_tokens}")
    else: 
        text = completion.choices[0].message.content.strip()
        print(f"[TOKENS]: completion:{completion.usage.total_tokens}")
    
    if not text:
        return []

    buffer = text
    sentences = re.split(r'(?<=[.!?])\s+|\n+', buffer)
    output = []
    remaining = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if sentence.rstrip().endswith(".."):
            remaining += sentence + " "
            continue

        full_sentence = (remaining + sentence).strip()
        remaining = ""
        if full_sentence:
            output.append(full_sentence.rstrip("."))

    if remaining.strip():
        output.append(remaining.strip().rstrip("."))

    return output

def read_image(url):
    completion = groq_client.chat.completions.create(
        model=IMAGE_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Provide a short description of this image in under 5 sentences."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": url
                        }
                    }
                ]
            }
        ],
        temperature=1,
        max_completion_tokens=1024,
        top_p=1,
        stream=False,
        stop=None,
    )

    return completion.choices[0].message.content