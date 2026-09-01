import json

import requests
from src.config import OPENROUTER_API_KEY, RESPONSE_MODEL


try:
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": RESPONSE_MODEL,
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        },
    )
    response.raise_for_status()
except requests.exceptions.HTTPError as e:
    if e.response is not None and e.response.status_code == 429:
        err = e.response
        print(err.status_code)
        print(json.dumps(dict(err.headers), indent=2))
        try:
            print(json.dumps(err.json(), indent=2))
        except ValueError:
            print(err.text)
    else:
        raise
else:
    print(response.status_code)
    print(json.dumps(dict(response.headers), indent=2))
    print(json.dumps(response.json(), indent=2))
