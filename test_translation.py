import os
import requests
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("AZURE_TRANSLATOR_KEY")
endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT")

url = f"{endpoint}/translate"

params = {
    "api-version": "3.0",
    "from": "en",
    "to": "ru",
}

headers = {
    "Ocp-Apim-Subscription-Key": key,
    "Content-Type": "application/json",
}

body = [
    {
        "text": "Hello, how are you?"
    }
]

response = requests.post(
    url,
    params=params,
    headers=headers,
    json=body,
)

print("Status:", response.status_code)
print("Response:", response.text)