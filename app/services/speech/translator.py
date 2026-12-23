"""Azure Translator client for the Seamless pipeline."""

import time
from typing import Tuple

import requests
from app.services.speech.config import AzureCredentials
from app.services.speech.exceptions import TranslationError


class AzureTranslatorClient:
    """Handles communication with the Azure AI Translator REST API v3.0."""

    def __init__(self, credentials: AzureCredentials) -> None:
        self._key = credentials.translator_key
        self._endpoint = credentials.translator_endpoint
        self._region = credentials.translator_region
        self._session = requests.Session()

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        timeout: float = 8.0,
    ) -> Tuple[str, float]:
        """
        Translates text from source_lang to target_lang.

        Returns:
            Tuple of (translated_text, latency_seconds).

        Raises:
            TranslationError: If the HTTP request fails, times out, or returns invalid data.
        """
        clean_text = text.strip()
        if not clean_text:
            return "", 0.0

        url = f"{self._endpoint}/translate"
        params = {
            "api-version": "3.0",
            "from": source_lang,
            "to": target_lang,
        }
        headers = {
            "Ocp-Apim-Subscription-Key": self._key,
            "Content-Type": "application/json",
        }
        if self._region:
            headers["Ocp-Apim-Subscription-Region"] = self._region

        payload = [{"text": clean_text}]
        start_time = time.perf_counter()

        try:
            response = self._session.post(
                url,
                params=params,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            latency = time.perf_counter() - start_time
            response.raise_for_status()
            data = response.json()

            translated_text = data[0]["translations"][0]["text"]
            return translated_text, latency

        except requests.Timeout as exc:
            raise TranslationError(f"Azure Translator timed out after {timeout}s: {exc}") from exc
        except requests.RequestException as exc:
            status_code = getattr(exc.response, "status_code", "N/A")
            body = getattr(exc.response, "text", str(exc))
            raise TranslationError(
                f"Azure Translator HTTP {status_code} failure: {body}"
            ) from exc
        except (KeyError, IndexError, ValueError) as exc:
            raise TranslationError(
                f"Unexpected Azure Translator response format: {exc}"
            ) from exc