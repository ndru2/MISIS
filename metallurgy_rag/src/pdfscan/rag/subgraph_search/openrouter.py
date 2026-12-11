"""Explicit opt-in remote question parsing; no corpus or annotation upload."""
from __future__ import annotations

import httpx

from .query import SCHEMA


class OpenRouterParserLLM:
    endpoint = 'https://openrouter.ai/api/v1/chat/completions'
    max_tokens = 900

    def __init__(self, *, model, api_key):
        if not model or not api_key:
            raise ValueError('OpenRouter model and API key must be configured')
        self.model, self._api_key = model, api_key
        self.usage = []

    def generate(self, messages, *, temperature=0):
        response = httpx.post(self.endpoint,
            headers={'Authorization': 'Bearer ' + self._api_key},
            json={'model': self.model, 'messages': messages, 'temperature': temperature,
                  'max_tokens': self.max_tokens, 'stream': False,
                  'reasoning': {'enabled': False},
                  'response_format': {'type': 'json_schema', 'json_schema': {
                      'name': 'query_graph', 'strict': True, 'schema': SCHEMA}},
                  'provider': {'require_parameters': True}}, timeout=90)
        response.raise_for_status()
        data = response.json()
        choice = data['choices'][0]
        self.usage.append({'response_model': data.get('model'), 'provider': data.get('provider'),
                           'usage': data.get('usage'), 'finish_reason': choice.get('finish_reason')})
        self.last_response = choice['message'].get('content') or ''
        if not self.last_response.strip():
            raise ValueError('OpenRouter returned empty graph content')
        return self.last_response
