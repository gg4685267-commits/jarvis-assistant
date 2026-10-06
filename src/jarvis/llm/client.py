"""JARVIS LLM Client - Interface to LM Studio with tool calling."""

import json
import logging
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from ..core.types import ConversationMessage, ConversationRole, ToolCall


logger = logging.getLogger(__name__)


class LMStudioClient:
    """Async client for LM Studio with tool-calling support."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "qwen2.5-7b-instruct",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        context_window: int = 8192,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.client = AsyncOpenAI(api_key="not-needed", base_url=base_url)
        self.logger = logging.getLogger("jarvis.llm")

    async def health_check(self) -> bool:
        """Check if LM Studio server is reachable."""
        try:
            # Try a simple completion to verify connectivity
            await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            self.logger.info(f"LM Studio health check passed")
            return True
        except Exception as e:
            self.logger.error(f"LM Studio health check failed: {e}")
            return False

    async def chat_completion(
        self,
        messages: List[ConversationMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
    ) -> Dict[str, Any]:
        """Get chat completion with optional tool use."""
        # Convert to OpenAI format
        formatted_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        kwargs = {
            "model": self.model,
            "messages": formatted_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        try:
            response = await self.client.chat.completions.create(**kwargs)

            # Parse response
            message = response.choices[0].message

            result = {
                "content": message.content or "",
                "finish_reason": response.choices[0].finish_reason,
                "tool_calls": [],
            }

            # Handle tool calls if present
            if hasattr(message, "tool_calls") and message.tool_calls:
                for tc in message.tool_calls:
                    tool_call = {
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": json.loads(tc.function.arguments),
                    }
                    result["tool_calls"].append(tool_call)

            self.logger.debug(
                f"LLM response: {len(result['content'])} chars, "
                f"{len(result['tool_calls'])} tool calls"
            )
            return result

        except Exception as e:
            self.logger.error(f"LLM chat completion error: {e}")
            raise

    def extract_tool_calls(self, response: Dict[str, Any]) -> List[ToolCall]:
        """Extract ToolCall objects from LLM response."""
        tool_calls = []
        for tc in response.get("tool_calls", []):
            tool_call = ToolCall(
                id=tc.get("id", ""),
                tool_name=tc.get("name", ""),
                args=tc.get("args", {}),
            )
            tool_calls.append(tool_call)
        return tool_calls

    def estimate_tokens(self, text: str) -> int:
        """Rough token estimate (1 token ≈ 4 chars)."""
        return len(text) // 4

    def get_available_models(self) -> List[str]:
        """Get list of available models from LM Studio."""
        # This would require LM Studio admin API, placeholder
        return [self.model]
