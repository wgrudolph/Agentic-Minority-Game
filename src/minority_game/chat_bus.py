"""
Append-only async chat bus. Agents subscribe to receive new messages;
history is always accessible by sequence_id.
"""
import asyncio
import time
from dataclasses import dataclass

from .engine import ChatMessage, GameState


class ChatBus:
    def __init__(self) -> None:
        self._messages: list[ChatMessage] = []
        self._subscribers: dict[str, asyncio.Queue] = {}

    def subscribe(self, agent_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers[agent_id] = q
        return q

    async def publish(self, message: ChatMessage) -> None:
        self._messages.append(message)
        for aid, q in self._subscribers.items():
            if aid != message.agent_id:
                await q.put(message)

    def since(self, after_sequence_id: int) -> list[ChatMessage]:
        return [m for m in self._messages if m.sequence_id > after_sequence_id]

    def all_messages(self) -> list[ChatMessage]:
        return list(self._messages)

    @property
    def latest_sequence_id(self) -> int:
        return self._messages[-1].sequence_id if self._messages else 0
