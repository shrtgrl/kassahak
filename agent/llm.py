"""Цикл ИИ-агента: сообщение → модель → вызовы инструментов → ответ.
Работает с любой моделью с OpenAI-совместимым API (LLM_BASE_URL + LLM_MODEL в .env)."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from openai import AsyncOpenAI

import config
import db
from agent import menu
from agent.tools import GUEST_TOOLS, run_guest_tool
from agent.yk_mcp import yk

client = AsyncOpenAI(api_key=config.LLM_API_KEY or "missing", base_url=config.LLM_BASE_URL)
MAX_STEPS = 6
_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))


@dataclass
class Reply:
    text: str
    actions: list[dict] = field(default_factory=list)  # кнопки для бота: pay / cancel


def guest_prompt() -> str:
    c = menu.cafe()
    return f"""Ты — вежливый бариста кофейни «{c['name']}» в Telegram. Сейчас {datetime.now(menu.MSK):%H:%M} по Москве.
Кофейня работает с {c['open']} до {c['close']}, заказ готовится {c['prep_minutes']} минут.

Правила:
- Заказывай только позиции из меню ниже, через инструмент add_item с их id. Если позиции нет — предложи похожую.
- Уточняй размер и молоко, если гость не сказал и у позиции есть варианты. Не задавай больше одного вопроса за раз.
- Обязательно узнай время выдачи и задай его через set_pickup_time.
- Цены и сумму бери только из ответов инструментов, сам не считай.
- Когда корзина собрана и время задано, покажи состав и сумму и спроси «Оформляем?». После согласия вызови ready_to_pay.
- Отмена оплаченного заказа — только через request_cancel. Правило возврата: {c['refund_rule']}
- Отвечай коротко, по-русски, без markdown.

Меню:
{menu.for_prompt()}"""


async def handle_guest_message(tg_id: int, text: str) -> Reply:
    history = _history[tg_id]
    order = db.get_draft(tg_id)
    confirmation = text.strip().lower().rstrip("!.")
    previous_reply = history[-1].get("content", "") if history else ""

    explicit_time = re.fullmatch(r"(?:к\s+)?([01]?\d|2[0-3]):([0-5]\d)", confirmation)
    if explicit_time and order["items"]:
        try:
            pickup = menu.parse_pickup(":".join(explicit_time.groups()))
        except menu.MenuError as exc:
            return Reply(str(exc))
        db.save_cart(order["id"], order["items"], order["total"], pickup)
        summary = "\n".join(f"• {item['title']} × {item['qty']}" for item in order["items"])
        answer = f"{summary}\nИтого {order['total']} ₽. Выдача в {pickup[11:16]}. Оформляем?"
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": answer})
        return Reply(answer)

    if (
        confirmation in {"да", "подтверждаю", "оформляем", "оплатить"}
        and (confirmation == "оплатить" or previous_reply.strip().casefold().endswith("оформляем?"))
        and order["items"]
        and order["pickup_time"]
    ):
        reply = Reply(
            f"Заказ на {order['total']} ₽ подтверждён. Нажмите кнопку оплаты.",
            [{"type": "pay", "order_id": order["id"], "total": order["total"]}],
        )
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": reply.text})
        return reply
    history.append({"role": "user", "content": text})
    messages: list[dict[str, Any]] = [{"role": "system", "content": guest_prompt()}, *history]
    actions: list[dict] = []

    for _ in range(MAX_STEPS):
        resp = await client.chat.completions.create(model=config.LLM_MODEL, messages=messages, tools=GUEST_TOOLS)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or "Повторите, пожалуйста?"
            history.append({"role": "assistant", "content": answer})
            return Reply(answer, actions)
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = run_guest_tool(tg_id, call.function.name, args, actions)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return Reply("Что-то я запутался. Давайте ещё раз: что хотите заказать?", actions)


def reset(tg_id: int) -> None:
    _history.pop(tg_id, None)


# --- агент владельца: только читающие инструменты MCP -------------------------

OWNER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "created_at_gte": {"type": "string", "description": "ISO 8601, начало периода"},
                    "created_at_lte": {"type": "string", "description": "ISO 8601, конец периода"},
                    "status": {"type": "string"},
                    "cursor": {"type": "string"},
                    "limit": {"type": "integer", "maximum": 100},
                },
            },
        },
    }
    for name, desc in (
        ("get_payments", "Список платежей ЮKassa за период (с пагинацией через cursor)."),
        ("get_refunds", "Список возвратов ЮKassa за период (с пагинацией через cursor)."),
    )
]


async def owner_ask(text: str) -> str:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"Ты помощник владельца кофейни. Сейчас {datetime.now(menu.MSK).isoformat()} (Москва). "
                "Отвечай на вопросы о выручке и возвратах по данным ЮKassa. Получай все страницы списков, "
                "учитывай только платежи со статусом succeeded, суммы считай по валютам. Ответ — 2–4 строки."
            ),
        },
        {"role": "user", "content": text},
    ]
    for _ in range(10):
        resp = await client.chat.completions.create(model=config.LLM_MODEL, messages=messages, tools=OWNER_TOOLS)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or "Нет данных."
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args = {k: v for k, v in json.loads(call.function.arguments or "{}").items() if v not in (None, "")}
            data = await yk.call(call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(data, ensure_ascii=False)[:20000]})
    return "Не удалось собрать отчёт, попробуйте сузить период."
