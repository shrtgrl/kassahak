"""Меню кофейни и расчёт цены позиции. Цены считает только этот модуль, не модель."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import config

MSK = ZoneInfo("Europe/Moscow")


@lru_cache
def load() -> dict[str, Any]:
    return json.loads(config.MENU_PATH.read_text(encoding="utf-8"))


def cafe() -> dict[str, Any]:
    return load()["cafe"]


def items() -> dict[str, dict[str, Any]]:
    return {i["id"]: i for i in load()["items"]}


def for_prompt() -> str:
    """Компактное меню для системного промпта."""
    lines = []
    for i in load()["items"]:
        opts = "; ".join(
            f"{k}: " + ", ".join(f"{name} (+{add} ₽)" if add else name for name, add in v.items())
            for k, v in i.get("options", {}).items()
        )
        lines.append(f"- {i['id']}: {i['name']} — {i['price']} ₽" + (f" [{opts}]" if opts else ""))
    return "\n".join(lines)


class MenuError(ValueError):
    pass


def make_line(item_id: str, qty: int, options: dict[str, str] | None) -> dict[str, Any]:
    """Строка корзины с ценой из меню. Неизвестная позиция или опция — ошибка, а не догадка."""
    item = items().get(item_id)
    if item is None:
        raise MenuError(f"Нет позиции {item_id!r} в меню")
    if not 1 <= qty <= 20:
        raise MenuError("Количество должно быть от 1 до 20")
    price = Decimal(item["price"])
    chosen: dict[str, str] = {}
    for key, value in (options or {}).items():
        variants = item.get("options", {}).get(key)
        if variants is None or value not in variants:
            raise MenuError(f"Опция {key}={value!r} недоступна для «{item['name']}»")
        price += Decimal(variants[value])
        chosen[key] = value
    # В название попадают только платные опции: «Латте 0,4 л, овсяное, ваниль».
    title = item["name"] + "".join(f", {v}" for k, v in chosen.items() if item["options"][k][v])
    return {
        "item_id": item_id,
        "title": title[:128],
        "qty": qty,
        "unit_price": f"{price:.2f}",
        "options": chosen,
    }


def cart_total(lines: list[dict[str, Any]]) -> str:
    total = sum((Decimal(l["unit_price"]) * l["qty"] for l in lines), Decimal("0"))
    return f"{total:.2f}"


def parse_pickup(value: str) -> str:
    """'09:15' → ISO-время сегодня/завтра по Москве; проверяет часы работы и время приготовления."""
    c = cafe()
    now = datetime.now(MSK)
    try:
        hh, mm = (int(x) for x in value.strip().split(":"))
    except ValueError as exc:
        raise MenuError("Время нужно в формате ЧЧ:ММ") from exc
    pickup = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    earliest = now + timedelta(minutes=c["prep_minutes"])
    if pickup < now:
        pickup += timedelta(days=1)
    if pickup < earliest:
        suggested = earliest.replace(second=0, microsecond=0)
        if suggested < earliest:
            suggested += timedelta(minutes=1)
        raise MenuError(f"Самое раннее время выдачи — {suggested:%H:%M}")
    open_h, open_m = map(int, c["open"].split(":"))
    close_h, close_m = map(int, c["close"].split(":"))
    if not (open_h, open_m) <= (hh, mm) < (close_h, close_m):
        raise MenuError(f"Кофейня работает с {c['open']} до {c['close']}")
    return pickup.isoformat()
