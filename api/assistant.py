import os

from dotenv import load_dotenv
from fastapi import HTTPException
from google import genai
from google.genai import types

from api.main import get_forecast, get_metrics, get_reorder

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

INSTRUCTIONS = """You are the assistant of a retail forecasting app.
Answer only from the tool results. If they do not have the answer, say so.
Stock levels are assumed demo values, so mention that with reorder advice.
The forecast covers 2016-04-25 to 2016-05-22 and is not live data.
Store ids look like CA_1 and product ids like FOODS_3_090.
Reply briefly, in the language of the question."""


def forecast_tool(store_id: str, item_id: str) -> dict:
    """Get the 28-day demand forecast of one product in one store.

    Args:
        store_id: Store id, for example CA_1
        item_id: Product id, for example FOODS_3_090
    """
    try:
        days = get_forecast(store_id, item_id)
    except HTTPException as error:
        return {"error": error.detail}

    total = sum(day["units"] for day in days)
    return {"total_units": round(total, 1), "daily": days}


def reorder_tool(store_id: str = "", risk: str = "", limit: int = 10) -> dict:
    """Get reorder suggestions, largest quantity first.

    Args:
        store_id: Store id, or empty for all stores
        risk: high, medium, low, or empty for all
        limit: How many products to return
    """
    return get_reorder(store_id or None, risk or None, min(limit, 20))


def metrics_tool() -> dict:
    """Get the accuracy scores of the forecasting model and the baselines."""
    return {"models": get_metrics()}


def ask(question: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    settings = types.GenerateContentConfig(
        system_instruction=INSTRUCTIONS,
        tools=[forecast_tool, reorder_tool, metrics_tool],
    )
    chat = client.chats.create(model=MODEL, config=settings)
    response = chat.send_message(question)
    return response.text or "I could not answer that."

if __name__ == "__main__":
    while True:
        question = input("\nAsk (or type exit): ").strip()
        if question.lower() == "exit":
            break
        if question:
            print(ask(question))
