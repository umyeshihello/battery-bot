# battery bot

Replies "charge your phone" when a phone screenshot shows a battery at 20% or less.

- `battery.py` finds the clock's row in the status bar, then reads the battery percentage, or measures how full the icon is when there is no number. It runs locally; images are not sent anywhere or saved.
- `bot.py` is the Discord part. It needs the Message Content intent, and the View Channel, Send Messages, Send Messages in Threads and Read Message History permissions.

Setup: `uv venv --python 3.14 .venv && uv pip install -r requirements.txt`, then put the token in `.env`.
Tests: `uv pip install pytest pytest-asyncio pillow ruff mypy`, then `pytest`.

Known limits: photos of phones and screenshots without the status bar are ignored. Charging is only noticed when the icon is green. Android icons with no number can be missed below about 5%.
