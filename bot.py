"""Discord bot that tells people to charge their phone when a screenshot shows a low battery."""

import asyncio
import logging
import os
import random

import discord

from battery import Battery, Detector

MAX_BYTES = 25_000_000
MAX_PIXELS = 40_000_000
LINES = (
    "charge your phone, it's at {level}",
    "{level} battery?? go charge your phone",
    "nice screenshot, now plug your phone in. {level} left",
    "your phone is at {level}. charger. now.",
    "how are you living at {level}? charge your phone",
)
log = logging.getLogger("charge-bot")


def reply_text(battery: Battery) -> str:
    level = f"{battery.level}%" if battery.exact else f"about {battery.level}%"
    return random.choice(LINES).format(level=level)


def scannable(file: discord.Attachment) -> bool:
    pixels = (file.width or 0) * (file.height or 0)
    return (file.content_type or "").startswith("image/") and file.size <= MAX_BYTES and 0 < pixels <= MAX_PIXELS


class ChargeBot(discord.Client):
    def __init__(self, detector: Detector) -> None:
        intents = discord.Intents(guilds=True, messages=True, message_content=True)
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions(everyone=False, roles=False, users=False))
        self.detector = detector
        self.scanning = asyncio.Lock()  # one image at a time keeps memory and CPU use small

    async def on_ready(self) -> None:
        log.info("Ready as %s in %d servers", self.user, len(self.guilds))

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        for file in filter(scannable, message.attachments):
            try:
                data = await file.read()
                async with self.scanning:
                    battery = await asyncio.to_thread(self.detector.read, data)
            except discord.HTTPException as error:
                log.warning("Could not download %s: %s", file.id, error)
                continue
            except Exception:
                log.exception("Could not scan %s", file.id)
                continue
            if battery and battery.low:
                log.info("Message %s: %s", message.id, battery)
                try:
                    await message.reply(reply_text(battery), mention_author=True)
                except discord.HTTPException as error:
                    log.warning("Could not reply to %s: %s", message.id, error)
                return  # one reminder per message is enough


def main() -> None:
    discord.utils.setup_logging()
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("Set DISCORD_TOKEN in .env")
    ChargeBot(Detector()).run(token, log_handler=None)


if __name__ == "__main__":
    main()
