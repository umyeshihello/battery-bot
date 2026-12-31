from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import cv2
import discord
from render import screenshot

from battery import Detector
from bot import MAX_BYTES, ChargeBot

SAMPLE = Path(__file__).with_name("images").joinpath("ios_icon_red.png").read_bytes()
FULL = cv2.imencode(".png", screenshot("ios_icon", 90, dark=True))[1].tobytes()


def attachment(data: bytes, kind: str = "image/png", size: int = 1000) -> MagicMock:
    file = MagicMock(spec=discord.Attachment, content_type=kind, size=size, width=1170, height=2532, id=1)
    file.read = AsyncMock(return_value=data)
    return file


async def replies(*files: MagicMock, bot: bool = False) -> list[str]:
    message = MagicMock(spec=discord.Message, attachments=list(files), id=1)
    message.author.bot = bot
    message.reply = AsyncMock()
    await ChargeBot(Detector()).on_message(message)
    return [call.args[0] for call in message.reply.await_args_list]


async def test_replies_once_per_message() -> None:
    sent = await replies(attachment(FULL), attachment(SAMPLE), attachment(SAMPLE))
    assert len(sent) == 1 and "about 1" in sent[0]


async def test_stays_quiet() -> None:
    assert await replies(attachment(FULL)) == []
    assert await replies(attachment(SAMPLE), bot=True) == []
    assert await replies(attachment(SAMPLE, kind="video/mp4")) == []
    assert await replies(attachment(SAMPLE, size=MAX_BYTES + 1)) == []


async def test_a_failed_download_does_not_stop_the_rest() -> None:
    broken = attachment(b"")
    broken.read.side_effect = discord.HTTPException(MagicMock(status=500, reason="x"), "x")
    assert len(await replies(broken, attachment(SAMPLE))) == 1
