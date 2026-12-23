#!/usr/bin/env python3
"""Wyoming STT server backed by GigaAM v4 via onnx-asr."""

import argparse
import asyncio
import logging
from functools import partial

import numpy as np
import onnx_asr
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler, AsyncServer

_LOGGER = logging.getLogger("wyoming_noema_stt")

TARGET_RATE = 16000


class NoemaSttEventHandler(AsyncEventHandler):
    def __init__(
        self,
        wyoming_info: Info,
        model,
        model_lock: asyncio.Lock,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.model = model
        self.model_lock = model_lock
        self._audio = bytearray()
        self._converter = AudioChunkConverter(rate=TARGET_RATE, width=2, channels=1)

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
            _LOGGER.debug("Sent Wyoming info")
            return True

        if Transcribe.is_type(event.type):
            self._audio = bytearray()
            return True

        if AudioStart.is_type(event.type):
            self._audio = bytearray()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self._converter.convert(AudioChunk.from_event(event))
            self._audio.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            if not self._audio:
                await self.write_event(Transcript(text="").event())
                return True

            pcm_i16 = np.frombuffer(self._audio, dtype=np.int16)
            waveform = pcm_i16.astype(np.float32) / 32768.0
            del pcm_i16
            self._audio = bytearray()

            try:
                async with self.model_lock:
                    loop = asyncio.get_running_loop()
                    text = await loop.run_in_executor(
                        None, lambda: self.model.recognize(waveform, sample_rate=TARGET_RATE)
                    )
                text = (text or "").strip()
                _LOGGER.info("Transcript: %s", text)
                await self.write_event(Transcript(text=text).event())
            except Exception as exc:
                _LOGGER.exception("Transcription failed")
                await self.write_event(
                    Error(text=str(exc), code=exc.__class__.__name__).event()
                )
            return True

        return True


def build_info(model_name: str) -> Info:
    attribution = Attribution(
        name="NOEMA",
        url="https://github.com/e2ret/noema-stt-addon",
    )
    return Info(
        asr=[
            AsrProgram(
                name="noema-stt",
                description="NOEMA Russian Neural STT (GigaAM v4)",
                attribution=attribution,
                installed=True,
                version="1.0.0",
                models=[
                    AsrModel(
                        name=model_name,
                        description=f"GigaAM v4 ({model_name})",
                        attribution=attribution,
                        installed=True,
                        languages=["ru", "ru-RU"],
                        version="1.0.0",
                    )
                ],
            )
        ]
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gigaam-v4-e2e-ctc")
    parser.add_argument("--quantization", default="int8", choices=["int8", "fp32"])
    parser.add_argument("--uri", default="tcp://0.0.0.0:10300")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    quant = None if args.quantization == "fp32" else args.quantization
    _LOGGER.info("Loading model %s (quantization=%s)...", args.model, args.quantization)
    model = onnx_asr.load_model(args.model, quantization=quant)
    _LOGGER.info("Model loaded.")

    wyoming_info = build_info(args.model)
    model_lock = asyncio.Lock()
    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Wyoming NOEMA STT listening on %s", args.uri)
    await server.run(partial(NoemaSttEventHandler, wyoming_info, model, model_lock))


if __name__ == "__main__":
    asyncio.run(main())
