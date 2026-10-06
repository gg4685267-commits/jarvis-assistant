"""Which song is this? Three recognisers, raced.

* **lyrics**  - local Whisper (large-v3-turbo on D:, language auto-detected:
  his songs come in Hindi, Punjabi, English and mixes) writes down what he
  sang; yt-dlp searches YouTube for those words. Works for anything sung
  with words; only the lyric text leaves the machine. When a music bed is
  audible behind him, demucs pulls his vocal out first.
* **Shazam**  - an audio fingerprint (shazamio - an unofficial client that
  may break when Shazam changes). Matches *recordings*, so it wins when the
  real song is audible - he is singing along to the TV.
* **ACRCloud humming** - for a tune with no words. Needs `ACR_HOST`,
  `ACR_ACCESS_KEY` and `ACR_ACCESS_SECRET` in .env; skipped without them.
  The clip is uploaded to ACRCloud.

All three run at once. A Shazam match wins outright (it heard the actual
record), then ACRCloud at score >= 70, then lyrics. The race has a deadline,
so a slow service can never hold the voice loop.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..voice.wavio import encode as wav_bytes
from .play import VideoHit, best_hit, youtube_search

logger = logging.getLogger("jarvis.music.recognize")

SAMPLE_RATE = 16000
PRIORITY = {"shazam": 3, "acrcloud": 2, "lyrics": 1}
DEADLINE_S = 15.0
_STOP = set(
    "the a an and or to of in on is it i im you me my your we our oh ah la na yeah hmm um uh "
    "hai ho ka ki ke se na ne main mai tu tum hum".split()
)


@dataclass
class SongMatch:
    title: str
    artist: str = ""
    source: str = ""
    confidence: float = 0.0
    video_id: Optional[str] = None
    query: str = ""

    @property
    def label(self) -> str:
        return f"{self.title} — {self.artist}" if self.artist else self.title


def content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[^\W\d_]+", text.lower()) if w not in _STOP and len(w) > 1]


def music_bed_ratio(audio: Any, sr: int = SAMPLE_RATE) -> float:
    """Share of energy outside the voice band (150 Hz - 4 kHz): drums, bass, cymbals."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 512:
        return 0.0
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    total = float(spectrum.sum())
    if total <= 0:
        return 0.0
    voice = float(spectrum[(freqs >= 150) & (freqs <= 4000)].sum())
    return 1.0 - voice / total


def demucs_vocals(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """His voice out of a song playing behind him (htdemucs, CPU; seconds per clip)."""
    from ..voice import stack

    stack.ensure_pylib()
    os.environ.setdefault("TORCH_HOME", str(stack.torch_home()))
    import torch
    from demucs.api import Separator

    global _SEPARATOR
    if _SEPARATOR is None:
        _SEPARATOR = Separator(model="htdemucs", device="cpu", progress=False)
    wave = torch.from_numpy(np.asarray(audio, np.float32).reshape(1, -1).repeat(2, axis=0))
    _, stems = _SEPARATOR.separate_tensor(wave, sr)
    vocals = stems["vocals"].mean(dim=0).numpy()
    from math import gcd

    from scipy.signal import resample_poly

    rate = _SEPARATOR.samplerate
    g = gcd(sr, rate)
    return resample_poly(vocals, sr // g, rate // g).astype(np.float32)


_SEPARATOR: Any = None


@dataclass
class Hypothesis:
    """One reading of what he sang: the text, how sure Whisper was, the language."""

    text: str
    logprob: float = 0.0
    language: str = ""


#: Whisper hears sung Hindi as Urdu (measured: ur 0.70, hi 0.15). Decoding
#: in Hindi gives Devanagari, which YouTube Music's lyrics index matches.
_AS_HINDI = {"ur": "hi"}
_INDIC = ("hi", "ur", "pa")


def plan_languages(probs: Sequence[Any], limit: int = 3) -> List[str]:
    """Which languages to decode a sung clip in, most promising first."""
    from .lyrics_match import unique

    p = {str(lang): float(prob) for lang, prob in probs}
    langs = [_AS_HINDI.get(lang, lang) for lang, prob in probs if prob >= 0.05]
    if sum(p.get(lang, 0.0) for lang in _INDIC) >= 0.10:
        langs.insert(0, "hi")
    if p.get("en", 0.0) >= 0.03:
        langs.append("en")
    return unique(langs)[:limit] or ["en"]


class LyricsRecognizer:
    """Sung words -> the exact track, checked against its real lyrics.

    1. **Hear** - Whisper decodes the clip in the likely languages (sung Hindi
       is heard as Urdu, so Hindi is always tried for an Indic clip), beam
       search, no VAD; looping decodes ("no, no, no, no") are thrown out.
    2. **Search** - every reading, and its Hinglish romanisation, goes to
       YouTube Music's *songs* catalogue (tracks only - no covers, no
       reactions); agreement across readings is evidence.
    3. **Verify** - the top candidates' real lyrics are fetched and compared
       with what he sang (lyrics_match.py: words and word *pairs in order*).
    4. **Decide** - confidence = 0.6 x lyric match + 0.4 x search agreement;
       without lyrics to check, it is capped at 0.6. The listener plays only
       above its threshold; below it, it keeps listening instead of guessing.

    Every step is logged, so a wrong pick can be traced to the step that
    went wrong.
    """

    name = "lyrics"

    def __init__(self, transcriber: Any, search: Callable[[str], List[VideoHit]] = youtube_search,
                 min_words: int = 4, separator: Optional[Callable[[Any, int], Any]] = None,
                 cleaner: Optional[Callable[[Any], Any]] = None, catalog: Any = None,
                 candidates: int = 4) -> None:
        self.transcriber = transcriber
        self.search = search
        self.min_words = min_words
        self.separator = separator
        self.cleaner = cleaner
        self.catalog = catalog
        self.candidates = candidates
        self.last_analysis: Dict[str, Any] = {}

    async def _prepare(self, audio: Any, sr: int) -> Any:
        clip = audio
        if self.separator is not None and music_bed_ratio(clip, sr) > 0.35:
            try:
                return await asyncio.to_thread(self.separator, clip, sr)
            except Exception as e:
                logger.debug(f"vocal separation failed, using the raw clip: {e}")
        elif self.cleaner is not None:
            clip = await asyncio.to_thread(self.cleaner, clip)
        return clip

    async def hypotheses(self, clip: Any) -> List[Hypothesis]:
        from .lyrics_match import phonetic, repetitive

        stt = self.transcriber
        if not hasattr(stt, "decode_sync"):
            text = await stt.transcribe(clip) or ""
            return [Hypothesis(text)] if text.strip() else []
        await stt.ensure_loaded()
        probs = await asyncio.to_thread(stt.detect_language_sync, clip)
        out = []
        for language in plan_languages(probs):
            text, logprob = await asyncio.to_thread(stt.decode_sync, clip, language)
            if len(phonetic(text)) >= 3 and not repetitive(text):
                out.append(Hypothesis(text, logprob, language))
        out.sort(key=lambda h: -h.logprob)
        self.last_analysis["languages"] = [(lang, round(p, 3)) for lang, p in probs[:4]]
        return out

    async def identify(self, audio: Any, sr: int = SAMPLE_RATE) -> Optional[SongMatch]:
        self.last_analysis = {}
        clip = await self._prepare(audio, sr)
        hyps = await self.hypotheses(clip)
        self.last_analysis["heard"] = [(h.language, round(h.logprob, 2), h.text) for h in hyps]
        if not hyps:
            logger.info("song: nothing usable heard")
            return None
        if self.catalog is None:
            return await self._youtube_only(hyps[0])
        return await self.identify_text(hyps)

    async def identify_text(self, hyps: Sequence[Hypothesis]) -> Optional[SongMatch]:
        """Steps 2-4 on readings already made (also the benchmark's entry point)."""
        from .lyrics_match import match_score, romanize

        weights = np.exp(3.0 * np.array([h.logprob for h in hyps]))
        weights = weights / weights.sum()
        queries = []
        for h, w in zip(hyps, weights):
            variants = [" ".join(h.text.split()[:14])]
            roman = romanize(h.text)
            if roman != h.text:
                variants.append(" ".join(roman.split()[:14]))
            queries += [(q, w / len(variants)) for q in variants if q.strip()]
        results = await asyncio.gather(*(asyncio.to_thread(self.catalog.search, q, 5) for q, _ in queries))

        evidence: Dict[str, float] = {}
        songs: Dict[str, Any] = {}
        for (query, weight), found in zip(queries, results):
            for rank, song in enumerate(found):
                evidence[song.key] = evidence.get(song.key, 0.0) + weight / (rank + 1)
                songs.setdefault(song.key, song)
        if not evidence:
            logger.info("song: YouTube Music found nothing for what was heard")
            return None
        total = sum(w for _, w in queries)
        top = sorted(evidence, key=lambda k: -evidence[k])[: self.candidates]
        lyrics = await asyncio.gather(*(asyncio.to_thread(self.catalog.lyrics, songs[k].video_id) for k in top))

        scored = []
        for key, text in zip(top, lyrics):
            strength = min(1.0, evidence[key] / total)
            match = max((match_score(h.text, text or "")[0] for h in hyps), default=0.0)
            confidence = (0.6 * min(1.0, match / 0.6) + 0.4 * strength) if text else 0.6 * strength
            scored.append((confidence, key, strength, match, bool(text)))
        scored.sort(key=lambda row: -row[0])
        self.last_analysis["candidates"] = [
            {"song": f"{songs[k].title} - {songs[k].artist}", "confidence": round(float(c), 3),
             "search": round(float(st), 3), "lyrics_match": round(float(m), 3) if had else None}
            for c, k, st, m, had in scored]
        logger.info(f"song analysis: heard {self.last_analysis.get('heard')} "
                    f"-> {self.last_analysis['candidates']}")
        confidence, key, _, _, _ = scored[0]
        song = songs[key]
        return SongMatch(title=song.title, artist=song.artist, source=self.name,
                         confidence=round(confidence, 3), video_id=song.video_id, query=hyps[0].text)

    async def _youtube_only(self, hyp: Hypothesis) -> Optional[SongMatch]:
        """No catalogue (ytmusicapi missing): plain YouTube search, never confident."""
        words = content_words(hyp.text)
        if len(words) < self.min_words:
            return None
        query = " ".join(hyp.text.split()[:16])
        hit = best_hit(await asyncio.to_thread(self.search, query))
        if hit is None:
            return None
        return SongMatch(title=hit.title, artist=hit.channel, source=self.name,
                         confidence=round(min(0.45, len(words) / 12.0), 2), video_id=hit.id, query=query)


class ShazamRecognizer:
    name = "shazam"

    def __init__(self, client_factory: Optional[Callable[[], Any]] = None) -> None:
        self.client_factory = client_factory

    @staticmethod
    def available() -> bool:
        from ..voice.stack import ensure_pylib

        ensure_pylib()
        import importlib.util

        return importlib.util.find_spec("shazamio") is not None

    async def identify(self, audio: Any, sr: int = SAMPLE_RATE) -> Optional[SongMatch]:
        if self.client_factory is None:
            from shazamio import Shazam

            client = Shazam()
        else:
            client = self.client_factory()
        out = await client.recognize(wav_bytes(audio, sr))
        track = (out or {}).get("track") or {}
        title = track.get("title")
        if not title:
            return None
        artist = str(track.get("subtitle") or "")
        return SongMatch(title=str(title), artist=artist, source=self.name, confidence=0.95,
                         query=f"{title} {artist}".strip())


async def _aiohttp_post(url: str, fields: Mapping[str, str], sample: bytes) -> Dict[str, Any]:
    import aiohttp

    form = aiohttp.FormData()
    for key, value in fields.items():
        form.add_field(key, value)
    form.add_field("sample", sample, filename="sample.wav", content_type="audio/wav")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        async with session.post(url, data=form) as response:
            return await response.json(content_type=None)


class AcrCloudRecognizer:
    name = "acrcloud"

    def __init__(self, host: str, access_key: str, access_secret: str, *,
                 post: Callable[..., Awaitable[Dict[str, Any]]] = _aiohttp_post,
                 min_score: float = 70.0, clock: Callable[[], float] = time.time) -> None:
        self.host = host
        self.access_key = access_key
        self.access_secret = access_secret
        self.post = post
        self.min_score = min_score
        self.clock = clock

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Optional["AcrCloudRecognizer"]:
        host, key, secret = (env.get(k, "").strip() for k in ("ACR_HOST", "ACR_ACCESS_KEY", "ACR_ACCESS_SECRET"))
        return cls(host, key, secret) if host and key and secret else None

    def sign(self, timestamp: str) -> str:
        message = f"POST\n/v1/identify\n{self.access_key}\naudio\n1\n{timestamp}"
        digest = hmac.new(self.access_secret.encode(), message.encode(), hashlib.sha1).digest()
        return base64.b64encode(digest).decode("ascii")

    async def identify(self, audio: Any, sr: int = SAMPLE_RATE) -> Optional[SongMatch]:
        sample = wav_bytes(audio, sr)
        timestamp = str(int(self.clock()))
        fields = {"access_key": self.access_key, "data_type": "audio", "signature_version": "1",
                  "signature": self.sign(timestamp), "sample_bytes": str(len(sample)), "timestamp": timestamp}
        result = await self.post(f"https://{self.host}/v1/identify", fields, sample)
        return self.parse(result, self.min_score)

    @staticmethod
    def parse(result: Any, min_score: float = 70.0) -> Optional[SongMatch]:
        metadata = (result or {}).get("metadata") or {}
        best: Optional[SongMatch] = None
        for kind in ("music", "humming"):
            for item in metadata.get(kind) or []:
                score = float(item.get("score") or 0)
                if score <= 1.0:
                    score *= 100  # humming scores come as 0-1, music as 0-100
                if score < min_score:
                    continue
                artists = item.get("artists") or []
                artist = str(artists[0].get("name", "")) if artists else ""
                title = str(item.get("title") or "")
                if title and (best is None or score / 100 > best.confidence):
                    best = SongMatch(title=title, artist=artist, source="acrcloud",
                                     confidence=round(score / 100, 2), query=f"{title} {artist}".strip())
        return best


class SongRecognizer:
    def __init__(self, recognizers: Sequence[Any], deadline_s: float = DEADLINE_S) -> None:
        self.recognizers = list(recognizers)
        self.deadline_s = deadline_s

    @property
    def names(self) -> List[str]:
        return [r.name for r in self.recognizers]

    async def _safe(self, recognizer: Any, audio: Any, sr: int) -> Optional[SongMatch]:
        try:
            return await recognizer.identify(audio, sr)
        except Exception as e:
            logger.warning(f"{recognizer.name} recognition failed: {e}")
            return None

    async def identify(self, audio: Any, sr: int = SAMPLE_RATE) -> Optional[SongMatch]:
        if not self.recognizers:
            return None
        tasks = [asyncio.create_task(self._safe(r, audio, sr)) for r in self.recognizers]
        best: Optional[SongMatch] = None
        try:
            for next_done in asyncio.as_completed(tasks, timeout=self.deadline_s):
                try:
                    match = await next_done
                except asyncio.TimeoutError:
                    break
                if match is None:
                    continue
                if match.source == "shazam":
                    return match
                if best is None or PRIORITY.get(match.source, 0) > PRIORITY.get(best.source, 0):
                    best = match
        except asyncio.TimeoutError:
            pass
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
        return best


class _AutoLanguage:
    """JARVIS's own command model, asked to detect the language for lyrics.

    Shares the loaded model - a second large Whisper would cost another
    ~1 GB of a 6 GB card that also holds the LLM.
    """

    language = "auto"

    def __init__(self, stt: Any) -> None:
        self.stt = stt
        self.model_size = getattr(stt, "model_size", "")

    async def transcribe(self, audio: Any) -> Optional[str]:
        return await self.stt.transcribe(audio, language="auto")


def lyrics_transcriber(shared: Any = None) -> Any:
    """Whisper with the language auto-detected (his songs are Hindi too).

    Reuses `shared` when it is already a large local model; otherwise its own
    large-v3-turbo from D:, loaded on the first song, not at startup.
    """
    from ..speech.local_stt import LocalSpeechToText

    if isinstance(shared, LocalSpeechToText) and shared.model_size in ("large-v3", "large-v3-turbo"):
        # The model itself, not a wrapper: the recogniser asks it for language
        # probabilities and per-language decodes (detect_language_sync,
        # decode_sync), which pass the language explicitly every call.
        return shared
    if not LocalSpeechToText.available():
        return None
    return LocalSpeechToText(model_size="large-v3-turbo", language="auto")


def build_recognizer(transcriber: Any = None, env: Mapping[str, str] = os.environ,
                     separator: Optional[Callable[[Any, int], Any]] = None,
                     cleaner: Optional[Callable[[Any], Any]] = None,
                     catalog: Any = "auto") -> SongRecognizer:
    recognizers: List[Any] = []
    if catalog == "auto":
        from .catalog import YouTubeMusicCatalog

        catalog = YouTubeMusicCatalog() if YouTubeMusicCatalog.available() else None
    if transcriber is not None:
        recognizers.append(LyricsRecognizer(transcriber, separator=separator, cleaner=cleaner,
                                            catalog=catalog))
    if ShazamRecognizer.available():
        recognizers.append(ShazamRecognizer())
    acr = AcrCloudRecognizer.from_env(env)
    if acr is not None:
        recognizers.append(acr)
    return SongRecognizer(recognizers)
