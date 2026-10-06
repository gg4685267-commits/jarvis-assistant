"""Hearing Gautam sing, working out the song, playing it - and every guard around that."""

import asyncio
import json

import numpy as np
import pytest

from jarvis.music.listener import SongListener
from jarvis.music.play import VideoHit, YouTubePlayer, best_hit, rank, watch_url
from jarvis.music.recognize import (
    AcrCloudRecognizer, LyricsRecognizer, ShazamRecognizer, SongMatch, SongRecognizer,
    content_words, lyrics_transcriber, music_bed_ratio,
)
from jarvis.music.singing import SingingDetector, features, held_mask, score
from jarvis.voice import stack

SR = 16000


def harmonic(freqs_per_frame, seconds_per_value):
    """A voiced, harmonic-rich tone following a pitch contour."""
    contour = np.repeat(np.asarray(freqs_per_frame, float), int(seconds_per_value * SR))
    phase = 2 * np.pi * np.cumsum(contour) / SR
    tone = sum(np.sin(k * phase) / k for k in range(1, 6))
    return (0.2 * tone / np.abs(tone).max()).astype(np.float32)


def sung_melody(seconds=4.0):
    notes = [220.0, 247.0, 262.0, 294.0, 262.0, 247.0, 220.0, 196.0]
    reps = int(np.ceil(seconds / (0.4 * len(notes))))
    return harmonic(notes * reps, 0.4)[: int(seconds * SR)]


def spoken_like(seconds=4.0):
    """Pitch gliding the whole time, with gaps - how speech moves."""
    rng = np.random.default_rng(0)
    parts = []
    while sum(len(p) for p in parts) < seconds * SR:
        start, end = rng.uniform(100, 180, 2)
        glide = harmonic(np.linspace(start, end, 25), 0.01)  # a 250 ms glide
        parts += [glide, np.zeros(int(0.12 * SR), np.float32)]
    return np.concatenate(parts)[: int(seconds * SR)]


# ---- singing ---------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _praat():
    stack.ensure_pylib()
    pytest.importorskip("parselmouth")


def test_singing_scores_high_and_talking_low():
    sung = score(features(sung_melody()))
    talked = score(features(spoken_like()))
    assert sung > 0.8
    assert talked < 0.3


def test_held_notes_are_found():
    cents = np.r_[np.full(20, 1000.0), np.linspace(1000, 1300, 10), np.full(5, 1300.0)]
    held = held_mask(cents)
    assert held[:20].all() and not held[-5:].any()


def test_detector_needs_enough_singing_inside_the_window():
    now = [0.0]
    detector = SingingDetector(threshold=0.5, need_seconds=8.0, window_seconds=20.0,
                               clock=lambda: now[0], scorer=lambda audio: 0.9)
    three_s = np.zeros(3 * SR, np.float32)
    assert detector.offer(three_s) is None
    now[0] = 5.0
    assert detector.offer(three_s) is None
    now[0] = 30.0  # the first two fell out of the 20 s window
    assert detector.offer(three_s) is None
    now[0] = 32.0
    assert detector.offer(three_s) is None
    now[0] = 34.0
    clip = detector.offer(three_s)
    assert clip is not None and len(clip) == 9 * SR


def test_detector_ignores_talking():
    detector = SingingDetector(scorer=lambda audio: 0.1)
    assert all(detector.offer(np.zeros(10 * SR, np.float32)) is None for _ in range(3))


# ---- playing ----------------------------------------------------------------------


def test_ranking_prefers_the_record_over_reactions_and_covers():
    hits = [VideoHit("a", "Tum Hi Ho reaction video", "Someone", 400),
            VideoHit("b", "Tum Hi Ho (Lyrical)", "T-Series", 262),
            VideoHit("c", "Tum Hi Ho", "Arijit Singh - Topic", 262)]
    assert best_hit(hits).id == "c"
    assert rank(hits[0]) < 0


def test_every_hit_unusable_means_nothing_plays():
    assert best_hit([VideoHit("x", "karaoke cover mashup", "", 200)]) is None
    assert best_hit([]) is None


def test_player_opens_the_exact_video():
    opened = []
    player = YouTubePlayer(opener=opened.append,
                           search=lambda q: [VideoHit("abc123", "Song (Official Audio)", "X - Topic", 200)])
    url = player.play(SongMatch("Song", "X", "shazam"))
    assert url == watch_url("abc123") == "https://www.youtube.com/watch?v=abc123"
    assert opened == [url]
    assert player.play(SongMatch("Song", video_id="zzz")) == watch_url("zzz")


# ---- recognisers ----------------------------------------------------------------------


class Transcriber:
    def __init__(self, text):
        self.text = text

    async def transcribe(self, audio):
        return self.text


def test_lyrics_turn_into_the_video():
    rec = LyricsRecognizer(Transcriber("tum hi ho ab tum hi ho zindagi ab tum hi ho"),
                           search=lambda q: [VideoHit("v1", "Tum Hi Ho (Official)", "T-Series", 262)])
    match = asyncio.run(rec.identify(np.zeros(SR, np.float32)))
    assert match.video_id == "v1" and match.source == "lyrics" and match.query.startswith("tum hi ho")


def test_too_few_words_is_no_match():
    rec = LyricsRecognizer(Transcriber("la la la hmm"), search=lambda q: pytest.fail("searched"))
    assert asyncio.run(rec.identify(np.zeros(SR, np.float32))) is None


def test_content_words_drop_fillers_in_both_languages():
    assert content_words("Oh la la, tum hi ho, ab tum hi ho") == ["hi", "ab", "hi"]


def test_music_bed_ratio_separates_voice_band_from_drums():
    t = np.arange(SR) / SR
    voice = np.sin(2 * np.pi * 300 * t)
    drums = np.sin(2 * np.pi * 60 * t) + np.sin(2 * np.pi * 7000 * t)
    assert music_bed_ratio(voice) < 0.1 < 0.5 < music_bed_ratio(drums)


def test_shazam_match_is_read():
    class Client:
        async def recognize(self, data):
            assert data[:4] == b"RIFF"
            return {"track": {"title": "Kesariya", "subtitle": "Arijit Singh"}}

    match = asyncio.run(ShazamRecognizer(lambda: Client()).identify(np.zeros(SR, np.float32)))
    assert match.label == "Kesariya — Arijit Singh" and match.source == "shazam"


def test_acrcloud_parses_music_and_humming_scores():
    music = {"metadata": {"music": [{"title": "Song", "score": 85, "artists": [{"name": "A"}]}]}}
    hum = {"metadata": {"humming": [{"title": "Hum", "score": 0.74, "artists": [{"name": "B"}]}]}}
    weak = {"metadata": {"humming": [{"title": "Weak", "score": 0.4}]}}
    assert AcrCloudRecognizer.parse(music).title == "Song"
    assert AcrCloudRecognizer.parse(hum).confidence == pytest.approx(0.74)
    assert AcrCloudRecognizer.parse(weak) is None
    assert AcrCloudRecognizer.parse({"status": {"code": 1001}}) is None


def test_acrcloud_needs_all_three_keys_and_signs_requests():
    assert AcrCloudRecognizer.from_env({"ACR_HOST": "h"}) is None
    sent = {}

    async def post(url, fields, sample):
        sent.update(url=url, **fields)
        return {"metadata": {"music": [{"title": "T", "score": 90}]}}

    rec = AcrCloudRecognizer("identify-eu-west-1.acrcloud.com", "key", "secret", post=post, clock=lambda: 1700000000)
    assert asyncio.run(rec.identify(np.zeros(SR, np.float32))).title == "T"
    assert sent["url"] == "https://identify-eu-west-1.acrcloud.com/v1/identify"
    assert sent["signature"] == rec.sign("1700000000") and sent["timestamp"] == "1700000000"


class Fixed:
    def __init__(self, name, match=None, delay=0.0, error=None):
        self.name, self.match, self.delay, self.error = name, match, delay, error

    async def identify(self, audio, sr=SR):
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.match


def test_shazam_wins_and_acrcloud_beats_lyrics():
    lyrics = Fixed("lyrics", SongMatch("L", source="lyrics"))
    acr = Fixed("acrcloud", SongMatch("A", source="acrcloud"), delay=0.01)
    shazam = Fixed("shazam", SongMatch("S", source="shazam"), delay=0.02)
    assert asyncio.run(SongRecognizer([lyrics, acr, shazam]).identify(None)).title == "S"
    assert asyncio.run(SongRecognizer([lyrics, acr]).identify(None)).title == "A"


def test_recogniser_failures_do_not_crash():
    broken = Fixed("shazam", error=ConnectionError("no network"))
    slow = Fixed("acrcloud", SongMatch("late", source="acrcloud"), delay=5.0)
    assert asyncio.run(SongRecognizer([broken, slow], deadline_s=0.1).identify(None)) is None
    assert asyncio.run(SongRecognizer([]).identify(None)) is None


def test_lyrics_transcriber_autodetects_language():
    transcriber = lyrics_transcriber()
    if transcriber is None:
        pytest.skip("faster-whisper not installed")
    assert transcriber.language == "auto" and transcriber.model_size == "large-v3-turbo"


# ---- the listener's guards ------------------------------------------------------------


class Meter:
    def __init__(self, playing=False):
        self.is_playing = playing

    def playing(self):
        return self.is_playing


class Recognizer:
    def __init__(self, match=SongMatch("Kesariya", "Arijit Singh", "lyrics", 0.8, "vid")):
        self.match, self.calls = match, 0
        self.names = ["fake"]

    async def identify(self, clip):
        self.calls += 1
        return self.match


class Player:
    def __init__(self):
        self.played = []

    def play(self, match):
        self.played.append(match.title)
        return watch_url(match.video_id or "x")


def listener(**kw):
    clock = kw.pop("clock", [0.0])
    detector = SingingDetector(scorer=lambda audio: 0.9, need_seconds=1.0, clock=lambda: clock[0])
    defaults = dict(meter=Meter(), clock=lambda: clock[0])
    defaults.update(kw)
    return SongListener(detector, kw.pop("recognizer", Recognizer()), kw.pop("player", Player()),
                        **{k: v for k, v in defaults.items() if k not in ("recognizer", "player")})


SUNG = np.zeros(2 * SR, np.float32)


def test_singing_plays_the_song_and_announces_it():
    said, pops = [], []
    player = Player()
    l = listener(player=player, announce=said.append, pop=lambda d, idle: pops.append(d))
    match = asyncio.run(l.on_ambient(SUNG, "kesariya tera ishq hai piya"))
    assert match.title == "Kesariya" and player.played == ["Kesariya"]
    assert said == ["Playing Kesariya, boss."]
    assert any("Playing Kesariya" in p for p in pops)


def test_no_detection_while_pc_is_playing():
    recognizer = Recognizer()
    l = listener(meter=Meter(playing=True), recognizer=recognizer)
    assert asyncio.run(l.on_ambient(SUNG)) is None
    assert recognizer.calls == 0 and l.skipped_playing == 1


def test_cooldown_after_autoplay():
    clock = [0.0]
    recognizer = Recognizer()
    l = listener(clock=clock, recognizer=recognizer)
    assert asyncio.run(l.on_ambient(SUNG)) is not None
    clock[0] = 300.0
    assert asyncio.run(l.on_ambient(SUNG)) is None  # 5 min later: still cooling down
    clock[0] = 601.0
    assert asyncio.run(l.on_ambient(SUNG)) is not None
    assert recognizer.calls == 2


def test_only_his_singing_counts_when_the_lock_is_on():
    recognizer = Recognizer()

    async def not_him(clip):
        return False

    l = listener(owner_check=not_him, recognizer=recognizer)
    assert asyncio.run(l.on_ambient(SUNG)) is None
    assert recognizer.calls == 0 and l.not_owner == 1


def test_switched_off_means_nothing_happens():
    recognizer = Recognizer()
    l = listener(recognizer=recognizer)
    assert "stop" in l.set_enabled(False)
    assert asyncio.run(l.on_ambient(SUNG)) is None and recognizer.calls == 0


def test_no_match_is_said_not_crashed():
    pops = []
    l = listener(recognizer=Recognizer(match=None), pop=lambda d, idle: pops.append((d, idle)))
    assert asyncio.run(l.on_ambient(SUNG)) is None
    assert l.misses == 1 and pops[-1][1] is True


def test_identify_on_command_skips_the_singing_gate(tmp_path):
    l = listener(audit_path=tmp_path / "audit.log")
    reply = asyncio.run(l.identify_now(np.zeros(SR, np.float32)))
    assert reply == "That's Kesariya — Arijit Singh. Playing it."
    entry = json.loads((tmp_path / "audit.log").read_text("utf-8").splitlines()[-1])
    assert entry["event"] == "song_autoplay" and entry["tool"] == "youtube"
    assert entry["detail"].endswith("watch?v=vid") and set(entry) == {"ts", "event", "tool", "detail"}


def test_lyrics_share_a_large_command_model():
    """The command model itself is reused: each decode names its language."""
    from jarvis.speech.local_stt import LocalSpeechToText

    if not LocalSpeechToText.available():
        pytest.skip("faster-whisper not installed")
    base = LocalSpeechToText(model_size="large-v3-turbo", language="en")
    assert lyrics_transcriber(base) is base
    assert hasattr(base, "decode_sync") and hasattr(base, "detect_language_sync")


# ---- the exact-track analysis (catalogue + real lyrics) ---------------------------------

from jarvis.music.catalog import CatalogSong  # noqa: E402
from jarvis.music.recognize import Hypothesis, plan_languages  # noqa: E402

TUM_HI_HO = "हम तेरे बिन अब रह नहीं सकते\nतेरे बिन क्या वजूद मेरा\nतुम ही हो, अब तुम ही हो\nज़िंदगी अब तुम ही हो"
MERI_AASHIQUI = "Meri aashiqui ab tum hi ho\nMeri zindagi ab tum hi ho\nTeri yaadon mein"
KESARIYA = "Mujhko itna bataye koi\nKaise tujhse dil na lagaye koi\nKesariya tera ishq hai piya"


class Catalog:
    def __init__(self, results, lyrics):
        self.results, self.lyric_texts, self.queries = results, lyrics, []

    def search(self, query, limit=5):
        self.queries.append(query)
        return self.results.get(query, self.results.get("*", []))[:limit]

    def lyrics(self, video_id):
        return self.lyric_texts.get(video_id)


def song(vid, title, artist):
    return CatalogSong(vid, title, [artist])


def test_sung_hindi_is_decoded_as_hindi_not_urdu():
    assert plan_languages([("ur", 0.70), ("hi", 0.15), ("en", 0.074), ("ar", 0.013)]) == ["hi", "en"]
    assert plan_languages([("en", 0.97), ("de", 0.01)]) == ["en"]
    assert plan_languages([("pa", 0.6), ("hi", 0.3)])[:2] == ["hi", "pa"]


def test_lyrics_pick_the_exact_track_even_when_search_ranks_it_second():
    catalog = Catalog(
        {"*": [song("mA", "Meri Aashiqui", "Arijit Singh"), song("tHH", "Tum Hi Ho", "Arijit Singh")]},
        {"mA": MERI_AASHIQUI, "tHH": TUM_HI_HO},
    )
    rec = LyricsRecognizer(Transcriber(""), catalog=catalog)
    heard = [Hypothesis("हम तेरे बिन अब रह नहीं सकते तेरे बिन क्या वजूद मेरा", -0.3, "hi")]
    match = asyncio.run(rec.identify_text(heard))
    assert match.video_id == "tHH" and match.title == "Tum Hi Ho"
    assert match.confidence >= 0.55
    assert any(q.startswith("ham tere bin") for q in catalog.queries)  # romanised query tried too


def test_a_wrong_song_with_lyrics_scores_low():
    catalog = Catalog({"*": [song("k", "Kesariya", "Arijit Singh")]}, {"k": KESARIYA})
    rec = LyricsRecognizer(Transcriber(""), catalog=catalog)
    match = asyncio.run(rec.identify_text([Hypothesis("is this the real life is this just fantasy", -0.2, "en")]))
    assert match.confidence < 0.55  # search put it first, the lyrics say no


def test_without_lyrics_to_check_it_is_never_sure():
    catalog = Catalog({"*": [song("x", "Some Song", "Someone")]}, {})
    rec = LyricsRecognizer(Transcriber(""), catalog=catalog)
    match = asyncio.run(rec.identify_text([Hypothesis("words that cannot be checked here", -0.2, "en")]))
    assert match.confidence <= 0.6


def test_looping_decodes_are_thrown_out():
    class Stt:
        async def ensure_loaded(self):
            pass

        def detect_language_sync(self, clip):
            return [("en", 0.9)]

        def decode_sync(self, clip, language):
            return "No, no, no, no, no, no, no", -0.75

    rec = LyricsRecognizer(Stt(), catalog=Catalog({}, {}))
    assert asyncio.run(rec.identify(np.zeros(SR, np.float32))) is None


# ---- not sure? keep listening; never play a guess ----------------------------------------


class Unsure(Recognizer):
    """Not sure on short clips, sure once it has heard enough."""

    def __init__(self, sure_after_s=None):
        super().__init__()
        self.sure_after_s, self.lengths = sure_after_s, []

    async def identify(self, clip):
        self.calls += 1
        self.lengths.append(len(clip) / SR)
        sure = self.sure_after_s is not None and len(clip) / SR >= self.sure_after_s
        return SongMatch("Kesariya", "Arijit Singh", "lyrics", 0.9 if sure else 0.4, "vid")


def test_a_guess_is_not_played_and_more_singing_is_awaited():
    pops, player, recognizer = [], Player(), Unsure(sure_after_s=3.5)
    l = listener(player=player, recognizer=recognizer, pop=lambda d, idle: pops.append(d))
    assert asyncio.run(l.on_ambient(SUNG)) is None          # 2 s: 40% -> not played
    assert player.played == [] and any("keep singing" in p for p in pops)
    match = asyncio.run(l.on_ambient(SUNG))                  # +2 s, judged together: sure
    assert match.title == "Kesariya" and player.played == ["Kesariya"]
    assert recognizer.lengths == [2.0, 4.0]


def test_still_unsure_after_more_singing_gives_up_without_playing():
    pops, player = [], Player()
    l = listener(player=player, recognizer=Unsure(), pop=lambda d, idle: pops.append(d))
    asyncio.run(l.on_ambient(SUNG))
    assert asyncio.run(l.on_ambient(SUNG)) is None
    assert player.played == [] and "best guess" in pops[-1]


def test_emergency_stop_blocks_song_autoplay():
    recognizer, player = Recognizer(), Player()
    l = listener(recognizer=recognizer, player=player, blocked=lambda: True)
    assert asyncio.run(l.on_ambient(SUNG)) is None
    assert recognizer.calls == 0 and player.played == []
    assert "emergency stop" in asyncio.run(l.identify_now(SUNG))


def test_asked_and_unsure_says_its_best_guess():
    l = listener(recognizer=Unsure())
    assert asyncio.run(l.identify_now(SUNG)) == "I'm not sure. Maybe Kesariya — Arijit Singh?"
