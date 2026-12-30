"""Unit tests for TinyASR audio preprocessing and ONNX inference/caching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spectroview.ai_features.stt.m_audio_preprocess import (
    N_MELS,
    TARGET_SAMPLE_RATE,
    StreamingResampler,
    compute_kaldi_fbank,
    is_speech_present,
    pcm_bytes_to_float32,
    resample_to_16k,
    split_long_audio,
)
from spectroview.ai_features.stt.m_stt_models import get_model_dir, get_model_spec
from spectroview.ai_features.stt.m_tinyasr_engine import (
    TAIL_SILENCE_SAMPLES,
    TinyASREngineCache,
    TinyASRSession,
    _build_language_masks,
)


class TestAudioPreprocess:
    def test_pcm_bytes_conversion_formats_and_stereo_mixdown(self):
        s16 = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
        out = pcm_bytes_to_float32(s16, "int16", channels=1)
        assert out.dtype == np.float32
        assert np.allclose(out, [0.0, 0.5, -0.5, 32767 / 32768], atol=1e-4)

        stereo = np.array([16384, 0, -16384, 16384], dtype=np.int16).tobytes()
        mono = pcm_bytes_to_float32(stereo, "int16", channels=2)
        assert mono.shape == (2,)
        assert np.allclose(mono, [0.25, 0.0], atol=1e-4)

        f32 = np.array([0.1, -0.25], dtype=np.float32).tobytes()
        assert np.allclose(pcm_bytes_to_float32(f32, "float32"), [0.1, -0.25])

    def test_resample_to_16k(self):
        wave_16k = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        same = resample_to_16k(wave_16k, 16000)
        assert same.shape == wave_16k.shape
        assert np.allclose(same, wave_16k)

        t = np.arange(4800, dtype=np.float32) / 48000.0
        wave_48k = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        out = resample_to_16k(wave_48k, 48000)
        assert abs(out.size - 1600) <= 2
        assert out.dtype == np.float32

    def test_is_speech_present(self):
        assert is_speech_present(np.zeros(4000, dtype=np.float32)) is False
        assert is_speech_present(np.ones(100, dtype=np.float32) * 0.5) is False
        assert is_speech_present(np.ones(4000, dtype=np.float32) * 0.05) is True

    def test_compute_kaldi_fbank_shape_and_determinism(self):
        t = np.arange(TARGET_SAMPLE_RATE, dtype=np.float32) / TARGET_SAMPLE_RATE
        sine = (0.2 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
        f1, l1 = compute_kaldi_fbank(sine)
        f2, l2 = compute_kaldi_fbank(sine)
        assert f1.shape == (1, 100, N_MELS)
        assert f1.dtype == np.float32
        assert l1.tolist() == [100]
        assert np.all(np.isfinite(f1))
        assert np.array_equal(f1, f2)
        assert np.array_equal(l1, l2)

    def test_compute_kaldi_fbank_handles_very_short_and_empty_audio(self):
        empty, elen = compute_kaldi_fbank(np.empty(0, dtype=np.float32))
        assert empty.shape == (1, 0, N_MELS)
        assert elen.tolist() == [0]

        short, slen = compute_kaldi_fbank(np.ones(80, dtype=np.float32) * 0.1)
        assert short.shape == (1, 1, N_MELS)
        assert slen.tolist() == [1]

    def test_streaming_resampler_high_snr_and_zero_drift(self):
        for sr, chunk_len in ((48000, 480), (44100, 512), (44100, 441)):
            n_in = sr * 3
            t = np.arange(n_in, dtype=np.float64) / float(sr)
            sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            rs = StreamingResampler(sr, TARGET_SAMPLE_RATE)
            outs = [rs.process(sig[i : i + chunk_len]) for i in range(0, n_in, chunk_len)]
            outs.append(rs.flush())
            cat = np.concatenate([o for o in outs if o.size > 0])
            expected_len = TARGET_SAMPLE_RATE * 3
            assert abs(cat.size - expected_len) <= 3
            # Compare interior against exact reference sine wave (float64 phase precision)
            ref_t = np.arange(cat.size, dtype=np.float64) / float(TARGET_SAMPLE_RATE)
            ref = (0.3 * np.sin(2.0 * np.pi * 440.0 * ref_t)).astype(np.float32)
            sl = slice(400, expected_len - 400)
            err = cat[sl] - ref[sl]
            rms_err = float(np.sqrt(np.mean(err * err)))
            snr_db = 20.0 * np.log10((0.3 / np.sqrt(2.0)) / max(1e-9, rms_err))
            assert snr_db > 70.0, f"Low SNR {snr_db:.1f} dB at {sr} Hz chunk={chunk_len}"

    def test_multichannel_4ch_picks_active_channel_without_cancellation(self):
        # Channel 0/1 inverted + zeroed, channel 2 carries real signal
        frames = 100
        mat = np.zeros((frames, 4), dtype=np.int16)
        mat[:, 0] = 10000
        mat[:, 1] = -10000
        mat[:, 2] = 16384
        mono = pcm_bytes_to_float32(mat.tobytes(), "int16", channels=4)
        assert mono.shape == (frames,)
        assert np.allclose(mono, 0.5, atol=1e-3)

    def test_split_long_audio_splits_at_quiet_boundary(self):
        # 50 seconds with a silent valley around 36 seconds
        audio = np.ones(50 * TARGET_SAMPLE_RATE, dtype=np.float32) * 0.2
        audio[36 * TARGET_SAMPLE_RATE : 37 * TARGET_SAMPLE_RATE] = 0.0
        parts = split_long_audio(audio, max_samples=640_000, target_chunk_samples=608_000)
        assert len(parts) == 2
        assert sum(p.size for p in parts) == audio.size
        assert all(p.size <= 640_000 for p in parts)


class _FakeORT:
    def __init__(self, role: str, emissions: list[tuple[int, int]] | None = None, vocab_size: int = 8):
        self.role = role
        self._emissions = emissions or []
        self._step_idx = 0
        self._vocab_size = vocab_size
        self.closed = False

    def get_inputs(self):
        if self.role == "decoder":
            return [SimpleNamespace(name="tokens", shape=[1, 2]), SimpleNamespace(name="h", shape=[1, 1, 4]), SimpleNamespace(name="c", shape=[1, 1, 4])]
        return []

    def run(self, _names, inputs):
        if self.role == "encoder":
            return np.zeros((1, 4, 4), dtype=np.float32), np.array([4], dtype=np.int64)
        if self.role == "decoder":
            return (
                np.zeros((1, 4), dtype=np.float32),
                np.zeros((1, 1, 4), dtype=np.float32),
                np.zeros((1, 1, 4), dtype=np.float32),
            )
        # joiner returns (logits, durations)
        logits = np.full((1, self._vocab_size), -10.0, dtype=np.float32)
        durations = np.full((1, 3), -10.0, dtype=np.float32)
        if self._step_idx < len(self._emissions):
            tok, dur = self._emissions[self._step_idx]
            self._step_idx += 1
        else:
            tok, dur = 0, 1
        logits[0, tok] = 10.0
        durations[0, dur] = 10.0
        return [logits, durations]


class TestTinyASREngineAndCache:
    def test_language_masks_isolate_language_blocks_and_exclusive_chars(self):
        tokens = ["<blk>", ".", "▁hi", "▁hi2", "▁п", "▁ґ", "▁і", "▁ї"]
        cfg = {
            "language_slots": {"en": 0, "ru": 1, "uk": 2},
            "shared_vocab_size": 2,
            "language_vocab_size": 2,
            "first_block_all": False,
            "language_characters": {"uk": "ґ"},
        }
        masks = _build_language_masks(tokens, cfg)
        assert masks["en"][2] == False  # noqa: E712
        assert masks["en"][4] == True   # noqa: E712
        assert masks["ru"][5] == True   # noqa: E712  (exclusive uk char)
        assert masks["uk"][6] == False  # noqa: E712  (uk block token allowed)
        assert masks["en"][6] == True   # noqa: E712  (uk block token masked for en)

    def test_session_greedy_tdt_decoding_filters_eou(self, tmp_path):
        tokens = ["<blk>", "▁Hello", "▁world", "<eou>", ".", "<unused>"]
        cfg = {
            "language_slots": {"en": 0},
            "shared_vocab_size": 6,
            "language_vocab_size": 0,
            "first_block_all": False,
            "context_size": 2,
            "blank_idx": 0,
            "eou_idx": 3,
            "max_tokens_per_step": 3,
            "max_audio_samples": 640_000,
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (tmp_path / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")

        def factory(path: Path, _threads: int):
            if "encoder" in path.name:
                return _FakeORT("encoder")
            if "decoder" in path.name:
                return _FakeORT("decoder")
            return _FakeORT("joiner", emissions=[(1, 1), (3, 0), (2, 1), (4, 1), (0, 1)], vocab_size=len(tokens))

        sess = TinyASRSession(tmp_path, session_factory=factory)
        audio = np.ones(4000, dtype=np.float32) * 0.1
        text = sess.transcribe(audio, "en", sample_rate=16000)
        assert text == "Hello world."
        sess.close()

    def test_engine_cache_reuses_same_and_evicts_on_language_switch(self, tmp_path):
        # Create minimal valid packs for en and fr
        for code in ("en", "fr"):
            spec = get_model_spec(code)
            mdir = Path(get_model_dir(tmp_path, spec))
            mdir.mkdir(parents=True, exist_ok=True)
            cfg = {
                "model_type": "tinyasr",
                "language_slots": {code: 0},
                "shared_vocab_size": 32,
                "language_vocab_size": 1024,
                "context_size": 2,
                "blank_idx": 0,
            }
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (mdir / "tokens.json").write_text(json.dumps(["<blk>", "a"] * 100), encoding="utf-8")
            for fspec in spec.files:
                if fspec.filename.endswith(".onnx"):
                    (mdir / fspec.filename).write_bytes(b"\x08\x09" + b"\x00" * fspec.expected_min_bytes)

        created: list[str] = []
        closed: list[str] = []

        class _DummySession:
            def __init__(self, path: str) -> None:
                self.name = Path(path).name
                created.append(self.name)

            def close(self) -> None:
                closed.append(self.name)

        cache = TinyASREngineCache(max_cached_models=1)
        en_spec = get_model_spec("en")
        fr_spec = get_model_spec("fr")

        s1 = cache.get_or_load(en_spec, tmp_path, session_builder=_DummySession)
        s2 = cache.get_or_load(en_spec, tmp_path, session_builder=_DummySession)
        assert s1 is s2
        assert created == ["en-ru-uk"]

        # Warm cache hit must not re-run full validate_model_dir JSON/header checks
        import spectroview.ai_features.stt.m_tinyasr_engine as eng_mod
        orig_val = eng_mod.validate_model_dir
        try:
            eng_mod.validate_model_dir = lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("validate_model_dir should not run on warm cache hit")
            )
            assert cache.get_or_load(en_spec, tmp_path, session_builder=_DummySession) is s1
        finally:
            eng_mod.validate_model_dir = orig_val

        cache.get_or_load(fr_spec, tmp_path, session_builder=_DummySession)
        assert created == ["en-ru-uk", "fr-de"]
        assert closed == ["en-ru-uk"]
        assert cache.cached_model_ids == ("fr-de",)

        cache.unload()
        assert cache.cached_model_ids == ()
        assert closed == ["en-ru-uk", "fr-de"]

    def test_session_appends_tail_silence_and_filters_left_context_words(self, tmp_path):
        tokens = ["<blk>", "▁old", "▁ctx", "▁new", "▁word", "<eou>", "."]
        cfg = {
            "language_slots": {"en": 0},
            "shared_vocab_size": 7,
            "language_vocab_size": 0,
            "first_block_all": False,
            "context_size": 2,
            "blank_idx": 0,
            "eou_idx": 5,
            "subsampling_factor": 4,
            "max_tokens_per_step": 3,
            "max_audio_samples": 640_000,
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (tmp_path / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")

        seen_feature_lens: list[int] = []

        class _EncSpy(_FakeORT):
            def run(self, _names, inputs):
                flen = int(inputs["features_lens"][0])
                seen_feature_lens.append(flen)
                n_enc = max(4, flen // 4)
                return np.zeros((1, n_enc, 4), dtype=np.float32), np.array([n_enc], dtype=np.int64)

        def factory(path: Path, _threads: int):
            if "encoder" in path.name:
                return _EncSpy("encoder")
            if "decoder" in path.name:
                return _FakeORT("decoder")
            # Emit "old" at frame 0 (0.0s), "ctx" at frame 1 (0.04s), wait blanks until frame 25 (1.0s), then "new word."
            emissions = [(1, 1), (2, 1)] + [(0, 1)] * 23 + [(3, 1), (4, 1), (6, 1)]
            return _FakeORT("joiner", emissions=emissions, vocab_size=len(tokens))

        sess = TinyASRSession(tmp_path, session_factory=factory)
        left_ctx = np.ones(16_000, dtype=np.float32) * 0.05  # 1.0 s context
        new_audio = np.ones(16_000, dtype=np.float32) * 0.08  # 1.0 s new speech
        out = sess.transcribe(new_audio, "en", left_context=left_ctx)
        assert out == "new word."
        # Features should include left_ctx (1.0s) + new_audio (1.0s) + TAIL_SILENCE_SAMPLES (0.8s) = ~280 frames
        expected_min_frames = (left_ctx.size + new_audio.size + TAIL_SILENCE_SAMPLES) // 160 - 2
        assert seen_feature_lens[0] >= expected_min_frames
        sess.close()
