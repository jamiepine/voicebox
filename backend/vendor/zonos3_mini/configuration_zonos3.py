"""ZONOS3-Mini configuration for transformers (remote code).

The four parts are plain dicts so the config round-trips through ``config.json`` on every transformers version:
``lm`` (the language model sizes and token ids), ``codec`` (the keep2_plain iSTFT decoder), ``speaker_encoder`` (the
ownmect_s2 MECT-B2 encoder) and ``generation`` (request defaults: sampling, silence prefill, output stage, languages).
Checkpoint-specific values (including condition edges) are stored in ``config.json``; defaults match the release.
"""

from transformers import PretrainedConfig

RELEASE_LM = {
    "n_layers": 11,
    "dim": 1024,
    "head_dim": 32,
    "n_heads": 16,
    "n_kv_heads": 4,
    "norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_seqlen": 32768,
    "loss_softcap": 15.0,
    "gdn_period": 4,
    "gdn_heads": 4,
    "gdn_head_dim": 128,
    "gdn_kernel": 4,
    "ffn_hidden": 2048,
    "moe_hidden": 1536,
    "moe_routed_dim": 256,
    "n_experts": 64,
    "moe_topk": 2,
    "n_codebooks": 10,
    "codebook_size": 4096,
    "eoa_id": 4096,
    "audio_pad_id": 4097,
    "text_vocab": 8196,
    "text_rows": 8197,
    "speaker_embedding_dim": 192,
    "reference_max_frames": 900,
    "condition_names": ["loudness", "fmax", "speaking_rate"],
    "condition_bucket_counts": [10, 10, 30],
    "condition_edges": {},
}


def _moss(inp, d, heads, ff, context, out):
    """One decoder transformer stage; ``output_dimension`` None = no output projection (the last stage)."""
    return {
        "input_dimension": inp,
        "d_model": d,
        "num_heads": heads,
        "dim_feedforward": ff,
        "context_frames": context,
        "num_layers": 2,
        "output_dimension": out,
    }


RELEASE_CODEC = {
    "codebook_size": 4096,
    "codebook_dim": 8,
    "residual_codebooks": 9,
    "latent_dim": 1024,
    "semantic_width": 768,
    "semantic_hidden": 2048,
    "semantic_depth": 4,
    # decoder stages 0, 2, 4, 6, 8 (each followed by a x2 un-patch but the last)
    "stages": [
        _moss(1024, 1280, 20, 5120, 150, 1280),
        _moss(640, 768, 12, 3072, 300, 768),
        _moss(384, 768, 12, 3072, 480, 768),
        _moss(384, 768, 12, 3072, 480, 768),
        _moss(384, 768, 12, 3072, 480, None),
    ],
    "head_depth": 8,
    "head_hidden": 2048,
    "n_ffts": [736, 2208],
    "head_hop": 184,
    "fir_kernel": 127,
    # 44160 -> 44100 Hz sinc resampler (torchaudio Resample(44160, 44100, lowpass_filter_width=16, rolloff=0.99))
    "resample_orig": 736,
    "resample_new": 735,
    "resample_width": 17,
    "hop": 2940,
}

RELEASE_SPEAKER_ENCODER = {
    "embed_dim": 192,
    "sample_rate": 16000,
    "max_seconds": 60.0,
    "waveform_scale": 32768.0,
    "num_mel_bins": 80,
    "frame_length_ms": 25.0,
    "frame_shift_ms": 10.0,
    "in_channels": 32,
    "feat_dim": 80,
    "hidden_dim": 64,
    "num_experts": 4,
    "bottleneck_dim": 128,
    # MECT_B2: per stage, per block [cnn_num, out_channels, stride_f, stride_t, expansion]
    "stages": [
        [[3, 32, 1, 1, 4]] * 2,
        [[3, 64, 2, 1, 2]] + [[3, 64, 1, 2, 2]] * 3,
        [[3, 128, 2, 1, 2]] + [[3, 128, 1, 2, 2]] * 4,
        [[3, 256, 2, 1, 1]] + [[2, 256, 1, 2, 1]] * 2,
    ],
}

RELEASE_GENERATION = {
    "silence_frame": [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337],
    "silence_prefill_frames": 3,
    "silence_prefill_max_frames": 30,
    "decode_context_frames": 30,
    "overlap_frames": 4,
    "headroom_db": 3.0,
    "output_limit_dbfs": -1.0,
    "temperature": 0.75,
    "topk": 80,
    "top_p": 0.69,
    "min_p": 0.0,
    "repetition_penalty": 2.4,
    "repetition_window": 96,
    "repetition_codebooks": 6,
    # Request language code -> zyphra_textnorm grammar; None passes text through with line breaks collapsed.
    "languages": {
        "en_us": "en",
        "en_gb": "en",
        "fr_fr": "fr",
        "de": "de",
        "es": "es",
        "it": "it",
        "pt_br": "pt",
        "ja": "ja",
        "cmn": "zh",
        "ko": "ko",
        "ar": None,
        "bn": None,
        "bg": None,
        "cs": None,
        "da": None,
        "nl": None,
        "fi": None,
        "ka": None,
        "el": None,
        "gu": None,
        "he": None,
        "hi": None,
        "hu": None,
        "id": None,
        "kn": None,
        "ms": None,
        "ml": None,
        "mr": None,
        "no": None,
        "or": None,
        "pl": None,
        "pa": None,
        "ro": None,
        "ru": None,
        "sk": None,
        "sv": None,
        "tl": None,
        "ta": None,
        "te": None,
        "th": None,
        "tr": None,
        "uk": None,
        "ur": None,
        "vi": None,
    },
    "markup_tags": ["laugh", "breath", "sigh", "cough", "panting", "shouting", "crying"],
}


class Zonos3MiniConfig(PretrainedConfig):
    model_type = "zonos3_mini"

    def __init__(
        self,
        lm=None,
        codec=None,
        speaker_encoder=None,
        generation=None,
        sampling_rate=44100,
        **kwargs,
    ):
        self.lm = dict(RELEASE_LM if lm is None else lm)
        self.codec = dict(RELEASE_CODEC if codec is None else codec)
        self.speaker_encoder = dict(RELEASE_SPEAKER_ENCODER if speaker_encoder is None else speaker_encoder)
        self.generation = dict(RELEASE_GENERATION if generation is None else generation)
        self.sampling_rate = int(sampling_rate)
        super().__init__(**kwargs)
