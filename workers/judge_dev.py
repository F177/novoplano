"""Juiz de naturalidade pt-BR: fala humana real × fala sintética (2026-11-08).

Os preditores de MOS com licença ok (UTMOSv2, Audiobox Aesthetics) discordaram do fundador
(Spearman por voz de −0,5 a −0,8 contra 136 notas cegas). Este juiz aprende o contrário do que
eles aprendem: o que separa uma pessoa brasileira falando de verdade (YODAS2, áudio confirmado
pt) dos nossos TTS falando **os mesmos textos**. Nota = P(real).

Etapas (uma por venv):
- `synth_kitten` (`tts-kitten`): as 6 vozes prontas pt do KittenTTS 2 leem textos do YODAS2;
- `synth_chatterbox` (`tts-cbv3`): o Chatterbox V3 pt-BR clona outro trecho do mesmo vídeo e lê o
  texto (mesma voz, só a fala é sintética: força o juiz a olhar a fala, não o timbre);
- `train` (`dados`): HuBERT-large (Apache-2.0) → média e desvio das camadas 6–18 → regressão
  logística; treino e teste separados por vídeo; canal igualado (16 kHz, passa-baixa 7 kHz, mesmo
  RMS) para o juiz não aprender "YouTube tem ruído".

Vale só depois de validado contra as notas cegas do fundador (`validate`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

KITTEN_VOICES = ["Portuguese", "PortugueseBeach", "PortugueseBusiness", "PortugueseGrandpaFarm",
                 "PortugueseNewsAnchor", "PortugueseFado"]
SSL_MODEL = "facebook/hubert-large-ll60k"
LAYERS = range(6, 19)
SR = 16000


def _rows(manifest: Path, min_s: float = 3.0, max_s: float = 10.0) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if min_s <= r["segundos"] <= max_s]


def split_by_video(videos: list[str], test_share: float = 0.2, seed: int = 0) -> set[str]:
    """Vídeos de teste (inteiros), para nenhum locutor aparecer no treino e no teste."""
    vids = sorted(set(videos))
    random.Random(seed).shuffle(vids)
    return set(vids[: max(1, int(len(vids) * test_share))])


def synth_kitten(manifest: Path, out: Path, per_voice: int = 200, seed: int = 0) -> None:
    import numpy as np
    import soundfile as sf
    from kittenml import KittenTTS

    rows = _rows(manifest)
    random.Random(seed).shuffle(rows)
    tts = KittenTTS("KittenML/kitten-tts-2")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "kitten.jsonl").open("w", encoding="utf-8") as f:
        for v, voice in enumerate(KITTEN_VOICES):
            for r in rows[v * per_voice:(v + 1) * per_voice]:
                wav = np.asarray(tts.generate(r["texto"], voice=voice), dtype=np.float32)
                path = out / "kitten" / voice / f"{r['id']}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, wav, tts.sample_rate)
                f.write(json.dumps({"id": r["id"], "video": r["video"], "wav": str(path),
                                    "motor": f"kitten/{voice}"}, ensure_ascii=False) + "\n")
            print(json.dumps({"voz": voice}), flush=True)


def synth_chatterbox(manifest: Path, out: Path, n: int = 800, seed: int = 1) -> None:
    import os
    import sys

    import soundfile as sf

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.tts import ChatterboxTTS

    rows = _rows(manifest)
    by_video: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_video.setdefault(r["video"], []).append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    model = ChatterboxTTS.from_pretrained("cuda")
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    with (out / "chatterbox.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            refs = [c for c in by_video[r["video"]] if c["id"] != r["id"] and c["segundos"] >= 5]
            if not refs:
                continue
            wav = model.generate(r["texto"], audio_prompt_path=rng.choice(refs)["wav"],
                                 language_id="pt")
            path = out / "chatterbox" / f"{r['id']}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, wav.squeeze(0).cpu().numpy(), model.sr)
            f.write(json.dumps({"id": r["id"], "video": r["video"], "wav": str(path),
                                "motor": "chatterbox-v3/clone"}, ensure_ascii=False) + "\n")
            done += 1
            if done % 100 == 0:
                print(json.dumps({"feitos": done}), flush=True)
            if done >= n:
                break


class Featurizer:
    def __init__(self) -> None:
        import torch
        from transformers import AutoFeatureExtractor, HubertModel

        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(SSL_MODEL)
        self.model = HubertModel.from_pretrained(SSL_MODEL).to("cuda").eval()

    def __call__(self, path: str) -> Any:
        import librosa
        import numpy as np
        from scipy import signal

        x, _ = librosa.load(path, sr=SR, mono=True)
        x = signal.sosfiltfilt(signal.butter(6, 7000, fs=SR, output="sos"), x)  # canal igual
        x = (x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * 0.05).astype(np.float32)
        x = x[: SR * 12]
        inp = self.fe(x, sampling_rate=SR, return_tensors="pt").input_values.to("cuda")
        with self.torch.no_grad():
            hs = self.model(inp, output_hidden_states=True).hidden_states
        h = self.torch.stack([hs[i][0] for i in LAYERS]).mean(0)
        return np.concatenate([h.mean(0).cpu().numpy(), h.std(0).cpu().numpy()])


def train(real_manifest: Path, synth_manifests: list[Path], out: Path) -> None:
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    real = _rows(real_manifest)
    synth = [json.loads(x) for m in synth_manifests
             for x in m.read_text(encoding="utf-8").splitlines()]
    items = [(r["wav"], r["video"], 1, "real") for r in real] + \
            [(s["wav"], s["video"], 0, s["motor"]) for s in synth]
    test_videos = split_by_video([v for _, v, _, _ in items])
    feat = Featurizer()
    X = np.stack([feat(w) for w, _, _, _ in items])
    y = np.array([lab for _, _, lab, _ in items])
    test = np.array([v in test_videos for _, v, _, _ in items])
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced"))
    clf.fit(X[~test], y[~test])
    p = clf.predict_proba(X[test])[:, 1]
    motors = np.array([m for _, _, _, m in items])[test]
    report = {"modelo_ssl": SSL_MODEL, "camadas": list(LAYERS), "n_treino": int((~test).sum()),
              "n_teste": int(test.sum()), "auc_teste": round(float(roc_auc_score(y[test], p)), 3),
              "p_real_media_teste": {m: round(float(p[motors == m].mean()), 3)
                                     for m in sorted(set(motors))}}
    out.mkdir(parents=True, exist_ok=True)
    clf.fit(X, y)  # modelo final com tudo, depois de medir no teste
    joblib.dump(clf, out / "juiz.joblib")
    (out / "juiz.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def score(model_dir: Path, wavs: list[Path], out: Path) -> None:
    import joblib

    clf = joblib.load(model_dir / "juiz.joblib")
    feat = Featurizer()
    scores = {str(w): round(float(clf.predict_proba(feat(str(w))[None])[0, 1]), 4) for w in wavs}
    out.write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pontuados": len(scores)}), flush=True)
