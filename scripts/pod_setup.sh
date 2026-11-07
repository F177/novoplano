#!/usr/bin/env bash
# Monta os venvs de GPU num Pod novo (A40 ou L40S, sem MIG). Roda NO Pod, na raiz do
# repo enviado por `pod_runner` (T0.5).
#
#   bash scripts/pod_setup.sh               # asr, llm, tts + smoke de cada um
#   bash scripts/pod_setup.sh --bakeoff     # também tts-chatterbox e tts-voxcpm (T1.5)
#
# Um venv por grupo porque as dependências se excluem (PyPI em 2026-10-17):
#   qwen-tts 0.1.1 fixa transformers==4.57.3; vllm 0.31.0 fixa torch==2.13.0 e
#   transformers>=5.10.4; chatterbox-tts 0.1.7 fixa torch==2.6.0 e transformers==5.2.0;
#   whisperx 3.8.6 fixa torch~=2.8.0 e torchcodec<0.8.
# PyAV: faster-whisper 1.2.1 chama av.open(metadata_errors=...), que o av 19 removeu;
#   o 16.1.0 aceita (testado no Pod em 2026-10-18).
#
# Versões: na primeira montagem cada venv grava `scripts/pod_locks/<venv>.txt`
# (`uv pip freeze`). Com o lock presente, o venv é instalado exatamente dele. Commite os
# locks depois da primeira montagem que passar no smoke.
#
# Medido em 2026-10-18, Pod A40 RunPod (driver 570.211.01, Python 3.12.3), do zero, com --bakeoff:
#   venvs em paralelo 49 s; total com download de pesos e os 5 smokes 6 min 18 s (a primeira
#   compilação de kernels do vLLM leva ~2 min). Versões exatas em scripts/pod_locks/.
set -euo pipefail

cd "$(dirname "$0")/.."
VENVS=/root/venvs
LOCKS=scripts/pod_locks
PY=3.12
CU128=https://download.pytorch.org/whl/cu128
CU129=https://download.pytorch.org/whl/cu129
# vLLM no PyPI é CUDA 13 (driver >= 580); o wheel cu129 da release roda no driver 570 (A40 RunPod).
VLLM_CU129=https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
mkdir -p "$VENVS" "$LOCKS" "$HF_HOME" /root/setup_logs

command -v uv >/dev/null || pip install -q uv
# qwen-tts avisa "SoX could not be found" sem o binário do sistema.
# ffmpeg: remux da dublagem (fatia T1.2b, depois render T2.9).
for bin in sox ffmpeg espeak-ng rubberband-cli; do
  command -v "$bin" >/dev/null || { apt-get update -qq && apt-get install -y -qq "$bin" >/dev/null; }
done

install_venv() {  # nome, depois os pacotes de topo (usados só sem lock)
  local name=$1; shift
  local py="$VENVS/$name/bin/python"
  local lock="$LOCKS/$name.txt"
  local index=${EXTRA_INDEX:-$CU128}
  local t0=$SECONDS
  rm -rf "${VENVS:?}/$name"
  uv venv -q --python "$PY" "$VENVS/$name"
  if [[ -f $lock ]]; then
    uv pip install -q --python "$py" --extra-index-url "$index" \
      --index-strategy unsafe-best-match -r "$lock"
  else
    uv pip install -q --python "$py" --extra-index-url "$index" \
      --index-strategy unsafe-best-match "$@"
    uv pip freeze --python "$py" > "$lock"
  fi
  echo "$name: $((SECONDS - t0)) s, $(wc -l < "$lock") pacotes"
}

setup_asr() {
  install_venv asr torch==2.8.0 torchaudio==2.8.0 whisperx==3.8.6 faster-whisper==1.2.1 \
    av==16.1.0 pyannote.audio==4.0.7 demucs==4.1.0 soundfile
}
setup_llm() {
  EXTRA_INDEX=$CU129 install_venv llm "vllm @ $VLLM_CU129" torch==2.13.0+cu129 \
    torchaudio==2.11.0+cu129 torchvision==0.28.0+cu129 torchcodec==0.16.0+cu129
}
setup_tts() {
  install_venv tts torch==2.9.1 torchaudio==2.9.1 qwen-tts==0.1.1 audioseal==0.2.0 soundfile
}
# resemble-perth (marca PerTh do Chatterbox) importa pkg_resources, que vem do setuptools.
setup_tts_chatterbox() {
  install_venv tts-chatterbox chatterbox-tts==0.1.7 "setuptools<81" soundfile
}
setup_tts_voxcpm() {
  install_venv tts-voxcpm torch==2.9.1 torchaudio==2.9.1 voxcpm==2.0.3 soundfile
}

# Benchmark de timbre (2026-11-06): KittenTTS 2 (Stellon Community License, grátis abaixo de
# US$ 1 mi) e Kokoro 82M (Apache-2.0); o Kokoro usa espeak-ng para o português.
setup_tts_kitten() {
  install_venv tts-kitten torch==2.9.1 torchaudio==2.9.1 kittenml==0.9.7 audioseal==0.2.0 \
    soundfile
}
setup_tts_kokoro() {
  install_venv tts-kokoro torch==2.9.1 kokoro==0.9.4 "misaki[en]==0.9.4" soundfile
}

groups=(asr llm tts)
[[ ${1:-} == --bakeoff ]] && groups+=(tts-chatterbox tts-voxcpm tts-kitten tts-kokoro)

t0=$SECONDS
pids=()
for g in "${groups[@]}"; do
  "setup_${g//-/_}" > "/root/setup_logs/$g.log" 2>&1 &
  pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then tail -n 1 "/root/setup_logs/${groups[$i]}.log"
  else echo "FALHOU: ${groups[$i]} (ver /root/setup_logs/${groups[$i]}.log)"; failed=1; fi
done
echo "setup total: $((SECONDS - t0)) s"
(( failed == 0 )) || exit 1

# Roda `python -m workers` no venv, com o bin/ dele no PATH (o vLLM chama o `ninja` do venv
# para compilar kernels na primeira execução).
in_venv() { local v=$1; shift; PATH="$VENVS/$v/bin:$PATH" "$VENVS/$v/bin/python" -m workers "$@"; }

# Smoke: o TTS gera uma frase pt-BR, o ASR transcreve essa frase, o vLLM responde um prompt.
export LD_LIBRARY_PATH="$VENVS/asr/lib/python$PY/site-packages/nvidia/cudnn/lib:$VENVS/asr/lib/python$PY/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
in_venv tts smoke tts --out /root/smoke_tts.wav
in_venv asr smoke asr --audio /root/smoke_tts.wav
in_venv llm smoke llm
if [[ ${1:-} == --bakeoff ]]; then
  in_venv tts-chatterbox smoke tts-chatterbox --out /root/smoke_cb.wav
  in_venv tts-voxcpm smoke tts-voxcpm --out /root/smoke_vx.wav
fi
echo SMOKE_OK
