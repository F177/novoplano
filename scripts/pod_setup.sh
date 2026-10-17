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
#
# Versões: na primeira montagem cada venv grava `scripts/pod_locks/<venv>.txt`
# (`uv pip freeze`). Com o lock presente, o venv é instalado exatamente dele. Commite os
# locks depois da primeira montagem que passar no smoke.
#
# Tempo de setup e versões medidos: ainda não (preencher depois da primeira execução).
set -euo pipefail

cd "$(dirname "$0")/.."
VENVS=/root/venvs
LOCKS=scripts/pod_locks
PY=3.12
CU128=https://download.pytorch.org/whl/cu128
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
mkdir -p "$VENVS" "$LOCKS" "$HF_HOME" /root/setup_logs

command -v uv >/dev/null || pip install -q uv

install_venv() {  # nome, depois os pacotes de topo (usados só sem lock)
  local name=$1; shift
  local py="$VENVS/$name/bin/python"
  local lock="$LOCKS/$name.txt"
  local t0=$SECONDS
  rm -rf "${VENVS:?}/$name"
  uv venv -q --python "$PY" "$VENVS/$name"
  if [[ -f $lock ]]; then
    uv pip install -q --python "$py" --extra-index-url "$CU128" \
      --index-strategy unsafe-best-match -r "$lock"
  else
    uv pip install -q --python "$py" --extra-index-url "$CU128" \
      --index-strategy unsafe-best-match "$@"
    uv pip freeze --python "$py" > "$lock"
  fi
  echo "$name: $((SECONDS - t0)) s, $(wc -l < "$lock") pacotes"
}

setup_asr() {
  install_venv asr torch==2.8.0 torchaudio==2.8.0 whisperx==3.8.6 faster-whisper==1.2.1 \
    pyannote.audio==4.0.7 soundfile
}
setup_llm() { install_venv llm vllm==0.31.0; }
setup_tts() { install_venv tts torch==2.9.1 torchaudio==2.9.1 qwen-tts==0.1.1 soundfile; }
setup_tts_chatterbox() { install_venv tts-chatterbox chatterbox-tts==0.1.7 soundfile; }
setup_tts_voxcpm() {
  install_venv tts-voxcpm torch==2.9.1 torchaudio==2.9.1 voxcpm==2.0.3 soundfile
}

groups=(asr llm tts)
[[ ${1:-} == --bakeoff ]] && groups+=(tts-chatterbox tts-voxcpm)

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

# Smoke: o TTS gera uma frase pt-BR, o ASR transcreve essa frase, o vLLM responde um prompt.
export LD_LIBRARY_PATH="$VENVS/asr/lib/python$PY/site-packages/nvidia/cudnn/lib:$VENVS/asr/lib/python$PY/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
"$VENVS/tts/bin/python" -m workers smoke tts --out /root/smoke_tts.wav
"$VENVS/asr/bin/python" -m workers smoke asr --audio /root/smoke_tts.wav
"$VENVS/llm/bin/python" -m workers smoke llm
if [[ ${1:-} == --bakeoff ]]; then
  "$VENVS/tts-chatterbox/bin/python" -m workers smoke tts-chatterbox --out /root/smoke_cb.wav
  "$VENVS/tts-voxcpm/bin/python" -m workers smoke tts-voxcpm --out /root/smoke_vx.wav
fi
echo SMOKE_OK
