# Licenças e uso comercial

Consulta em 2026-10-12. Não é parecer jurídico. IDs entre colchetes apontam para `source_register.md`.

## 1. Conflito de diretrizes a resolver

- **Decisão de 2026-10-12 (`docs/decisoes.md`):** licença não comercial pode ser testada e adotada
  enquanto o projeto for pessoal; troca obrigatória antes de comercializar.
- **Missão desta pesquisa:** priorizar modelos com licença comercial, self-hosted.

**Como esta pesquisa tratou o conflito:** toda recomendação de **produção** usa só pesos com licença
comercial. Os não comerciais aparecem como **referência de qualidade** (teto) em experimento, nunca
como candidato a adotar. Isso cumpre a missão sem violar a decisão registrada. Se o fundador quiser
adotar não comercial de novo, a decisão de 2026-10-12 já cobre; a pergunta está em
`unresolved_questions.md`.

## 2. Tabela por componente candidato

| Componente | Licença dos pesos | Comercial | Obrigações e riscos | Fonte |
|---|---|---|---|---|
| Qwen3-TTS 12Hz (todas as variantes) | Apache-2.0 | sim | Aviso de licença; dados de treino não declarados | [S01] |
| Chatterbox Multilingual V3 + pt-BR | MIT | sim | Marca PerTh embutida na saída | [S04, S05] |
| VoxCPM2 | Apache-2.0 | sim | O card proíbe uso para personificação, fraude e desinformação | [S07] |
| Magpie-TTS Multilingual | NVIDIA Open Model License | sim | Sem clonagem; termos próprios da NVIDIA | [S13] |
| Qwen3.8-27B, Qwen3.6-27B | Apache-2.0 | sim | Confirmado por fontes secundárias; ler o LICENSE do repositório oficial antes de adotar | [S22, S23] |
| Gemma 4 31B / 26B A4B | Apache-2.0 | sim | A Gemma 3 e anteriores usavam termos próprios; a 4 mudou | [S21] |
| TranslateGemma | Licença Gemma | restrito | Termos de uso e política de uso proibido do Google; gated | [S24] |
| Hunyuan-MT-7B | Tencent Hunyuan Community | restrito | **Exclui UE, Reino Unido e Coreia do Sul**: impede atender clientes europeus | [S25] |
| OPUS-MT tc-big en-pt | CC-BY-4.0 | sim | Atribuição | [S26] |
| MetricX-24 | Apache-2.0 | sim | — | [S27] |
| Parakeet-TDT-0.6B-v3 | CC-BY-4.0 | sim | Atribuição | [S40] |
| Qwen3-ASR, Qwen3-ForcedAligner | Apache-2.0 | sim | — | [S43] |
| Cohere Transcribe | Apache-2.0 | sim | Confirmado só por imprensa | [S42] |
| Whisper large-v3 | MIT | sim | — | [M] |
| pyannote Community-1 | CC-BY-4.0, gated | sim | Atribuição; aceite de termos no HF; `HF_TOKEN` no build | [S45] |
| Nemotron 3 Diarization | OpenMDW 1.1 | sim | Uma fonte diz que a prévia gated é só para avaliação; conferir o artefato público | [S47] |
| Streaming Sortformer v2 / v2.1 | CC-BY-4.0 / NVIDIA Open Model License | sim | As duas versões têm termos diferentes | [S47] |
| Bandit v2 (pesos) | CC BY-SA 4.0 | restrito | Atribuição; share-alike sobre pesos adaptados que forem distribuídos. Usar os pesos num serviço não é distribuir os pesos; o áudio separado não é obra derivada dos pesos [interpretação, não parecer] | [S33] |
| Mel-Band RoFormer vocals (Kim) | MIT pela tag; dados de treino não declarados | sim (pela tag) | Uma página de terceiro diz CC-BY-NC-SA; a tag oficial diz MIT. Risco de procedência | [S38] |
| SAM Audio | SAM License | restrito | Royalty-free, sem exclusão comercial expressa; usos proibidos (militar, armas etc.), controle de exportação, atribuição em publicações | [S39] |
| emotion2vec_plus_large | "model-license" própria | ? | **Ler antes de adotar** (pendência que a T0.2 cuidaria e que foi removida do TASKS.md) | [S50] |
| Qwen3-Omni-30B-A3B | Apache-2.0 | sim | — | [S51] |
| AudioSeal | MIT (código e pesos) | sim | — | [S63] |
| Signalsmith Stretch | MIT | sim | — | [S61] |
| Rubber Band | GPL-2.0+ ou comercial pago | restrito | GPL é acionada ao distribuir o binário; SaaS sem distribuição não aciona, mas entregar o pipeline a terceiros aciona [interpretação] | [S62] |
| pyVideoTrans | GPL-3.0 | restrito | Só referência | [S58] |
| Seed-VC | GPL-3.0 relatada | restrito | Só referência | [S20] |
| LatentSync 1.6 / MuseTalk | Apache-2.0 / MIT | sim | Lip-sync está fora do escopo | [S66] |

### Não comerciais (fora, inclusive em experimento — decisão de 2026-10-17)

| Componente | Licença | Fonte |
|---|---|---|
| Fish Audio S2 Pro | Fish Audio Research License | [S10] |
| Voxtral TTS | CC BY-NC 4.0 | [S11] |
| Breeze TTS 2 | Research and Non-Commercial (BreezeBlue / RESONIA) | [S15] |
| Higgs Audio v3 | Research and Non-Commercial | [S16] |
| OmniVoice | CC-BY-NC (por treinar no Emilia) | [S08] |
| IndexTTS2/2.5, F5-TTS (pesos), XTTS-v2 | Não comerciais (CLAUDE.md) | I01 |
| AuK | Pesos MIT, mas depende do encoder Qwen2.5-Omni-3B, Qwen Research License (não comercial) | [S18] |
| DiariZen | CC-BY-NC | [S49] |
| CrisperWhisper (pesos) | Não comercial | [S44] |
| CometKiwi | Não comercial [M] | — |
| MMS (alinhamento) | CC-BY-NC [M] | — |
| Wav2Lip | Proíbe uso comercial | [S66] |

## 3. Riscos que não aparecem no rótulo da licença

1. **Contaminação por dado de treino.** O Emilia original é CC-BY-NC; o Emilia-YODAS é CC-BY-4.0
   [S09]. O OmniVoice foi relicenciado para CC-BY-NC depois que a comunidade apontou o uso do Emilia
   [S08]. Para TTS com rótulo Apache ou MIT e dados não declarados (Qwen3-TTS, VoxCPM2, Chatterbox),
   o risco não é zero, mas o rótulo é o que a empresa autora assume. **Para o nosso LoRA (T3.3):**
   usar só dados de licença comercial verificada, como Common Voice pt (CC0 [M]) e MLS Portuguese
   (CC-BY-4.0 [M]), mais o áudio das vozes da biblioteca, e registrar a origem de cada hora.
2. **Restrição de uso da saída.** VoxCPM2 proíbe personificação e fraude [S07]; SAM proíbe certos usos
   finais [S39]. Dublagem com voz da biblioteca não conflita; clonagem do criador sem consentimento
   conflitaria.
3. **Modelos gated.** pyannote e Fish S2 Pro exigem aceite de termos no Hugging Face. As imagens do
   RunPod precisam do `HF_TOKEN` no build e de pesos pré-baixados.
4. **Atribuição CC-BY.** Parakeet, pyannote, Sortformer v2, OPUS-MT e Bandit v2 exigem crédito. Um
   arquivo `NOTICE` com modelo, autor, licença e URL resolve, e encaixa no registro de licença da
   invariante 8.
5. **Revisão de pesos.** Fixar a revisão (hash do commit no HF) de todo peso, porque licença e código
   podem mudar entre versões, como aconteceu com OmniVoice e Sortformer v2 → v2.1.

## 4. Consentimento de voz, privacidade e rotulagem

- **Vozes da biblioteca:** desenhadas por modelo (Qwen3-TTS VoiceDesign ou VoxCPM2) não têm pessoa
  real por trás; registrar modelo, versão e prompt (CLAUDE.md). Vozes gravadas exigem contrato.
- **Clonagem do criador:** fora do escopo; se entrar, exige consentimento registrado do dono da voz.
- **LGPD:** voz pode ser dado sensível (art. 5º, II). Faltam política de retenção e rota de exclusão
  para mídia no R2 e no volume do RunPod.
- **EU AI Act, art. 50:** marca d'água em todo áudio gerado e rótulo de IA no export (CLAUDE.md). A
  robustez da marca à recompressão é o ponto técnico aberto (E8).
- **Políticas das plataformas:** YouTube, Instagram e TikTok têm regras próprias de divulgação de
  conteúdo sintético. **Não foram pesquisadas nesta sessão**; ficam em `unresolved_questions.md`.
- **Autorização do criador:** a declaração por upload (CLAUDE.md) cobre direito sobre o conteúdo; não
  cobre a voz, que neste desenho não é clonada.

## 5. APIs comerciais

Pela decisão de 2026-10-10 e pela missão, nenhuma API de inferência de terceiros entra no caminho
crítico. Usar uma API comercial uma vez, sobre Shorts públicos do conjunto de dev, como **teto de
referência**, é pesquisa e não produção; mesmo assim é decisão do fundador, porque envia conteúdo de
terceiros a outro serviço.
