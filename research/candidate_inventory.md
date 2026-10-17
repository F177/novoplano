# Inventário de candidatos

Consulta em 2026-10-12. IDs entre colchetes apontam para `source_register.md`.

**Coluna "Comercial":** `sim` = licença dos pesos permite uso comercial; `não` = pesquisa ou não
comercial; `restrito` = permite com condição relevante (território, share-alike, termos próprios);
`?` = não verificado nesta sessão.

**Coluna "Verif.":** `P` = conferido em fonte primária; `S` = só fonte secundária; `M` = memória do
autor, não conferido.

**Filtro aplicado:** candidato só entra na shortlist de produção se tiver pesos baixáveis, rodar numa
GPU de 48 GB, e tiver licença comercial ou caminho claro para ela. Os demais ficam como referência de
qualidade ou ficam de fora, com o motivo anotado.

---

## A. Separação de fontes (diálogo × M&E)

O ponto central: **separar "vocal" não é separar diálogo.** Modelos de vocal (Demucs, RoFormer vocals)
foram treinados em música: puxam canto e coro para o stem de voz e tratam riso e grito de forma
imprevisível. Modelos de separação cinematográfica (CASS) separam **fala, música e efeitos**, que é
exatamente diálogo × M&E [S33, S34, S36].

| Candidato | Versão | Pesos e licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|---|
| **Bandit v2** (CASS) | checkpoints `eng`, `multi` etc. | Código Apache-2.0; pesos CC BY-SA 4.0 no Zenodo [S33] | restrito (share-alike nos pesos) | 3 stems fala/música/efeitos; treinado no DnR v3, com fala de 30+ línguas; checkpoint de 447 MB | P |
| **Mel-Band RoFormer vocals** (Kimberley Jensen) | `MelBandRoformer.ckpt` | Tag MIT no HF; README vazio, dados de treino não declarados [S38] | sim (pela tag) | Candidato atual do CLAUDE.md. Forte em vocal de música; não separa fala de canto | P (licença), ? (dados) |
| **htdemucs** (Demucs v4) | `htdemucs` | MIT [M] | sim | Linha de base do repo anterior; deixa inglês no fundo [I02] | M |
| **SAM Audio** (Meta) | small/base/large, variantes `-tv` | SAM License: royalty-free, sem exclusão comercial expressa, com usos proibidos e cláusulas de export [S39] | restrito | Separação por prompt de texto ("man speaking") ou por clique no vídeo; nota subjetiva de fala 3,99–4,25 (escala não declarada); pior em vozes parecidas | P |
| **AV-CASS** | CVPR 2026 | Pesos não confirmados [S35] | ? | Usa o vídeo; MOS 4,13 em clipes reais contra 3,78 do BandIt e 2,55 do MRX | P (artigo) |
| **MRX** | linha de base do DnR | ? | ? | Abaixo do BandIt em [S35] | P |
| **AuK** (Tencent) | 1,5B, AuK-Flash | Pesos MIT, mas exige o encoder Qwen2.5-Omni-3B (Qwen Research License, não comercial) [S18] | não, na prática | Geração, edição, realce e separação por instrução | P |
| Realce e dereverberação (DeepFilterNet3, ClearerVoice MossFormer2, Resemble Enhance) | — | Licenças relatadas como permissivas [M] | ? | Úteis para limpar o stem de diálogo antes do ASR e para extrair referências | M |

**Riscos medidos na literatura:** dado sintético (DnR) não tem o ducking de uma mixagem real, o que
derruba modelos CASS em conteúdo real [S37]; riso e grito tendem a ir para "efeitos" [S36], o que é
bom para o nosso caso (não-verbal original fica no M&E e não é dublado), mas precisa ser checado.

### Shortlist — separação

- **Melhor qualidade demonstrada:** nenhuma comparação pública entre CASS e RoFormer vocals em
  conteúdo de Shorts. AV-CASS tem o melhor resultado publicado em clipe real [S35], sem pesos confirmados.
- **Melhor escolha prática (hipótese):** **Bandit v2 `multi`** para diálogo × M&E, com RoFormer vocals
  como desafiante. Justificativa: separa a categoria certa e mantém efeitos; licença comercial com
  share-alike nos pesos.
- **Experimental mais promissor:** SAM Audio com prompt de fala; AV-CASS se os pesos saírem.
- **Fallback:** htdemucs (comportamento conhecido).
- **Experimento que decide:** T2.1 ampliada (ver `benchmark_plan.md`, E5).

---

## B. ASR, tempo por palavra, alinhamento e VAD

O que o produto precisa do ASR: palavras certas **com interjeições e hesitações** (o "Um," inicial é
fala), pontuação para fechar frases, e tempo por palavra preciso para janelas e diarização.

| Candidato | Versão | Pesos e licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|---|
| **Parakeet-TDT-0.6B-v3** | v3 | CC-BY-4.0 [S40] | sim | 25 línguas; pontuação; timestamps por palavra, caractere e segmento; WER médio 6,34%; com ruído SNR 0, 11,66%; "não recomendado para frases incompletas" | P |
| **Cohere Transcribe** | 03-2026, 2B | Apache-2.0 [S42] | sim | WER médio 5,42% no Open ASR Leaderboard; 14 línguas; suporte a timestamp não confirmado | S |
| **Qwen3-ASR-1.7B** + **Qwen3-ForcedAligner-0.6B** | 2026-01 | Apache-2.0 [S43] | sim | Alinhador em 11 línguas, **inclusive português**; erro médio de timestamp 42,9 ms contra 133,2 ms do WhisperX e 129,8 ms do NeMo Forced Aligner (autorrelato); até 5 min | P |
| **Whisper large-v3 / WhisperX** | 3.8.x | MIT (Whisper) [M]; WhisperX BSD [M] | sim | Linha de base; `condition_on_previous_text=False` obrigatório (achado herdado); WhisperX 3.8.6 renomeou `token` | M |
| **Canary-Qwen-2.5B** | — | ? | ? | WER médio 5,63% (só inglês) [S41] | P (WER) |
| **Granite Speech 4.1 2B** | — | Apache-2.0 relatado | sim? | WER médio 5,33% num agregador | S |
| **CrisperWhisper 2.0** | — | Código MIT; pesos não comerciais [S44] | não | Transcrição literal com hesitações e timestamps melhores | P |
| VAD: Silero VAD | v5 | MIT [M] | sim | Usado para detectar palavra dentro de silêncio (alucinação) | M |
| MMS forced alignment (torchaudio) | — | CC-BY-NC [M] | não | Fora | M |

### Shortlist — ASR e alinhamento

- **Melhor qualidade demonstrada (texto):** Cohere Transcribe e Canary-Qwen lideram em WER inglês
  [S41, S42], mas o benchmark é de fala longa e limpa, não de Short com música.
- **Melhor escolha prática:** **Parakeet-TDT-0.6B-v3** (candidato atual) como ASR principal **mais
  Qwen3-ForcedAligner-0.6B** para refinar os tempos por palavra. O alinhador também serve para alinhar
  o **áudio dublado** contra o roteiro pt-BR (QA de timing e corte), já que suporta português.
- **Experimental mais promissor:** Cohere Transcribe + Qwen3-ForcedAligner como desafiante de texto.
- **Fallback / segunda opinião:** WhisperX large-v3 (já previsto na T2.2).

---

## C. Diarização e identidade de locutor

| Candidato | Versão | Pesos e licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|---|
| **pyannote Community-1** | 2025-09 | CC-BY-4.0, gated [S45] | sim | Melhor que 3.1 na maioria dos conjuntos (DIHARD3 21,4 → 20,2); empata no VoxConverse | P |
| **Nemotron 3 Diarization** (NVIDIA) | 2026-09-23 | OpenMDW 1.1 [S47] | sim | Até 8 locutores, ~100M, streaming; DIHARD III 12,73% offline (card, via cobertura). Uma fonte diz que a prévia gated é "evaluation-only" | S |
| **Streaming Sortformer 4spk v2 / v2.1** | v2, v2.1 | v2 CC-BY-4.0; v2.1 NVIDIA Open Model License [S47] | sim | Máx. 4 locutores; treinado sobretudo em inglês; DER 11,1% × 24,4% do pyannote 3.1 em conversa simulada [S48] | S/P |
| **DiariZen** | — | CC-BY-NC [S49] | não | Melhor aberto em [S46]; fica como referência | S |
| pyannote precision-2 | API | Comercial hospedado | — | Melhor no benchmark do próprio pyannote; só referência | P |
| Embeddings: ECAPA-TDNN (SpeechBrain) | — | Apache-2.0 [M] | sim | Casting, consistência de voz, crítico | M |

### Shortlist — diarização

- **Melhor qualidade demonstrada (aberto):** DiariZen e Sortformer v2 [S46]; DiariZen é não comercial.
- **Melhor escolha prática:** **pyannote Community-1** (candidato atual) com **Nemotron 3
  Diarization** como desafiante direto na T2.2.
- **Experimental:** diarização audiovisual com detecção de locutor ativo (§I).
- **Fallback:** Sortformer v2 (CC-BY-4.0), limitado a 4 locutores, o que cobre quase todo Short.
- **Lacuna de evidência:** nenhum benchmark mede clipes de 10–60 s com trocas rápidas. A T2.2 precisa
  de verdade de solo própria: turnos anotados à mão em ~10 Shorts de dev.

---

## D. Roteiro e tradução

O roteiro é tarefa de LLM: o Short inteiro num contexto, três variantes por fala, notas de entrega,
nomes preservados, palavrão mantido, pt-BR falado. Restrição de hardware: uma GPU de 48 GB, sem
multi-GPU (CLAUDE.md).

| Candidato | Versão | Pesos e licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|---|
| **Qwen3.8-27B** | ~2026-08-14 | Apache-2.0 [S23] | sim | Denso, 262K de contexto; ~55,6 GB em BF16 (não cabe em 48 GB sem quantizar); variante FP8 oficial | S |
| **Qwen3.6-27B** | 2026-04 | Apache-2.0 [S22] | sim | Denso 27,78B; multimodal | S |
| **Gemma 4 31B** | 2026-04 | Apache-2.0 [S21] | sim | Denso 30,7B; 256K; texto e imagem; "35+ línguas prontas, 140+ no pré-treino" | P |
| Gemma 4 26B A4B | 2026-04 | Apache-2.0 [S21] | sim | MoE com 3,8B ativos: bem mais rápido; qualidade a medir | P |
| **TranslateGemma 27B / 12B** | 2026-01 | Licença Gemma (termos próprios) [S24] | restrito | Especializado em MT; MetricX WMT24++ 3,09 (27B) contra 4,04 do Gemma 3 27B; não foi feito para JSON com variantes e notas | P |
| Hunyuan-MT-7B | 2025-09 | Tencent Hunyuan Community, **exclui UE, Reino Unido e Coreia** [S25] | restrito | Venceu WMT25 em vários pares; território bloqueia clientes europeus | S |
| OPUS-MT tc-big en-pt | — | CC-BY-4.0 [S26] | sim | Linha de base da T1.3; BLEU 50,4 no flores101 | P |
| Qwen2.5-7B | — | Apache-2.0 | sim | Perdeu do OPUS-MT e vazou CJK [I02]: modelo pequeno demais | I |
| GPT-OSS-20B / 120B | — | Apache-2.0 [M] | sim | O 120B não cabe em 48 GB; o 20B cabe; melhor correlação com especialistas como juiz em [S30] | M/P |

**Avaliação automática de tradução (só triagem):** MetricX-24 hybrid em modo QE, Apache-2.0 [S27];
CometKiwi é não comercial [M]; LaBSE para similaridade de sentido, Apache-2.0 [M]. Em legendagem, o
EAMT 2026 mostrou que métrica de n-grama não correlaciona com especialista e que juízes neurais e por
LLM correlacionam [S30].

**Técnica de tamanho:** a tradução guiada por duração, que prevê o número de fonemas a partir da
duração da fala original e ajusta o texto iterativamente, melhorou a sobreposição de fala em até 24%
em en-es e en-ko [S28]. É o mesmo princípio das três variantes por sílaba do plano atual. Estudos de
dublagem também apontam que naturalidade e tradução pesam mais que isometria estrita [S32].

### Shortlist — roteiro

- **Melhor qualidade demonstrada:** nenhuma avaliação pública en→pt-BR falado para esses modelos.
  Para MT geral, TranslateGemma 27B tem o melhor número publicado entre os abertos que cabem [S24].
- **Melhor escolha prática:** decidir entre **Qwen3.8-27B (FP8)** e **Gemma 4 31B (8 bits)** na
  T1.2/T1.3, como o plano já prevê. Os dois existem, são Apache-2.0 e cabem em 48 GB quantizados.
- **Experimental:** TranslateGemma 27B gerando a variante "normal" e o LLM geral gerando "curta" e
  "solta" e as notas; e Gemma 4 26B A4B pelo custo.
- **Fallback:** OPUS-MT (determinístico), com o LLM só para encurtar quando o OPUS não cabe. Atenção:
  esse caminho piorou com o Qwen 7B [I02]; com um modelo de 27–31B é outra pergunta.

---

## E. Percepção: emoção, entrega e não-verbais

| Candidato | Versão | Pesos e licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|---|
| **emotion2vec_plus_large** | — | "model-license", licença própria não lida [S50] | ? | 9 classes (raiva, nojo, medo, alegria, neutro, outro, tristeza, surpresa, desconhecido); ~300M | P (classes) |
| **Qwen3-Omni-30B-A3B-Captioner** | 2025-09 | Apache-2.0 [S51] | sim | Legenda de áudio detalhada e com pouca alucinação; MoE com 3B ativos; uso para emoção não documentado | S |
| Qwen3-Omni-30B-A3B-Instruct | 2025-09 | Apache-2.0 [S51] | sim | Pode responder perguntas sobre tom, sarcasmo e riso numa fala; hipótese a medir | S |
| CED (tagger AudioSet, 527 classes) | — | Apache-2.0 [S53] | sim | Classes Laughter, Screaming, Crying, Whispering, Shout, Sigh | S |
| WESR | 2026 | ? | ? | Eventos vocais por palavra; F1 de choro 72,5 e riso 46,6 [S52] | P |

### Shortlist — percepção

- **Prática:** emotion2vec para classe e intensidade (depois de ler a licença) + tagger AudioSet para
  não-verbais.
- **Experimental mais promissor:** Qwen3-Omni-30B-A3B (Captioner ou Instruct) escrevendo a **nota de
  entrega** por fala ("irônico", "rindo", "gritando com raiva"), que o LLM de roteiro e o casting de
  estilo consomem. Cabe em 48 GB com quantização de 8 bits [hipótese]. Risco: usar o mesmo modelo para
  escolher o estilo e para medir emoção torna a medida otimista.
- **Fallback:** pontuação e intensidade de energia, como no plano.

---

## F. Síntese de fala (TTS) e conversão de voz

**Achado principal:** **nenhum TTS aberto com licença comercial e português tem controle explícito de
duração.** Qwen3-TTS, Chatterbox V3 e VoxCPM2 controlam ritmo só indiretamente (instrução de estilo,
`exaggeration`/`cfg_weight`, texto de estilo) [S01, S04, S07]. O único com controle de duração por
tokens bem documentado, o IndexTTS2/2.5, não fala português [S12]. A isocronia continua dependendo do
tamanho do roteiro, de candidatos e de ±12% de stretch, exatamente como o plano prevê.

**Achado secundário:** os abertos mais bem votados no ranking cego público em inglês são todos não
comerciais (Breeze TTS 2, Fish Audio S2 Pro, Voxtral TTS) ou sem clonagem (Magpie, Kokoro) [S14].

| Candidato | Versão | Pesos e licença | Comercial | pt-BR | Fatos-chave | Verif. |
|---|---|---|---|---|---|---|
| **Qwen3-TTS 12Hz 1.7B** (Base, VoiceDesign, CustomVoice) | 2026-01 | Apache-2.0 [S01] | sim | Português; docs listam pt-BR e pt-PT [S03] | WER pt 1,526 e SIM pt 0,817 (autorrelato); Base clona com 3 s **sem controle por instrução**; VoiceDesign tem instrução (ritmo, emoção) mas cria voz por descrição; streaming de 97 ms; vLLM-Omni só offline. No Speech Arena (inglês), "Qwen3 TTS" tem Elo 932, posição 86 de 96, variante não identificada [S14] | P |
| **Chatterbox Multilingual V3** + pacote **pt-BR** | 2026-06 | MIT [S05] | sim | Fine-tune pt-BR dedicado | 0,5B; marca PerTh embutida em toda saída [S06]; `exaggeration` e `cfg_weight` mudam ritmo e intensidade [S04]; base Chatterbox com Elo 1027 no arena [S14]; sem número de avaliação do pacote pt-BR | P |
| **VoxCPM2** | 2026-04 | Apache-2.0 [S07] | sim | Português entre 30 línguas, sem tag de língua | 2B; **saída 48 kHz**; voice design por descrição, clonagem com estilo, clonagem com transcrição; LoRA com 5–10 min de áudio; RTF ~0,13 com Nano-vLLM numa RTX 4090; ~8 GB. **Não está no plano atual** | P |
| Magpie-TTS Multilingual | 364M, 2026-08 | NVIDIA Open Model License [S13] | sim | pt-BR adicionado | **Sem clonagem**: 5 vozes fixas. Elo 1063 [S14]. Serve de referência de qualidade comercial, não para elenco próprio | S |
| Kokoro 82M | v1.0 | Apache-2.0 [M] | sim | Vozes pt-BR [M] | Sem clonagem; Elo 1063 [S14] | M |
| Step-Audio-EditX | 3B | Apache-2.0 [S17] | sim | Não | Edição de emoção e paralinguagem; zh/en/ja/ko | P |
| CosyVoice 3 | 0,5B | Apache-2.0 [S19] | sim | Não listado | 9 línguas sem português (fonte fraca) | S |
| MOSS-TTS v1.5 | 8B | Apache-2.0 | sim | Tende a pt-PT | Descartado [I03] | I |
| **Fish Audio S2 Pro** | — | Fish Audio Research License [S10] | não | 80+ línguas | Melhor aberto clássico no arena (Elo 1116) [S14]; gated | S |
| **Voxtral TTS** (Mistral) | 4B, 2026-03 | CC BY-NC 4.0 [S11] | não | Português entre 9 | Elo 1088 [S14] | S |
| Breeze TTS 2 | 2026-08 | Licença de pesquisa e não comercial [S15] | não | Card marca só en/zh | Melhor aberto no arena (Elo 1223) | S |
| Higgs Audio v3 | 4B, 2026-06 | Pesquisa e não comercial [S16] | não | ~100 línguas | — | S |
| OmniVoice | 0,6B | CC-BY-NC (Emilia) [S08] | não | 600+ línguas | RTF 0,025; tags não-verbais | P |
| IndexTTS2 / 2.5 | — | Não comercial (CLAUDE.md) | não | **Não** | Controle de duração por tokens [S12] | P |
| F5-TTS, XTTS-v2 | — | Pesos não comerciais (CLAUDE.md) | não | Fine-tunes pt-BR da comunidade [M] | — | M |
| AuK | 1,5B | MIT + encoder não comercial [S18] | não | ? | — | P |
| Conversão de voz: Seed-VC | v2 | GPL-3.0 relatada [S20] | restrito | Independe de língua | Possível uniformizador de timbre do elenco; não é prioridade | S |

### Shortlist — síntese

- **Melhor qualidade demonstrada:** não há avaliação pública de pt-BR para nenhum. No arena em inglês,
  os melhores abertos são não comerciais (Breeze TTS 2, Fish S2 Pro, Voxtral) [S14].
- **Melhor escolha prática:** decidir na T1.5, agora com **três** candidatos comerciais:
  **Qwen3-TTS 1.7B Base**, **Chatterbox Multilingual V3 pt-BR** e **VoxCPM2**.
  - Qwen3-TTS: maior ecossistema, WER e SIM autorrelatados bons em português; sinal fraco de
    naturalidade baixa no arena inglês; a variante que clona (Base) não aceita instrução.
  - Chatterbox V3 pt-BR: único com fine-tune pt-BR dedicado; marca d'água já embutida; menor (0,5B).
  - VoxCPM2: saída em 48 kHz (bom para a mixagem), voice design e clonagem no mesmo modelo, LoRA
    barato. Novo no plano.
- **Experimental mais promissor:** LoRA por voz da biblioteca (T3.3) no vencedor. No Qwen3-TTS, um
  fine-tune do Base nas vozes do elenco pode dar vozes próprias **com** controle por instrução, como o
  CustomVoice [hipótese a verificar no repositório do Qwen3-TTS].
- **Fallback:** o segundo colocado do bake-off.
- **Referência de teto não comercial:** descartada pela decisão de 2026-10-17.

---

## G. Timing, alinhamento e sincronia

| Candidato | Licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|
| **Rubber Band** | GPL-2.0+ ou licença comercial paga [S62] | restrito | Preservação de formante; referência de qualidade; previsto na T2.7 | P |
| **Signalsmith Stretch** | MIT [S61] | sim | Correção de formante (menos precisa que PSOLA); melhor entre 0,75× e 1,5×; binding Python de terceiro | P |
| WSOLA (`audiotsm`) | MIT [M] | sim | Simples; artefatos em fala com pitch variável | M |
| Phase vocoder (librosa) | ISC | sim | Descartado: audível [I02] | I |
| Qwen3-ForcedAligner-0.6B | Apache-2.0 [S43] | sim | Alinha o áudio dublado ao roteiro pt-BR: mede pausas, corte e onde cada palavra cai | P |
| Tradução guiada por duração | Método [S28] | — | Ajusta o texto ao tempo; base das variantes curta/normal/solta | P |
| **Lip-sync** (fora do escopo): LatentSync 1.6, MuseTalk | Apache-2.0 / MIT [S66] | sim | ~18 GB e ~4 GB de VRAM; Wav2Lip proíbe uso comercial | S |
| Detecção de locutor ativo: Light-ASD, TalkNet | Não lidas [S67] | ? | Light-ASD: 1M de parâmetros, 94,1% de mAP no AVA | P (artigo) |

**Shortlist — timing:** solver próprio (`timing.py`, já planejado) + **Signalsmith Stretch** contra
Rubber Band num teste cego de ±12% (E7). Se o Rubber Band vencer, a licença GPL não é problema num
SaaS que não distribui o binário, mas impede entregar o pipeline a terceiros sem licença comercial.

---

## H. Mixagem, master e marca d'água

| Candidato | Licença | Comercial | Fatos-chave | Verif. |
|---|---|---|---|---|
| pyloudnorm | MIT [M] | sim | BS.1770; já usado | M |
| ffmpeg `loudnorm`, `sidechaincompress` | LGPL/GPL conforme build [M] | sim | Ducking e normalização prontos | M |
| Re-reverberação por RT60 + RIR sintética | Método [S68] | — | Usado em dublagem automática: estima o tempo de reverberação e gera RIR sintética | P |
| Gencho, AV-RIR | Pesquisa [S69] | ? | Estimam RIR a partir de fala reverberada; código não confirmado | P |
| **AudioSeal** | MIT, inclusive pesos [S63] | sim | Detecção por amostra; 16 bits de mensagem; um artigo mede AUC 0,63 sob AAC contra 1,00 do WavMark [S64] | P |
| WavMark | ? | ? | Mais robusto a AAC numa tabela, menos em média [S64] | P |
| PerTh (Resemble) | Embutido no Chatterbox [S04] | sim | "Sobrevive a MP3"; detecção binária | P |

**Shortlist — mixagem:** ducking por sidechain, re-reverberação por RT60 estimado do stem de diálogo
(método de [S68]), não-verbais originais restaurados do stem de diálogo. Marca d'água: **AudioSeal**
contra **PerTh** e **WavMark**, com teste depois da recompressão AAC do remux (aceite da T2.8).

---

## I. Vídeo

| Uso | Candidatos | Comercial | Observação |
|---|---|---|---|
| Legenda embutida como segunda opinião | OCR open-weight (decisão de 2026-10-12) | — | Já decidido em `docs/decisoes.md` |
| Locutor visível e gênero aparente para o casting | Light-ASD/TalkNet + rosto; VLM (Gemma 4 31B e Qwen3.6/3.8 aceitam imagem [S21, S22]) | sim (VLMs) | O LLM de roteiro já pode receber 2–4 quadros do Short; custo marginal baixo [hipótese] |
| Diarização audiovisual | ASD + diarização de áudio | ? | Ajuda quando o mesmo timbre e a troca rápida confundem o áudio |

---

## J. Avaliação de qualidade

| Dimensão | Ferramenta | Licença | Uso |
|---|---|---|---|
| Inteligibilidade | CER round-trip com Whisper large-v3 | MIT [M] | Triagem de candidato |
| Naturalidade | UTMOSv2 [S70]; Audiobox Aesthetics [S71] | Código MIT; CC-BY 4.0 na maior parte; pesos não declarados | Triagem. **Atenção:** em S2ST, preditores de MOS isolados não previram a preferência dos ouvintes [S55] |
| Identidade de voz | ECAPA / WavLM-TDNN | Apache-2.0 [M] | Estabilidade do elenco |
| Tradução | MetricX-24 QE [S27]; juiz por LLM fora do caminho de geração | Apache-2.0 | Triagem e ciclo |
| Timing | Alinhador sobre o áudio dublado; contagem de fala cortada | — | Invariante 2 |
| Preferência final | Pares cegos de Shorts inteiros, regra 15 de 20 | — | **Única métrica de decisão** (CLAUDE.md) |

---

## K. Infraestrutura

| Item | Fato | Fonte |
|---|---|---|
| RunPod Serverless 48 GB | A40/A6000 US$ 1,22/h (≈ US$ 0,000339/s); L40/L40S/6000 Ada US$ 1,75/h | [S65] |
| Cobrança Serverless | Do início do worker até parar, arredondado ao segundo; carregar o modelo é cobrado; baixar a imagem não; ociosidade padrão de 5 s | [S65] |
| Pod de desenvolvimento | A40 US$ 0,59/h e L40S US$ 1,09/h na listagem visível (a página tem números inconsistentes) | [S65] |
| Serviço do LLM | vLLM; 27–31B em 8 bits ocupa ~28–31 GB e deixa espaço para cache de contexto em 48 GB [hipótese de conta] | — |
| FP8 no A40 | A40 (Ampere) não tem FP8 nativo; vLLM roda FP8 só nos pesos (W8A16) [M] | M |
| Serviço do TTS | Qwen3-TTS: pacote `qwen-tts` e vLLM-Omni offline [S01]; VoxCPM2: Nano-vLLM [S07]; Chatterbox: pacote próprio | P |

---

## L. Sistemas completos (para comparação)

| Sistema | Tipo | Licença | Observação |
|---|---|---|---|
| pyVideoTrans | Aberto | GPL-3.0 [S58] | Diarização com voz por locutor, F5-TTS; ferramenta de usuário, não pipeline de lote com solver e crítico |
| VideoLingo | Aberto | Apache-2.0 [S58] | Foco em legenda; o próprio README diz que não dubla vários personagens |
| Linly-Dubbing, open-dubbing | Abertos | — | Encadeiam Demucs/WhisperX/LLM/XTTS; open-dubbing se diz experimental |
| SeamlessExpressive | S2ST ponta a ponta | Não comercial [M] | Português não suportado na versão expressiva [M] |
| Hibiki-Zero | S2ST simultânea | Conflitante [S54] | Só X→inglês: não serve para en→pt-BR |
| UniSS | S2ST expressiva | Pesos não confirmados [S56] | Pesquisa |
| ElevenLabs Dubbing | Comercial | — | Referência de qualidade; US$ 0,33–0,50/min (v1) ou US$ 2,20/min (v2) segundo terceiros [S59] |
| YouTube auto-dubbing | Comercial, gratuito ao criador | — | "Expressive speech" inclui português [S60]; concorrente direto do clipper que dubla pelo próprio YouTube |
