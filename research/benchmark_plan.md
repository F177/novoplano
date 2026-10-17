# Plano de benchmark (Parte Dois)

Cada experimento resolve uma incerteza da Parte Um e está amarrado a uma tarefa do `TASKS.md`, que
continua mandando na ordem. Regra de decisão de todos: **pares cegos de Shorts inteiros, 15 de 20**
(CLAUDE.md). Métrica automática só faz triagem e escolhe candidato.

Custos de GPU são **estimativas** num Pod A40 a US$ 0,59/h [S65], sem contar o setup do Pod (a T0.5
vai medir). Toda execução começa com o custo dito ao fundador.

## Ordem de prioridade

| # | Experimento | Tarefa | Resolve | GPU estimada | Esforço humano |
|---|---|---|---|---|---|
| E0 | Pré-requisitos sem GPU | T0.3, T0.4 | Estratos utilizáveis e escuta cega funcionando | 0 | Preencher 4 campos × 20 Shorts; anotar turnos em 10 |
| E2 | LLM de roteiro | T1.2, T1.3 | Qual LLM, e se algum vence o OPUS-MT | ~1 h (≈ US$ 0,60) | 3 sessões de leitura cega |
| E3 | Biblioteca de vozes v0 | T1.4 | Qual modelo desenha as 8 vozes | ~1 h | Aprovar 8 vozes de ouvido |
| E4 | Bake-off de TTS com 3 candidatos | T1.5 | Qual TTS | ~2–3 h (≈ US$ 1,20–1,80) | 2 sessões de 20 pares |
| E1 | 2×2 + braço de roteiro humano | T1.6 | Roteiro ou voz explica o "não publicaria" | ~1 h | Escrever 5 roteiros; rotular |
| E5 | Separação de diálogo | T2.1 | Diálogo (CASS) × vocal | ~0,5 h | Escutar 5 Shorts |
| E6 | ASR, alinhamento e diarização | T2.2 | Tempos e turnos em fala rápida | ~1 h | Conferir 10 Shorts anotados |
| E7 | Stretch ±12% | T2.7 | Signalsmith × Rubber Band × WSOLA | 0 (CPU) | 1 sessão cega |
| E8 | Marca d'água | T2.8 | Sobrevive ao AAC e é inaudível | ~0,2 h | 1 sessão ABX |
| E9 | Nota de entrega por modelo de áudio | T2.4 | Qwen3-Omni × emotion2vec na escolha de estilo | ~1 h | Conferir 30 falas |
| E10 | Teto de referência (opcional) | — | Distância até o topo | 0 de GPU nossa | Decisão do fundador |

Total estimado das Fases 1 e 2: **~8–10 h de A40, ≈ US$ 5–6**, mais setup de Pod.

## Detalhe por experimento

### E0 — Pré-requisitos (sem GPU)
- Preencher `locutores`, `velocidade`, `musica` e `sotaque` dos 20 Shorts de dev (hoje `null` nos 40
  [I06]). Sem isso, não dá para ver se um modelo perde só em fala rápida ou só com música.
- Marcar quais Shorts têm **música cantada** e quais têm **riso ou grito**: E5 precisa disso.
- Anotar trocas de locutor (tempo e quem) em 10 Shorts de dev, incluindo os 8 com 2+ locutores. É a
  verdade de solo do E6; nenhum benchmark público mede diarização em Short [S46, S49].
- T0.4 (`listen.py` modo pares) pronta: todos os experimentos de decisão dependem dela.

### E2 — LLM de roteiro (T1.2, T1.3)
- **Braços:** Qwen3.8-27B FP8 [S23], Gemma 4 31B em 8 bits [S21], OPUS-MT como linha de base [S26].
  Opcional: TranslateGemma 27B só para a variante normal [S24].
- **Portões automáticos antes da leitura:** JSON válido após ≤1 reparo; zero CJK; nenhuma forma pt-PT
  do perfil `evals/languages/pt-BR.json`; 10 frases de palavrão sem suavizar; nomes da lista
  preservados; sílabas por variante dentro da faixa pedida.
- **Decisão:** leitura cega contra o vídeo (T1.3), A×OPUS, B×OPUS, A×B, regra 15 de 20.
- **Anotar:** tokens de entrada e saída, segundos por Short com e sem lote no vLLM.
- **Risco a observar:** modo de raciocínio ligado multiplica tokens e custo; testar com ele desligado.

### E3 — Biblioteca de vozes (T1.4)
- Desenhar as 8 vozes em **Qwen3-TTS VoiceDesign** [S01] e em **VoxCPM2** (voice design por descrição)
  [S07], mesmas descrições. A biblioteca é áudio de referência: qualquer TTS do E4 pode usá-la,
  então o modelo que desenha não precisa ser o que sintetiza.
- **Critério:** aprovação de ouvido (sotaque brasileiro, natural, sem chiado) e o teste ECAPA da T1.4.

### E4 — Bake-off de TTS (T1.5)
- **Braços:** Qwen3-TTS 1.7B Base [S01], Chatterbox Multilingual V3 pt-BR [S05], **VoxCPM2** [S07].
- **Medidas por modelo (triagem):** CER round-trip; UTMOSv2; **previsibilidade de duração** (desvio
  da duração para o mesmo texto entre sementes, e erro de um modelo sílabas → segundos por voz e
  estilo); falha em falas de 1–2 palavras; deriva para pt-PT (escuta de 20 frases com marcadores como
  "s" chiado e vogais reduzidas); segundos de GPU por fala; taxa de amostragem de saída.
- **Controle de ritmo:** medir quanto cada modelo deixa mudar a duração (instrução de ritmo no
  Qwen3-TTS VoiceDesign/CustomVoice, `cfg_weight` e `exaggeration` no Chatterbox, texto de estilo no
  VoxCPM2) sem perder CER. É o substituto do controle de duração que nenhum deles tem.
- **Decisão:** dois turnos de 20 pares cegos (A×B, vencedor×C). Atenção: em S2ST, preditores de MOS
  isolados não previram a preferência humana [S55]; o UTMOS não desempata.

### E1 — Experimento 2×2 com braço humano (T1.6)
- O 2×2 da T1.6 como está. **Proposta de quinto braço:** o fundador escreve o roteiro pt-BR ideal de
  5 Shorts de dev, sintetizado com o TTS vencedor. Se nem o roteiro humano fica publicável, o
  gargalo é voz, timing ou mixagem, e a Fase 2 começa por aí. Custo de GPU desprezível.

### E5 — Separação de diálogo (T2.1)
- **Braços:** htdemucs, Mel-RoFormer vocals [S38], **Bandit v2 `multi`** [S33]. Opcional: SAM Audio
  com prompt "person speaking" [S39].
- **Medidas:**
  1. Vazamento de inglês no M&E: palavras que o ASR acha no M&E **nas janelas de fala**, contando só os
     Shorts sem música cantada (nos com canto, a letra no M&E é desejada).
  2. Perda de fala: WER do ASR no stem de diálogo contra o WER no áudio original (se a separação come
     palavras, o WER sobe).
  3. Canto: nos Shorts marcados no E0, a voz da música fica no M&E? (escuta)
  4. Riso e grito: em qual stem caem [S36]; define a regra de restauração de não-verbais.
- **Decisão:** aceite da T2.1 mais a escuta dos 5 Shorts.

### E6 — ASR, alinhamento e diarização (T2.2)
- **ASR:** Parakeet-TDT-0.6B-v3 [S40] contra WhisperX large-v3; tempos por palavra de cada um
  contra os tempos refinados pelo **Qwen3-ForcedAligner** [S43].
- **Diarização:** pyannote Community-1 [S45] contra **Nemotron 3 Diarization** [S47] (se o checkpoint
  público permitir uso; senão Sortformer v2 [S48]).
- **Medidas, contra os 10 Shorts anotados no E0:** F1 de troca de locutor (tolerância de 250 ms),
  pureza de locutor por fala montada pelo `lines.py`, palavras atribuídas ao locutor errado,
  número de locutores estimado × real.
- **Decisão:** a combinação com menos falas misturando locutores, que é o erro que estraga roteiro e
  elenco ao mesmo tempo.

### E7 — Stretch (T2.7)
- 40 falas sintetizadas × razões 0,88 / 0,94 / 1,06 / 1,12 × {Rubber Band com formante [S62],
  Signalsmith Stretch [S61], WSOLA}. Escuta cega em pares e variação de CER. Roda em CPU.
- Se o Signalsmith empatar, fica ele: MIT contra GPL.

### E8 — Marca d'água (T2.8)
- AudioSeal [S63], WavMark e PerTh [S04], aplicados no mix final, depois: loudness, limitador, remux
  AAC 128 kbps, e uma segunda recodificação (AAC 96 kbps e Opus) simulando a plataforma.
- **Medidas:** taxa de detecção por Short, falso positivo no áudio original, audibilidade em ABX cego.
- A literatura diverge sobre AAC [S64]: só a medida decide.

### E9 — Nota de entrega por modelo de áudio (T2.4)
- Para 30 falas de dev, estilo escolhido por (a) emotion2vec + energia e (b) nota escrita pelo
  Qwen3-Omni-30B-A3B [S51]. Conferência humana de 2 em 3 (aceite da T2.4) para cada um.
- Nunca usar o mesmo modelo para escolher e para medir emoção.

### E10 — Teto de referência (opcional, decisão do fundador)
- Dublar os 20 Shorts de dev num serviço comercial (ex.: ElevenLabs Dubbing; ~14 min de fonte ≈
  US$ 5–31 pelos preços de terceiros [S59]) e comparar em pares cegos contra o nosso melhor.
  Diz quanto falta para o topo e em qual dimensão. Não entra em produção.

## O que medir em todo experimento

- Modelo, revisão (hash), parâmetros, segundos de GPU por etapa (CLAUDE.md).
- Separação por estrato (velocidade, locutores, música): o caso principal é fala rápida com troca.
- Resultado e decisão em `docs/decisoes.md`, com licença do adotado (invariante 8).
