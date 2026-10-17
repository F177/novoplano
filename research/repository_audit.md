# Auditoria do repositório

Data: 2026-10-12. Nenhum código de produção foi alterado.

## 1. Escopo e método

Há dois códigos a auditar:

- **`novoplano` (este repo, branch `t0.1-scaffold`)**: o projeto novo, na Fase 0. Tem tipos, a
  camada de texto pt-BR, relatório e ferramentas de Pod portadas. **Ainda não tem pipeline**: não
  existe `workers/`, `scripts/dub.py`, separação, ASR, roteiro, síntese, timing nem mixagem.
- **`F177/novoaudio@6e56281` (cópia local em `../novoaudio`)**: o pipeline que de fato rodou e
  produziu a linha de base de 0 de 5 Shorts publicáveis [I05]. É ele que dá a evidência sobre onde a
  qualidade se perde.

O que foi feito:

- Leitura de `CLAUDE.md`, `TASKS.md`, `docs/decisoes.md` dos dois repos, de
  `docs/moss_tts_investigation.md` e do código de `packages/`, `scripts/` e `runpod/` do anterior.
- Inspeção das saídas reais: transcrições e traduções dos 5 Shorts rotulados, nas variantes OPUS-MT e
  Qwen2.5-7B [I04], e dos rótulos humanos [I05].
- Testes [I07]: `novoplano` 202 passaram, `ruff check` limpo; `novoaudio` 485 + 92 passaram.

O que **não** foi feito, e por quê:

- Nenhuma execução de GPU: não há Pod ligado, e o CLAUDE.md exige estimar custo antes de gastar.
- Nenhuma escuta: a auditoria não ouviu os MP4 dublados. Afirmações sobre como soa vêm dos registros
  do repo anterior e dos rótulos, não de escuta nova.
- Nenhuma métrica refeita: os números de CER, piso de duração e custo são os registrados em [I02] e [I03].

## 2. Estado do repo atual (`novoplano`)

| Item | Estado | Observação |
|---|---|---|
| `packages/pipeline/lines.py` | Só os tipos `Word` e `Line` | A montagem de falas é a T1.1 |
| `packages/ptbr/normalize.py`, `syllables.py` | Portados, com teste | Base útil para o orçamento de duração e para o CER |
| `subtitles.py`, `scorecard.py`, `report.py` | Portados | Ainda presos ao formato antigo em alguns pontos; adaptação na T3.2 |
| `scripts/pod_runner.py`, `r2.py` | Portados, com o fix de upload | Sem `pod_setup.sh` (é a T0.5) |
| `evals/` | Portado | Rótulos de 5 Shorts; `ledger.md` vazio |
| `evals/sets/shorts40.json` | 40 Shorts, splits 20/10/10, estratos atribuídos | **Campos `locutores`, `velocidade`, `musica`, `sotaque` estão `null` nos 40** [I06]; a T0.3 exige esses campos para estratificar. Um item tem 174 s, longe de um Short típico (média 41,5 s) |
| `.claude/` | Agentes, hook `guard_agent.py`, skill `/ciclo` | O hook está ligado no frontmatter de cada agente, não em `settings.json` |
| CI | GitHub Actions com Python 3.12, `make lint` e `make test` | Localmente há Python 3.14 e o `ruff` não está no PATH (`make lint` só roda com `python -m ruff`) |
| Rótulos de linha de base | 5 Shorts "não publicaria"; só 5 rótulos por fala, todos `ok` e todos do mesmo segmento (`seg0006`, repetido) | **Não dizem por que os Shorts falharam** [I05] |

**Conclusão sobre o repo atual:** a base está limpa e testada, e o desenho do CLAUDE.md (fala como
unidade, roteiro com contexto do Short inteiro, elenco por biblioteca, solver de timing, crítico)
responde diretamente às falhas medidas no repo anterior. Não há o que auditar em termos de qualidade
de dublagem aqui: a qualidade ainda não existe para ser medida.

## 3. Mapa do pipeline anterior (`novoaudio`)

Fluxo de um vídeo, como está em `scripts/dub.py` e `scripts/pod_worker.py` [I02]:

```
MP4
 └─ ffmpeg: extrai áudio
     └─ [separate_stems] Demucs htdemucs ─────────────┬─ vocals.wav ─┐
                                                      └─ fundo.wav ──┼────────────────────────┐
     ┌────────────────────────────────────────────────────────────────┘                        │
     └─ [transcribe] WhisperX large-v3 + pyannote 3.1 (via whisperx 3.2), no stem de voz       │
         └─ restauração de pontuação (fullstop-punctuation-multilang-large) onde faltou        │
             └─ segmentation.py: corta em pausa (120 ms / 350 ms), máx. 12 s,                  │
                funde tudo abaixo de 3,2 s com o vizinho do mesmo locutor                      │
                 └─ [translate] OPUS-MT tc-big en-pt >>pob<<, frase inteira, 8 alternativas,   │
                    escolhe a mais curta que cabe no orçamento de sílabas,                     │
                    redistribui entre segmentos por atenção                                    │
                     └─ [synthesize] MOSS-TTS v1.5 (8B), tokens = segundos × 12,5,             │
                        voz de referência fixa por locutor (banco de 8 vozes masculinas),      │
                        3 candidatos, retry, stretch por phase vocoder até 1,5×                │
                         └─ [evaluate] Whisper large-v3: CER por candidato, escolhe o melhor   │
                             └─ assembly.py: posiciona na timeline, CORTA o que estoura,       │
                                iguala nível ao original, soma com o fundo ◄────────────────────┘
                                 └─ pyloudnorm −14 LUFS + limitador → ffmpeg remux → MP4
```

Orquestração: `dub.py` roda na máquina local e chama o Pod por SSH, etapa a etapa, com cache por hash
de entrada (T0.25). Custo medido: **5 a 6 minutos de GPU A40 para um Short de 53 s** [I02, seção
"Reorientação"], o que a US$ 1,22/h do Serverless A40 [S65] dá cerca de US$ 0,10–0,12 por Short.

### Onde a informação se perde

| Ponto | O que se perde | Evidência |
|---|---|---|
| Separação (htdemucs "vocals") | Fala vira "vocal": canto, coro e riso vão juntos; resto de inglês fica no fundo | Achado aberto da T0.34 (inglês audível sob a dublagem) [I02] |
| Segmentação por pausa + piso de 3,2 s | Fronteira de frase e de locutor. No Short do streamer, `seg0002` tem 10,3 s com falas de três pessoas ("Just about. Listen… Does your dad pay for you? … Call your dad."); frases partidas no meio ("Here you" \| "go."; "getting a" \| "job?") | [I04] `streamer-divida__2_so-opus_traducao.json` |
| Tradução frase a frase sem o Short | Sentido, pessoa, registro. "Does your dad pay for you?" → "Seu pai te paga?"; "I gotta talk to this" → "Tenho que falar com isso"; "Her bullshit spending alone" → "Seu gasto de merda sozinho"; "go." → "tá." | [I04]; T0.30 registra ~6 de 13 falas erradas no Short padrão [I02] |
| Síntese com duração imposta por tokens | Prosódia e conteúdo. O MOSS trunca texto para caber; 1 palavra em 2 s vira muleta ("ã…", CER 1,17); instrução de emoção causava loop de 9–36 s | [I03] T0.26 e 2026-09-19 |
| Voz | Uma referência neutra puxa tudo para o neutro; banco só masculino; "as vozes saem ruins em todo vídeo" | [I02] T0.31, T0.36 |
| Montagem | Fala cortada contra o início da próxima: ~2,8 s por Short no caso padrão | [I02] T0.26, T0.33 |
| Pós-processamento | Phase vocoder até 1,5× (audível); transferência de pitch dobrou o CER | [I02], CLAUDE.md |
| Mixagem | Sem ducking, sem ambiência, sem tratamento de vazamento | [I02] T0.34 em aberto |

## 4. Achados por categoria (entregável da auditoria)

### 4.1 O que funciona bem

- **Infraestrutura de experimento**: cache por hash de entrada e parâmetros, `--force-stage`, registro
  de tempo por etapa, upload ao Pod corrigido. Isso foi portado e vale manter.
- **Camada de texto pt-BR**: `normalize.py` (números, moeda, siglas, abreviações de chat) e
  `syllables.py`, com a ordem certa glossário → normalização → pausas.
- **Instrumento de medida honesto**: CER sobre o áudio mixado, ASR de avaliação sem penalidade de
  repetição, desempate de loop por rajadas de energia, testes de mutação (T0.19). O raciocínio de não
  usar a mesma métrica para controlar e medir está bem registrado.
- **Disciplina de avaliação**: splits dev/holdout/exame, rótulo humano acima do juiz, regra 15 de 20,
  limiares "não calibrados". Isso é raro e é a maior vantagem do projeto.
- **Nível de fala igualado ao original** antes da mixagem.

### 4.2 Funciona, mas com resultado medíocre

- **OPUS-MT**: determinístico e barato (~6 s por Short), mas literal e sem contexto. Ganhou do
  Qwen2.5-7B, que é um modelo pequeno demais para a tarefa; não ganhou de nada melhor porque nada
  melhor foi testado.
- **WhisperX + pyannote 3.1**: transcreve, mas os segmentos mostram turnos de locutores diferentes
  colados. Não dá para separar, sem novo experimento, o quanto é diarização e o quanto é a segmentação.
- **Demucs htdemucs**: separa "vocal", não diálogo; deixa resto de inglês no fundo.
- **Loudness**: −14 LUFS e limitador funcionam, mas a mixagem é uma soma simples.

### 4.3 Não confiável ou falho na raiz

- **MOSS-TTS para fala curta e rápida**: duração mínima física pelo delay pattern (~2,2 s), colapso com
  1 palavra, truncamento silencioso sob orçamento apertado, loop com instrução de estilo [I03]. Para o
  caso principal do produto (fala rápida com troca de locutor), o modelo trabalha contra o problema.
- **Segmentação por pausa com piso de duração**: a unidade errada. Mistura locutores, parte frases e
  obriga a tradução a trabalhar sobre pedaços.
- **Cortar fala para caber**: perda de conteúdo audível por construção.
- **`runpod/*/handler.py`**: nunca validados, congelados (não portados, corretamente).

### 4.4 Decisões de arquitetura que limitavam a qualidade (todas já revertidas no plano novo)

1. Segmento por pausa como unidade → agora **fala** (linha de diálogo).
2. Tradução por segmento → agora **um contexto de LLM por Short**.
3. TTS com duração imposta por tokens → agora **variantes de roteiro + candidatos + solver de timing**.
4. Corte para caber → agora **proibido** (invariante 2).
5. Voz única ou banco só masculino → agora **biblioteca com elenco e estilos**.

A auditoria confirma que o diagnóstico que levou ao projeto novo está certo. O risco agora não é a
arquitetura; é a **escolha de componentes** e a **falta de dados que digam de onde vem a falha**.

### 4.5 Manter, trocar, redesenhar

| Componente | Recomendação | Motivo |
|---|---|---|
| Cache por hash, `pod_runner`, `r2` | Manter (já portado) | Funciona e é testado |
| `ptbr/normalize.py`, `syllables.py` | Manter (já portado) | Base do orçamento e do CER |
| Instrumento de CER pós-mix, testes de mutação | Reescrever sobre `Line`, mesma lógica | Raciocínio validado [I02] |
| Demucs htdemucs | Trocar (T2.1), mas **incluir modelo de diálogo**, não só de vocal | Ver `candidate_inventory.md` §A |
| WhisperX + pyannote 3.1 | Trocar (T2.2) | Há alinhador e diarizador abertos melhores; ver §B e §C |
| Segmentação por pausa | Descartada | Substituída por `lines.py` |
| OPUS-MT | Manter só como linha de base da T1.3 | CC-BY-4.0 [S26]; literal |
| MOSS-TTS | Descartado | [I03] |
| Phase vocoder (librosa) | Descartado | Audível; teto agora ±12% com formante |
| Mixagem por soma | Redesenhar (T2.8) | Falta ducking, ambiência e tratamento de vazamento |

### 4.6 O que exige experimento antes de decidir

1. **De onde vem o "não publicaria"**: roteiro ou voz. É a T1.6 (2×2). Os rótulos atuais não respondem.
2. **Qual LLM de roteiro** (T1.2/T1.3) e **qual TTS** (T1.5).
3. **Separação de diálogo × separação de vocal** em Shorts com música cantada e com riso.
4. **Diarização em diálogo rápido de Short**: nenhum benchmark público mede clipes de 10–60 s com
   troca rápida [S46, S49].
5. **Previsibilidade de duração** do TTS escolhido, já que nenhum TTS aberto com licença comercial e
   português tem controle explícito de duração (ver `candidate_inventory.md` §F).
6. **Robustez da marca d'água** à recompressão AAC e à recodificação das plataformas.

### 4.7 Gargalos mais consequentes (em ordem de impacto provável)

1. **Síntese**: o TTS anterior era a causa estrutural de corte, truncamento e voz ruim. O novo TTS
   ainda não foi escolhido e nenhum candidato comercial tem controle de duração.
2. **Roteiro**: tradução literal e sem contexto aparece em todos os Shorts inspecionados.
3. **Unidade de fala**: depende da diarização acertar turnos curtos; se a diarização colar locutores,
   o roteiro e o elenco herdam o erro.
4. **Timing em diálogo rápido**: sem controle de duração no TTS, a isocronia depende do tamanho do
   roteiro, da escolha de candidato e de ±12% de stretch.
5. **Mixagem**: fundo com inglês vazado e voz seca denunciam a dublagem mesmo com voz boa.

### 4.8 Segurança, privacidade, licença e deploy

- **Licenças**: o CLAUDE.md (decisão de 2026-10-12) permite não comercial enquanto o projeto for
  pessoal; a missão desta pesquisa pede priorizar licença comercial. Os candidatos de produção
  recomendados aqui são todos comerciais; os não comerciais ficam como referência de qualidade. Detalhe
  em `licensing_and_commercial_use.md`.
- **Pesos com `trust_remote_code`**: o MOSS exigia; Qwen3-TTS, VoxCPM2 e Chatterbox usam pacotes
  próprios. Fixar revisão (hash) de todo peso baixado evita troca silenciosa de código remoto.
- **Tokens**: `HF_TOKEN` e chaves do R2 e do RunPod ficam no `.env` local, que está no `.gitignore`.
  Não há segredo versionado nos arquivos lidos.
- **Dados de cliente**: a decisão 100% in-house elimina o envio de mídia a APIs de IA. RunPod e R2 são
  infraestrutura sob controle do projeto, mas guardam mídia: retenção e exclusão (LGPD) ainda não
  estão definidas.
- **Deploy**: Serverless nunca foi validado. Cold start de modelos de 8–30 GB é o principal risco de
  custo em lote pequeno; a estratégia de lote por carregamento de modelo (invariante 7) mitiga.

## 5. Limitações desta auditoria

- Nada foi ouvido. "Voz ruim" e "inglês no fundo" vêm dos registros, não de escuta nova.
- Os 5 Shorts rotulados são um conjunto pequeno e sem motivo por fala; a auditoria não consegue
  estimar a fração de falha por etapa.
- A cópia local do `novoaudio` tem uma alteração não commitada (`oldmds/CLAUDE.md` esvaziado); ela não
  afeta o código auditado.
