# Comparação de arquiteturas e estratégias

Consulta em 2026-10-12. IDs entre colchetes apontam para `source_register.md`. Estimativas de custo
marcadas como **hipótese** são contas sobre números publicados, não medições.

## 1. Estratégias de implantação

| Critério | A. Tudo self-hosted | B. APIs comerciais | C. Híbrido |
|---|---|---|---|
| Qualidade de voz hoje | Abaixo do topo comercial: no arena cego em inglês, o melhor aberto **com licença comercial e clonagem** fica longe do topo (Chatterbox 1027 contra 1330 do Eleven v4) [S14] | Topo do mercado | Topo onde a API entra |
| Tradução | LLM aberto de 27–31B numa GPU de 48 GB | LLMs de fronteira | Fronteira no roteiro |
| Controle por fala | Total: variantes, candidatos, solver, crítico | Limitado ao que a API expõe (dublagem fechada não dá regenerar uma fala com variante curta) | Parcial |
| Custo por Short de ~40 s | ~US$ 0,03–0,08 de GPU (**hipótese**, §4) | ElevenLabs Dubbing: ~US$ 0,23–0,35 (v1) ou ~US$ 1,50 (v2), segundo terceiros [S59] | Entre os dois |
| Custo fixo | Tempo de engenharia do fundador; imagens e volumes (~US$ 5/mês); horas de Pod em experimentos | Quase nenhum | Os dois |
| Privacidade | Mídia só em R2 e RunPod, sob controle do projeto | Mídia do cliente vai a terceiros | Idem B na etapa terceirizada |
| Dependência | Nenhuma de inferência | Total (preço, termos, descontinuação) | Parcial |
| Margem e diferenciação | O pipeline é o produto | Revenda de API: o concorrente é o próprio fornecedor (o CLAUDE.md já trata ElevenLabs como concorrente) | Fraca |
| Conformidade com decisões | Cumpre 2026-10-10 e a missão | **Viola** 2026-10-10 e a missão | **Viola** 2026-10-10 e a missão |

**Conclusão:** **A** é a única estratégia compatível com a decisão de 2026-10-10 e com a missão. B e C
ficam como **referência de qualidade**: uma rodada paga de ElevenLabs Dubbing nos 20 Shorts de dev
mediria a distância até o topo comercial, desde que o fundador aceite enviar esses Shorts públicos a
um terceiro (pergunta em `unresolved_questions.md`). O único "híbrido" já existente é o juiz por LLM
do `/ciclo`, ferramenta de desenvolvimento fora do caminho de geração, como o CLAUDE.md define.

**Self-hosting não é automaticamente mais barato.** Em GPU por Short, a hipótese é uma ordem de
grandeza abaixo da API. Mas o custo real é o tempo de engenharia para chegar à qualidade, e a
qualidade de voz aberta com licença comercial está hoje abaixo da comercial. Fechar essa distância é
o trabalho das Fases 1 e 3 (escolha de TTS, LoRA por voz).

## 2. Arquiteturas de dublagem

| Critério | 1. Modular (etapas especializadas) | 2. Fala-para-fala ponta a ponta | 3. Híbrido (E2E + módulos) | 4. Estender projeto aberto existente |
|---|---|---|---|---|
| Disponibilidade en→pt-BR | Todos os módulos existem com licença comercial | **Não existe** modelo aberto com qualidade e licença: Hibiki-Zero só traduz para inglês [S54]; SeamlessExpressive é não comercial e sem português expressivo [M]; UniSS sem pesos confirmados [S56] | Só em pedaços (modelo de áudio para percepção, conversão de voz) | pyVideoTrans (GPL-3.0), VideoLingo (Apache-2.0) [S58] |
| Controle da tradução | Total, com regras de pt-BR, palavrão e nomes | Nenhum | Total na parte modular | Médio |
| Unidade de revisão | A fala | O áudio inteiro | A fala | Segmento por pausa (o erro antigo) |
| Identidade de voz | Biblioteca + elenco | Clona o original (fora do escopo) | Biblioteca | Clonagem por segmento |
| Expressividade | Via referência de estilo e notas | Melhor em tese | Pode herdar do original | Fraca |
| Timing | Solver global + variantes | Implícito, sem garantia | Solver | Aceleração simples |
| Fundo | Separação + mixagem própria | Não trata | Própria | Demucs/UVR |
| Escala de idiomas | Idioma é dado (invariante 11) | Por par treinado | Idem 1 | Por motor |
| Esforço | Alto, mas já planejado | Treino de modelo grande (proibido no CLAUDE.md) | Alto | Médio para começar, alto para manter o desenho certo |
| Cumpre invariantes | Sim | Não (fala atômica, regenerar uma fala, sem corte) | Sim | Não |

**Conclusão:** a arquitetura **modular por fala** do CLAUDE.md é a certa. Nenhum S2ST aberto atende
en→pt-BR. A benchmark de S2ST de 2026 mostra que cascata e ponta a ponta têm forças complementares e
diferenças pequenas em tradução, mas grandes (acima de 30%) em naturalidade e preservação de voz
[S55]; para o nosso critério nº 1, tradução certa e falada, o controle da cascata pesa mais.

Do híbrido, vale aproveitar **só na percepção**: um modelo de áudio-linguagem aberto (Qwen3-Omni,
Apache-2.0 [S51]) para escrever a nota de entrega por fala. É experimental (E9 no
`benchmark_plan.md`).

Nenhum projeto aberto é base melhor: todos usam segmento por pausa, não têm solver de timing nem
crítico, e o mais completo é GPL-3.0. Ideias reaproveitáveis: o ajuste de tamanho por LLM do
VideoLingo (já coberto pelas variantes) e a tradução guiada por duração do EMNLP 2025 [S28].

## 3. Arquitetura inicial recomendada

Mesmo desenho do CLAUDE.md. As diferenças estão em **negrito** e todas dependem de experimento.

```
MP4 ──► 1. Ingestão: ffmpeg 48 kHz, VAD (Silero), cortes de cena, 2–4 quadros, OCR de legenda
        │
        ├─► 2. Separação: **Bandit v2 `multi` (fala | música | efeitos)** × Mel-RoFormer vocals
        │      saída: stem de diálogo + M&E (música + efeitos, com riso e grito no M&E)
        │
        ├─► 3. ASR: Parakeet-TDT-0.6B-v3 (texto, pontuação)
        │      **+ Qwen3-ForcedAligner-0.6B (tempo por palavra)**; WhisperX como segunda opinião
        ├─► 4. Diarização: pyannote Community-1 × **Nemotron 3 Diarization**
        ├─► 5. Percepção: emotion2vec + tagger AudioSet; **Qwen3-Omni (nota de entrega) experimental**
        │
        └─► lines.py: falas e janelas
              │
              ├─► 6. Roteiro: Qwen3.8-27B FP8 × Gemma 4 31B 8 bits (vLLM), Short inteiro,
              │      3 variantes por fala com sílabas, notas, nomes, palavrão preservado
              ├─► 7. Casting: biblioteca de 8 vozes × estilo por fala
              │
              ├─► 8. Síntese: Qwen3-TTS 1.7B Base × Chatterbox V3 pt-BR × **VoxCPM2**
              │      2–3 candidatos por variante necessária, em lote
              ├─► 9. Crítico: CER (Whisper), ajuste à janela, ECAPA, UTMOSv2, ID de idioma,
              │      **alinhamento pt-BR do candidato (Qwen3-ForcedAligner)**
              ├─► 10. Timing: solver global, stretch ±12% (**Signalsmith × Rubber Band**)
              ├─► 11. Mix: nível por locutor, ducking, re-reverberação por RT60, não-verbais
              │       originais, −14 LUFS / −1 dBTP, marca (**AudioSeal × PerTh**)
              └─► 13. Render + re-ASR do mix final contra o roteiro
```

Agrupamento por GPU, como na T4.3: endpoint `audio` (separação, ASR, alinhador, diarização,
percepção, crítico), endpoint `llm` (vLLM) e endpoint `tts`. Se o Qwen3-Omni entrar, ele ocupa um
quarto grupo, porque não cabe junto com o LLM de roteiro em 48 GB.

## 4. Custo por Short (hipótese)

Short de 60 s com ~45 s de fala e ~15 falas; A40 Serverless a US$ 0,000339/s [S65].

| Etapa | Suposição | GPU (s) |
|---|---|---|
| Separação | Um modelo de ~0,5 GB sobre 60 s de áudio | 5–15 |
| ASR + alinhador + diarização + percepção | Modelos pequenos | 10–20 |
| Roteiro | ~3 mil tokens de entrada, ~2 mil de saída; 27B em 8 bits decodifica ~25 tok/s por fluxo num A40 (banda de memória ÷ tamanho dos pesos); com 10–20 Shorts em paralelo no vLLM, o custo por Short cai várias vezes | 10–80 |
| Síntese | 15 falas × ~2 variantes × 3 candidatos ≈ 90 gerações de ~3 s ≈ 270 s de áudio; RTF 0,13–0,3 [S07] | 35–80 |
| Crítico | Whisper sobre ~270 s + UTMOS + ECAPA | 15–30 |
| **Total** | Sem cold start | **~75–225 s ≈ US$ 0,03–0,08** |

Mais o carregamento de modelo por lote (cobrado [S65]): 4 grupos × 30–90 s por lote; em lote de 10
Shorts, cerca de US$ 0,005–0,01 por Short. O teto da T2.9 (US$ 0,15 por Short de 60 s) parece
folgado, mas **só a T2.9 mede de verdade**. Referência medida: o pipeline anterior gastava 5–6 min de
A40 por Short de 53 s, ≈ US$ 0,10–0,12, sem lote [I02].

## 5. Riscos de combinação

Componentes bons podem conflitar. Os que a pesquisa encontrou:

1. **Separação de diálogo e não-verbais.** Se riso e grito vão para "efeitos" [S36], o M&E já os traz
   e o mix não deve restaurá-los de novo do stem de diálogo (dupla contagem). Se ficam no diálogo,
   precisam ser restaurados. A regra depende do separador escolhido.
2. **TTS sem controle de duração + solver.** Quanto menos previsível a duração do TTS, mais
   regeneração e mais variante curta. A métrica "previsibilidade de duração" da T1.5 é tão importante
   quanto a naturalidade.
3. **Taxa de amostragem.** VoxCPM2 sai em 48 kHz [S07]; Qwen3-TTS e Chatterbox saem em taxas menores
   [M]. Reamostrar para 48 kHz antes do stretch e da reverberação.
4. **Marca d'água dupla.** O Chatterbox aplica PerTh por padrão [S04]. Se outra marca for aplicada no
   mix, as duas precisam sobreviver juntas; testar.
5. **LLM e percepção na mesma GPU.** Qwen3-Omni (30B) e o LLM de roteiro (27–31B) não cabem juntos em
   48 GB; rodam em carregamentos separados.
6. **Mesmo modelo controlando e medindo.** Se emotion2vec escolhe o estilo e também mede emoção, a
   medida é otimista por construção (achado herdado, T0.29). Decidir emoção só por escuta.
