# Registro de decisões da pesquisa

**Nada aqui é decisão adotada.** Decisão adotada vai para `docs/decisoes.md`, com data, alternativas,
evidência e licença (CLAUDE.md). Este arquivo guarda as **propostas** da Parte Um, o que as sustenta e
o que falta para virarem decisão.

Status: `proposta` (aguarda o fundador), `experimento` (aguarda medição), `confirmada pela pesquisa`
(o fato foi verificado; não muda o plano).

## Propostas

### P1 — Manter a arquitetura modular por fala do CLAUDE.md
- **Status:** confirmada pela pesquisa.
- **Alternativas:** S2ST ponta a ponta; estender pyVideoTrans ou VideoLingo.
- **Evidência:** não há S2ST aberto en→pt-BR com licença comercial [S54, S56]; os projetos abertos usam
  segmento por pausa e não têm solver nem crítico [S58]; a auditoria mostra que as falhas medidas
  vinham de unidade, tradução e TTS, e o plano novo ataca as três (`repository_audit.md` §4.4).

### P2 — Produção só com pesos de licença comercial; não comerciais como teto de referência
- **Status:** **adotada com mudança em 2026-10-17** (`docs/decisoes.md`): não comercial fica fora também como referência.
- **Alternativas:** seguir a decisão de 2026-10-12 e adotar não comerciais agora.
- **Evidência:** a missão pede licença comercial; os melhores abertos do arena são não comerciais
  [S14], então o teto existe e vale medir, mas adotá-los cria troca obrigatória antes de vender.
- **Para decidir:** resposta do fundador (Q1 em `unresolved_questions.md`).

### P3 — Incluir VoxCPM2 no bake-off de TTS (T1.5) e no desenho de vozes (T1.4)
- **Status:** proposta → experimento E3/E4.
- **Alternativas:** bake-off só entre Qwen3-TTS e Chatterbox V3 pt-BR, como está.
- **Evidência:** Apache-2.0, português entre 30 línguas, saída 48 kHz, voice design e clonagem no
  mesmo modelo, LoRA com 5–10 min, ~8 GB [S07]. Sem número público em português.
- **Custo:** ~1 h a mais de A40 no E4 (≈ US$ 0,60) e uma sessão de 20 pares a mais.

### P4 — Separação: testar modelo de diálogo (Bandit v2) e não só modelo de vocal
- **Status:** proposta → experimento E5.
- **Alternativas:** só Mel-RoFormer vocals × htdemucs (T2.1 atual).
- **Evidência:** CASS separa fala, música e efeitos [S33]; canto é problema específico [S34]; riso e
  grito tendem a ir para efeitos [S36]; o Short "vlog com música" é estrato do Shorts-40.
- **Licença:** pesos CC BY-SA 4.0 [S33].

### P5 — Tempo por palavra refinado pelo Qwen3-ForcedAligner, também no áudio dublado
- **Status:** proposta → experimento E6.
- **Alternativas:** timestamps nativos do Parakeet; WhisperX.
- **Evidência:** erro médio de timestamp 42,9 ms contra 133,2 ms do WhisperX (autorrelato do autor)
  [S43]; suporta português, então mede onde cada palavra dublada cai e se algo foi cortado.

### P6 — Nemotron 3 Diarization como desafiante do pyannote Community-1
- **Status:** proposta → experimento E6.
- **Evidência:** OpenMDW 1.1, até 8 locutores, DIHARD III 12,73% (cobertura do card) [S47]; Sortformer
  superou pyannote 3.1 em conversa simulada [S48]. Pendência: status do checkpoint público.

### P7 — Stretch: Signalsmith Stretch (MIT) contra Rubber Band (GPL) na T2.7
- **Status:** proposta → experimento E7.
- **Evidência:** licenças [S61, S62]; nenhuma comparação de qualidade independente encontrada.

### P8 — Marca d'água: comparar AudioSeal, WavMark e PerTh após AAC
- **Status:** proposta → experimento E8.
- **Evidência:** resultados divergentes sob AAC [S64]; PerTh vem embutido no Chatterbox [S04].

### P9 — Quinto braço na T1.6: roteiro escrito pelo fundador em 5 Shorts
- **Status:** proposta.
- **Motivo:** separa "roteiro" de "voz + timing + mixagem" melhor que o 2×2 sozinho, a custo de GPU
  desprezível. O fundador decide se o tempo de escrita vale.

### P10 — Nota de entrega por modelo de áudio-linguagem (experimental)
- **Status:** proposta → experimento E9, só na T2.4.
- **Evidência:** Qwen3-Omni-30B-A3B Apache-2.0 [S51]; capacidade para emoção não documentada.

### P11 — Ler a licença do emotion2vec antes da T2.4
- **Status:** proposta.
- **Motivo:** o card diz "model-license" própria [S50]; a T2.4 condiciona o uso a uma checagem que
  estava na T0.2, removida do `TASKS.md`.

## Fatos que corrigem ou confirmam o CLAUDE.md

| Item do CLAUDE.md | O que a pesquisa achou | Fonte |
|---|---|---|
| "Gemma 4 31B" | Existe; Apache-2.0; 30,7B denso; sem entrada de áudio no 31B | [S21] |
| "Qwen3.6/3.8-27B" | Os dois existem, Apache-2.0; o 3.8 saiu em ~2026-08-14 com variante FP8 oficial | [S22, S23] |
| "Chatterbox Multilingual V3 pt-BR" | Existe pacote pt-BR dedicado (MIT), além do pt-PT | [S05] |
| "Mel-Band RoFormer vocals — MIT" | Tag MIT no HF; README vazio e dados não declarados; um terceiro diz CC-BY-NC-SA | [S38] |
| "pyannote Community-1 — CC-BY-4.0" | Confirmado; gated | [S45] |
| "Parakeet-TDT-0.6B-v3 — CC-BY-4.0" | Confirmado; o card avisa que o português de treino é europeu (não afeta o ASR de inglês) | [S40] |
| "emotion2vec — Verificar" | Licença própria "model-license", ainda não lida | [S50] |
| Hibiki-Zero na lista de não comerciais | Também não serve: só traduz para inglês | [S54] |
| IndexTTS2/2.5 | Também não serve: sem português | [S12] |
| AuK | Pesos MIT, mas encoder obrigatório não comercial (confirma o CLAUDE.md) | [S18] |

## Mudanças que não devem ser feitas antes de validação

1. **Trocar o TTS** antes do E4 (T1.5) com os pares cegos.
2. **Trocar o LLM de roteiro** antes do E2 (T1.3).
3. **Adotar qualquer peso não comercial** em produção sem a resposta do fundador à Q1.
4. **Mudar a ordem da Fase 2** antes do memorando da T1.6.
5. **Trocar a separação** por Bandit v2 ou SAM Audio antes do E5; o risco de vazamento e de canto só
   aparece em conteúdo real [S37].
6. **Trocar a diarização** antes do E6 com verdade de solo própria; benchmarks públicos não medem Short.
7. **Usar o Qwen3-Omni (ou qualquer modelo) para escolher estilo e medir emoção ao mesmo tempo.**
8. **Ajustar qualquer limiar** do crítico antes da T3.1 (rótulos por fala).
9. **Fazer LoRA (T3.3)** com dados de licença não verificada, nem com o Emilia original (CC-BY-NC) [S09].
10. **Lip-sync, clonagem do criador ou outros idiomas**: fora do escopo do CLAUDE.md.
11. **Subir qualquer coisa ao RunPod Serverless** antes do Portão 2 (Fase 4).
