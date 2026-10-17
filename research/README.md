# Pesquisa — Parte Um: auditoria e panorama tecnológico

Data: 2026-10-12. Escopo: auditar o repositório e o pipeline anterior, mapear a tecnologia disponível
e recomendar uma arquitetura inicial para dublagem en→pt-BR de Shorts, **toda self-hosted**. Nenhum
código de produção foi alterado. Decisões adotadas continuam indo para `docs/decisoes.md`; aqui ficam
evidência e propostas.

## Arquivos

| Entregável pedido | Arquivo |
|---|---|
| 1. Auditoria do código | [repository_audit.md](repository_audit.md) |
| 2. Mapa do pipeline atual | [repository_audit.md §3](repository_audit.md) |
| 3. Inventário de candidatos | [candidate_inventory.md](candidate_inventory.md) |
| 4. Shortlist por etapa | [candidate_inventory.md](candidate_inventory.md), "Shortlist" de cada seção |
| 5. Self-hosted × APIs × híbrido | [architecture_comparison.md §1](architecture_comparison.md) |
| 6. Modular × ponta a ponta × híbrido × projeto existente | [architecture_comparison.md §2](architecture_comparison.md) |
| 7. Licenças e uso comercial | [licensing_and_commercial_use.md](licensing_and_commercial_use.md) |
| 8. Gargalos de qualidade | [repository_audit.md §4.7](repository_audit.md) |
| 9. Incertezas e evidência faltante | [unresolved_questions.md](unresolved_questions.md) |
| 10. Plano de benchmark priorizado | [benchmark_plan.md](benchmark_plan.md) |
| 11. Arquitetura inicial recomendada | [architecture_comparison.md §3](architecture_comparison.md) |
| 12. O que não mudar antes de validar | [decision_log.md](decision_log.md), última seção |
| Fontes | [source_register.md](source_register.md) |

## Resumo

1. **O plano do CLAUDE.md está certo na arquitetura.** As falhas medidas no repo anterior vinham da
   unidade (segmento por pausa misturando três locutores num bloco de 10 s), da tradução sem contexto
   e do TTS com duração imposta (MOSS). O projeto novo troca as três. Nenhum S2ST aberto serve para
   en→pt-BR, e nenhum projeto aberto de dublagem é base melhor.
2. **Os rótulos da linha de base não dizem por que os 5 Shorts falharam.** Só há "não publicaria" e
   cinco rótulos `ok` repetidos de uma fala. A T1.6 (2×2) é o experimento mais valioso do plano; um
   quinto braço com roteiro escrito pelo fundador isolaria ainda melhor roteiro de voz.
3. **Nenhum TTS aberto com licença comercial e português tem controle explícito de duração.** A
   isocronia depende das variantes de roteiro, dos candidatos e de ±12% de stretch, como o plano
   prevê. A previsibilidade de duração pesa tanto quanto a naturalidade no bake-off.
4. **Há um terceiro candidato de TTS comercial que o plano não tem: VoxCPM2** (Apache-2.0, português,
   48 kHz, voice design e clonagem, LoRA barato). Proposta: bake-off com Qwen3-TTS, Chatterbox V3
   pt-BR (pacote dedicado, MIT, confirmado) e VoxCPM2.
5. **Os melhores TTS abertos no ranking cego são não comerciais** (Breeze TTS 2, Fish S2 Pro,
   Voxtral). Servem de teto de referência, não de candidato de produção.
6. **Separar "vocal" não é separar diálogo.** Modelos de separação cinematográfica (Bandit v2,
   CC BY-SA 4.0) separam fala, música e efeitos; vale testá-los contra o RoFormer vocals na T2.1.
7. **Tempo por palavra:** o Qwen3-ForcedAligner (Apache-2.0, com português) relata erro de 43 ms
   contra 133 ms do WhisperX e serve também para conferir o áudio dublado.
8. **Diarização:** Nemotron 3 Diarization (2026-09-23, OpenMDW, até 8 locutores) é desafiante novo do
   pyannote Community-1. Nenhum benchmark público mede Short; a T2.2 precisa de turnos anotados à mão.
9. **Roteiro:** Gemma 4 31B e Qwen3.8-27B existem, são Apache-2.0 e cabem em 48 GB quantizados.
   Não há avaliação pública en→pt-BR falado: decide a leitura cega da T1.3.
10. **Custo:** hipótese de ~US$ 0,03–0,08 de GPU por Short de 60 s em A40 Serverless, contra
    ~US$ 0,23–1,50 de API comercial segundo preços de terceiros. O custo dominante do self-hosting é
    engenharia, não GPU.

## Limitações

Sem GPU, sem escuta, sem números refeitos: a Parte Um usou registros do repo anterior, model cards,
artigos e páginas oficiais. Afirmações só com fonte secundária estão marcadas, e as de memória do
autor estão marcadas `[memória]` ou `[M]`.
