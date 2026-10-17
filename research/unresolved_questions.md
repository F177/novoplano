# Questões em aberto

## Decisões que são do fundador

| # | Pergunta | Por que importa | Onde entra |
|---|---|---|---|
| Q1 | ~~Produção só com licença comercial ou não comercial permitido?~~ **Resolvida em 2026-10-17:** só uso comercial liberado, também em experimento (`docs/decisoes.md`) | — | P2, E4 |
| Q2 | ~~Braço não comercial como teto de referência?~~ **Resolvida em 2026-10-17:** não | — | E4 |
| Q3 | Pode dublar os 20 Shorts de dev num serviço comercial uma vez, como referência? (~US$ 5–31) | Mede a distância até o topo; envia Shorts públicos a terceiro | E10 |
| Q4 | Vale escrever o roteiro ideal de 5 Shorts para o quinto braço da T1.6? | Separa roteiro de voz com custo de GPU quase zero | P9, E1 |
| Q5 | O limite de GPU de 48 GB vale também para o LLM de roteiro? | Um A100 80 GB Serverless (US$ 2,72/h [S65]) rodaria modelos maiores; o CLAUDE.md hoje veta só H100 e multi-GPU, mas fixa a "classe 48 GB" | E2 |
| Q6 | Qual o comportamento esperado para Shorts acima de 60 s? | O Shorts-40 tem um item de 174 s [I06]; custo e contexto escalam | T0.3, T2.9 |
| Q7 | O que fazer com a legenda em inglês queimada no vídeo dublado? | Já aberto em `docs/decisoes.md`; afeta a percepção de "dublagem profissional" | Fase 2 |

## Lacunas de evidência (precisam de medição própria)

1. **Qualidade de qualquer TTS aberto em pt-BR.** Não achei avaliação pública independente de pt-BR
   para Qwen3-TTS, Chatterbox V3 ou VoxCPM2. Os números de português do Qwen3-TTS são autorrelato [S01].
2. **Sotaque.** Qwen3-TTS lista pt-BR e pt-PT [S03], mas não diz qual sai por padrão nem como escolher.
   O MOSS derivava para pt-PT [I02]; é o primeiro teste de escuta do E4.
3. **"Qwen3 TTS" no arena com Elo 932** [S14]: não está claro se é o modelo aberto de 1,7B ou a API
   Flash. Sinal fraco de naturalidade baixa em inglês; não decide nada sobre pt-BR.
4. **Diarização em Short.** Nenhum benchmark de clipes de 10–60 s com troca rápida [S46, S49].
5. **Separação de diálogo em conteúdo real de rede social.** Os resultados do Bandit são em dado
   sintético ou filme [S33, S35]; o ducking de mixagem real derruba esses modelos [S37].
6. **Controle de ritmo sem controle de duração.** Quanto cada TTS deixa encurtar a fala por
   instrução ou parâmetro sem perder CER. Não há número publicado.
7. **Robustez da marca d'água ao AAC** [S64]: resultados contraditórios.
8. **Fine-tune do Qwen3-TTS Base em vozes próprias com controle por instrução** (como o CustomVoice):
   parece possível pelo card [S01], mas não verifiquei o script de fine-tune nesta sessão.
9. **Licença do emotion2vec** ("model-license") [S50] e dos pesos do UTMOSv2 e do Audiobox
   Aesthetics [S70, S71].
10. **Checkpoint público do Nemotron 3 Diarization**: uma fonte diz que a prévia é só para avaliação [S47].
11. **Preço oficial do ElevenLabs Dubbing**: só achei preços em páginas de terceiros [S59].
12. **Taxa de expansão en→pt-BR falado** (sílabas por segundo e quantas sílabas a mais o pt-BR
    precisa): não achei estudo; o próprio TTS escolhido vai medir.

## Riscos de produto vistos na pesquisa (fora do escopo técnico)

- **YouTube auto-dubbing com "expressive speech" já inclui português** [S60]. Se o criador original
  liga a dublagem automática no próprio canal, o clipper perde parte do motivo para repostar dublado.
  Vale acompanhar; não muda a Parte Dois.
- **Políticas de conteúdo sintético** do YouTube, Instagram e TikTok não foram pesquisadas.
