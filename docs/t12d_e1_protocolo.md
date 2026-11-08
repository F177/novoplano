# T1.2d — E1: a atuação da referência passa para a síntese?

Protocolo escrito em 2026-11-08, antes de rodar. Decisão de origem: `docs/decisoes.md`,
"Reavaliação da voz" (2026-11-07).

## Pergunta

Nos modelos zero-shot a referência traz timbre e atuação juntos. Se trocar só a atuação da
referência (calma × emotiva) muda a atuação da fala sintetizada, o caminho é um banco de atuação.

## Uma variável

Motor fixo: **Chatterbox Multilingual V3 pt-BR** (único ajustado para pt-BR e único com
condicionamento separado de timbre e atuação), parâmetros fixos (exaggeration 0,5, cfg_weight 0,5,
temperature 0,8), mesma semente por par. A única coisa que muda dentro de um par é o trecho de
referência: **calmo** ou **emotivo**.

## Material

- **Referências:** YODAS2 pt (CC BY 3.0), áudio verificado como português pelo Whisper (a legenda
  "pt" do YODAS às vezes é tradução de vídeo em outra língua), transcrição nossa. Para cada um de
  4 locutores: um trecho calmo e um emotivo do mesmo vídeo e da mesma voz (cosseno do embedding de
  locutor ≥ 0,75), 5–12 s. Emotivo: emoção ≠ neutra com intensidade ≥ 2 e energia/variação de tom
  acima da mediana do locutor; calmo: neutro, abaixo da mediana. Ouço cada par antes de usar.
- **Falas:** 6 falas pt-BR dos roteiros dos Shorts de dev (bronca, surpresa, empolgação, neutra,
  pergunta curta, fala longa).
- **E1-a:** clone do próprio trecho (timbre e atuação da mesma pessoa): 4 locutores × 6 falas ×
  {calmo, emotivo} = 48 clipes.
- **E1-b:** timbre da voz do fundador (`.cache/voz_m2`, consentida) + atuação do trecho do YODAS
  (tokens de condicionamento do T3), pelo mesmo código do experimento B: 4 × 6 × {calmo, emotivo}
  = 48 clipes. Nenhuma voz do YODAS vira voz da biblioteca nem sai daqui.

## Medida (decide)

Página cega em pares (mesma fala, mesma voz, calmo × emotivo, ordem sorteada): "qual soa mais
expressiva?" e, só no E1-b, "ainda é a voz do Felipe?" (sim/não para cada clipe).

- **E1-a passa** se o clipe da referência emotiva for escolhido como mais expressivo em ≥ 15 dos 20
  primeiros pares sem empate (teste do sinal, p ≈ 0,02).
- **E1-b passa** se cumprir o mesmo critério **e** ≥ 80% dos clipes emotivos ainda forem "a voz do
  Felipe".

Triagem automática (não decide): emoção pelo Gemma 4 12B, variação de tom e de energia, velocidade.

## O que cada resultado decide

| E1-a | E1-b | Caminho |
|---|---|---|
| passa | passa | banco de atuação do YODAS2; vozes da biblioteca gravam só timbre |
| passa | não | banco de atuação gravado por cada voz (roteiro de estilos) |
| não | — | o modelo não transfere atuação pela referência: rever (ajuste fino com dado expressivo, fala-para-fala, voice-over) |

## Custo previsto

Setup e dados: ~30 min de A40. Síntese: 96 clipes, ~5 min. Gemma: ~5 min. Escuta: ~20 min.

## Emendas durante a execução (2026-11-08)

- **Pares trocados antes da escuta**, como previsto: dos 4 pares escolhidos pela máquina, o
  fundador achou contraste claro só no par 0. A escolha automática (emoção do Gemma + ativação)
  não basta; o fundador escolheu 0, 5, 6, 10 e 14 entre 16 candidatos.
- **E1-b inválido, por método:** o condicionamento separado (timbre do fundador + tokens de
  atuação de outra pessoa) faz o Chatterbox V3 balbuciar fora do português: erro de caracteres
  49–60% e 34 de 60 clipes não reconhecidos como pt (E1-a: 2–4% e 4 de 60). Não testa a hipótese.
  Os vídeos 11, 12, 14, 18 e 22 de 2026-11-07 usaram o mesmo método.
- **Fundador tirou o próprio timbre do teste.** A escuta fica só no E1-a, sem o par 6 (referência
  ruidosa, 30% de erro): 24 pares, sessão `final_e1a`. Regra de decisão inalterada (≥ 15 de 20
  sem empate, ou o mesmo p com outro número de pares).

## Resultado do E1-a (2026-11-08)

Emotivo mais expressivo em 13 pares, calmo em 8, 3 empates: **inconclusivo** (p = 0,19). Por voz
(análise posterior, só hipótese): referência animada venceu 11 de 12 nas vozes 5 e 14; a triste
(voz 0) perdeu 4 a 0, o que também é transferência (tom baixo), mas a pergunta mede energia.
Observação do fundador: o clipe mais emotivo costuma ter pior qualidade de áudio.

## E1-d — atuação de um trecho, som de outro, mesma pessoa (escrito antes de rodar)

**Hipótese.** O Chatterbox pega a atuação no T3 e o som (timbre, ruído, compressão) no S3Gen. Se
o T3 ouvir o trecho emotivo e o S3Gen ouvir o trecho calmo e limpo da **mesma pessoa**, a fala
mantém a emoção e ganha qualidade. (O E1-b falhou por misturar duas pessoas.)

**Uma variável.** Mesmas vozes (0, 5, 10, 14), mesmas 6 falas, mesmos parâmetros, mesma semente
dentro do par. Só muda a referência do S3Gen: **inteira** (S3Gen do trecho emotivo, como no E1-a)
× **separada** (S3Gen do trecho calmo). 24 pares, sessão `final_e1d`.

**Perguntas por par:** qual tem melhor qualidade de áudio; qual é mais expressiva (ou igual).

**Decisão.** Passa se a separada ganhar em qualidade em ≥ 15 de 20 sem empate (mesmo p para
outro número) e a inteira **não** ganhar em expressividade pelo mesmo critério. Passou → banco
por voz = uma referência limpa (som) + trechos de atuação. Não passou → a sujeira vem com a
atuação; gravar atuação limpa.
