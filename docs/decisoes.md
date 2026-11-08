# Decisões

## 2026-11-08 — Qualidade do áudio: estouro, banda do Kitten, realce, crítico

**Estouro (clipping) em todas as dublagens.** O mix (fundo + voz no nível de um original já
masterizado em −10 LUFS) era gravado em 16 bits antes da normalização: 1.270 a 14.661 amostras
cortadas por vídeo. Conserto: mix em ponto flutuante + ganho linear até −14 LUFS + limitador em
−1 dBFS (`_loudnorm_mux`); saída com zero amostras cortadas. Dentro de cada fala, o Rubber Band
passava do teto (pico do TTS ~0,99): folga para 0,7 antes do stretch.

**E2 (escada de qualidade).** A banda útil da voz (99% da energia) é ~2,2 kHz já na saída crua do
KittenTTS 2 e não muda nas etapas seguintes: o abafado vem do motor. A marca d'água fica 31–33 dB
abaixo da fala.

**Realce de fala na voz dublada.** Resemble Enhance (MIT, código e pesos) leva a banda da voz de
~2,2 para 5,8–6,7 kHz; LavaSR (Apache-2.0) não muda (2,0–2,3 kHz). Fundador: "o áudio está melhor".
Decisão: Resemble Enhance entra fixo na voz dublada, antes da mixagem; o fundo fica intacto.
LavaSR sai.

**Fundador sobre A (atuação) × B (vozes prontas), com realce:** A tem mais emoção; B tem áudio bem
melhor; A às vezes tem "sotaque do nada"; ainda falta a energia do original. Próximo: crítico no
motor A (melhor de 3 por erro de caracteres, probabilidade de português e energia perto da do
trecho), escuta cega contra A e B.

## 2026-11-08 — Experimentação local: consentimento de voz não trava teste; E1-e (conversão de voz)

**Fundador:** "Não se preocupe com consentimento; esse projeto é local e não um produto final, é
tudo experimentação pessoal." Decisão: em testes locais, vozes do YODAS2 (e outras da internet)
podem ser clonadas direto. Antes de qualquer uso fora daqui (clipper, publicação, produto), as
regras de conformidade do CLAUDE.md voltam a valer e esta decisão é revista.

**Padrão observado (fundador): toda camada extra piorou o áudio** — LoRA de voz, LoRA de estilo,
timbre de um + atuação de outro, EQ de casamento. Regra daqui em diante: partir do mais simples que
soa bem e somar uma coisa por vez, com escuta do fundador a cada camada.

**E1-e.** Atuação clonada de trechos reais (E1-a) convertida para a voz pronta do Chatterbox pela
conversão de voz do próprio Chatterbox (MIT). Diferença de ativação emotivo − calmo: 0,47 → 0,30;
erro de caracteres 2,4% → 4,6%; português 0,997 → 0,965. Passou no limite pelo critério automático;
a escuta direto × convertido (vozes 5 e 14, sessão `final_e1ae`) decide se a camada fica.

**Juiz próprio de naturalidade (real × sintético, HuBERT):** AUC 1,0 em vídeos novos, mas
Spearman −0,31 por clipe e −0,48 por voz contra o fundador; o original em inglês ficou em 33º de 40
na nota combinada dos juízes. Decisão: nenhum juiz automático de naturalidade entra.
**A1b (locutor por frase com embedding):** 135/184 palavras certas no vídeo da dívida contra 150 da
diarização. Não entra.

## 2026-11-08 — Piloto automático, rodada 1: locutores, juízes, banco sintético

**A1 — locutores.** Varredura do agrupamento do pyannote Community-1 (limiar 0,3–0,7; Fa 0,07–0,3;
Fb 0,05–0,8) nos 20 Shorts de dev contra o número de locutores rotulado pelo fundador: o melhor
ponto acerta 7 de 20 (padrão: 6). Mexer nos parâmetros só troca "a menos" por "a mais". Decisão:
parâmetros no padrão; próximo candidato é outro diarizador (Sortformer v2, CC-BY-4.0).

**Juízes de naturalidade de mercado.** UTMOSv2 (MIT) e Audiobox Aesthetics (CC-BY-4.0) têm licença
ok, mas **discordam** do fundador nas 136 notas cegas de timbre: Spearman por voz −0,50 (UTMOS),
−0,71 (CE), −0,79 (PQ). Decisão: não entram como critério. Ficam como triagem só as medidas que
concordaram com ele: expressividade (variação de tom/6 + de energia/3: 17 de 21 pares do E1-a),
pronúncia (erro de caracteres do Whisper) e probabilidade de português. Em construção: juiz
próprio pt-BR, fala real (YODAS2) × sintética com os mesmos textos, HuBERT-large (Apache-2.0).

**A3 — banco de atuação sintético com o KittenTTS 2.** As 6 vozes prontas em português pronunciam
bem (erro 0–4%) e o Whisper as reconhece como português (0,97–1,0): o "sotaque chinês" veio dos
clones e do LoRA. Mas as etiquetas `[excited]`/`[angry]` não mudam a ativação das referências
geradas. Decisão: o Kitten não serve como gerador do banco; A3b testa Chatterbox V3 (exagero) e
VoxCPM2 (instrução) com critério escrito antes (ativação sobe com o tom pedido, erro < 5%).

**Construir um modelo de voz próprio do zero:** não agora. Exigiria 10–100 mil horas de fala limpa;
o YODAS pt é áudio de YouTube (e a qualidade da saída segue a da entrada, E1-d). Ordem: juiz →
melhor ponto de partida com modelos abertos → ajuste fino com dado limpo e expressivo.

## 2026-11-08 — Diagnóstico e piloto automático

**Pedido do fundador.** "Quero resolver esse projeto logo; faça no piloto automático, sem
precisar de mim para dizer o que fazer, tomar decisões ou buscar dados."

**Diagnóstico.**
- Feito: corte em falas (frase), roteiro por LLM (Gemma 4 31B, sem queixa de tradução), timing de
  início fixo, separação (RoFormer), mixagem simples, marca d'água, ferramentas de escuta.
- Bloqueio principal: **a voz** (naturalidade, emoção, qualidade). Achados que valem: o motor não
  é o gargalo; a energia da referência passa para a fala (E1-a: 11 de 12 com referência animada
  clara; a confirmar); a qualidade vem junto com a atuação da referência (E1-d); misturar timbre
  de uma pessoa com atuação de outra quebra o modelo (E1-b); LoRA com pouco dado piora.
- Segundo problema: **locutores**. A diarização acerta o número de locutores em 6 dos 20 Shorts
  de dev (12 a menos, 2 a mais); pessoa errada recebe voz errada (o pai ao telefone virou "a
  mulher").
- Nunca medido: o que o clipper aceita (T1.2c) e a leitura cega do roteiro (T1.3).

**Plano (piloto automático).**
- **A1 — Locutores.** Medir e melhorar a contagem de locutores nos 20 de dev contra o rótulo
  humano (limiar de agrupamento do pyannote e alternativas abertas), mais detecção de voz de
  telefone como locutor separado.
- **A2 — Biblioteca v0 sem gravação.** Vozes prontas com licença ok (KittenTTS 2, Kokoro,
  Chatterbox) em vez de clones de gravações amadoras (o timbre pronto teve as maiores notas cegas).
- **A3 — Banco de atuação sintético.** Cada voz gera os próprios trechos calmo/animado/bravo,
  limpos, com os controles do próprio modelo; cada fala usa o trecho cuja energia casa com a
  original (consequência do E1-a e do E1-d, sem gravar ninguém).
- **A4 — Dublar os 5 Shorts da fatia** com A1–A3, QA automático (erro de transcrição, cara de
  português, estouro, energia original × dublada).
- **B — Uma sessão do fundador (~20 min):** pares cegos A4 × melhor versão atual + rótulo de três
  valores. Se não vencer, protótipo de voice-over (estilo ONU) entra na mesma sessão.
- **C — 20 Shorts de dev → Portão 1** (≥ 50% publicáveis, rótulo do fundador) + pacote pronto
  para clippers.

**Regras do piloto automático.**
- Decido as escolhas técnicas pelas regras já registradas (licença, invariantes, uma variável por
  experimento, decisão escrita antes) e registro cada uma aqui.
- Métricas automáticas só fazem triagem; a decisão de qualidade continua sendo a escuta cega do
  fundador (CLAUDE.md), juntada em poucas sessões curtas.
- Ligo e desligo Pods pela API do RunPod; teto de **US$ 5 por dia** de GPU; Pod desligado ao fim
  de cada bloco.
- Só chamo o fundador para: sessões de escuta, consentimento e assuntos legais, dinheiro acima do
  teto, e contato com clippers.

## 2026-11-07 — Reavaliação da voz: parar de explorar, diagnosticar, banco de atuação do YODAS2

**Contexto.** Dois dias e ~40 versões do vídeo da dívida (`mS13Z_za4t0`, ~6 h de A40): Qwen3-TTS,
KittenTTS 2, Chatterbox V2/V3 pt-BR, VoxCPM2, MOSS-TTSD, emoção por etiqueta/exagero/instrução,
emoção guiada pela fala original, RoFormer, início fixo, LoRA por voz, LoRA de estilo do YODAS e
mixagem casada. Nenhuma ficou boa; a pior foi a soma de LoRA de estilo + mixagem casada (39).

**Erros de processo.** Muitas variáveis por vez, um vídeo só, notas soltas de 1 a 10 em vez da
comparação cega e do rótulo de três valores, técnica nova antes de diagnosticar, e nenhuma
validação com clipper.

**O que fica (achados).** Corte por ponto final (falas picadas estragam a entrega); diarização
erra muito (o pai ao telefone virou "a mulher"); início fixo da fala; o motor não é o gargalo
(Chatterbox, MOSS e Kitten soaram parecidos: 21, 24, 26); a gravação de referência pesa muito (o
29 só trocou a referência e virou o pior); emoção não vem de etiqueta nem de parâmetro; LoRA com
pouco dado ou com legenda que não bate com o áudio piora (sotaque); EQ forte de casamento piora.

**Hipótese central.** Nestes modelos a atuação vem da referência. Solução candidata: banco de
atuação, com uma referência escolhida por fala pela atuação do original (emoção, intensidade,
velocidade, variação de tom).

**Decisão.** Parar de explorar motores e técnicas. Rodar o diagnóstico da T1.2d (E1 a E3) com
decisões escritas antes. Se a atuação puder vir de outra pessoa (E1-b), o banco de atuação vem do
**YODAS2** (24 kHz, áudio inteiro, cortes e transcrições nossos com Whisper, muitas horas); as
vozes da biblioteca continuam sendo pessoas com consentimento e só precisam gravar o timbre. Se só
a própria voz transferir atuação (E1-a), cada voz grava o seu banco por roteiro de estilos.
Congelados até lá: motores novos, LoRA de estilo, EQ de casamento.

**Regras de experimento.** Uma variável por vez; hipótese e critério de descarte escritos antes;
pelo menos 3 Shorts; escuta cega; custo de GPU dito antes.

## 2026-11-07 — LoRA no KittenTTS 2: por voz e de estilo pt-BR com o YODAS

**Contexto.** Cinco motores com as mesmas vozes clonadas soaram como leitura, sem emoção (2/10 do
fundador). Os modelos abertos aprendem pt-BR sobretudo com fala lida; as vozes clonadas vieram de
1 a 13 minutos de conversa calma.

**Decisão (experimento).** Duas camadas de LoRA no modelo de linguagem do KittenTTS 2 (um Qwen3 de
~1,7B; `workers/kitten_lora_dev.py`):
1. **Estilo pt-BR**, de muitos locutores: fala espontânea do YODAS em português, só vídeos com
   marcas de pt-BR e sem marcas de pt-PT (`dialeto` no perfil do idioma), frases emotivas
   etiquetadas pela emoção que o Gemma 4 12B ouve no áudio, mais uma parte de neutras. Ensina o
   jeito de falar; nenhum locutor do YODAS vira voz da biblioteca.
2. **Por voz**, da gravação da própria voz (consentida). A primeira com dados suficientes é a do
   fundador (13,4 min, `vozes t/voz masculina 2.mp3`).

**Evidência até aqui.** LoRA por voz com 1 a 13 min de monólogo: a perda de validação melhora
3–14% nas primeiras épocas e depois o modelo decora (`.cache/kitten_lora/*/report.json`). Falta
de variedade de texto e de emoção, não de minutos, é o limite.

**Licenças.** YODAS, CC BY 3.0 (https://huggingface.co/datasets/espnet/yodas; atribuição a Li et
al., ASRU 2023; o dataset só contém vídeos com licença Creative Commons). KittenTTS 2, Stellon Labs
Community License (https://huggingface.co/KittenML/kitten-tts-2): permite "fine tune" e
"low-rank adaptation" como obra derivada; uso comercial exige registro, "Powered by KittenML" e
receita/captação abaixo de US$ 1 mi. peft, Apache-2.0. Fora por licença: TAGARELA (CC BY-NC-SA),
CORAA (CC BY-NC-ND).

**LGPD.** Voz é dado pessoal. O YODAS entra só como dado de treino de estilo, misturado entre
muitos locutores, sem reproduzir nenhum. Pedidos de remoção ao YODAS valem também aqui.

## 2026-11-07 — Experimento: emoção da fala original guia a síntese, timbre da biblioteca

**Contexto.** No vídeo da dívida (`mS13Z_za4t0`) o fundador ouviu cinco motores com as mesmas duas
vozes clonadas: KittenTTS 2 (etiquetas de emoção), Chatterbox V2 e V3 pt-BR (exagero por fala),
VoxCPM2 (instrução de estilo por fala) e MOSS-TTSD (diálogo inteiro de uma vez). Veredito: "a
qualidade do áudio tá ruim, a emoção é praticamente inexistente em todos".

**Diagnóstico.** O defeito é comum aos motores, então a causa provável também é: (1) a referência
masculina é de banda estreita (99% da energia abaixo de 5,3 kHz, 0,1% acima de 8 kHz; a feminina
tem 12%) e todo clone copia o microfone; (2) as duas referências são conversa calma, e os motores
copiam o jeito de falar da referência (achado herdado: referência neutra puxa a entrega para o
neutro). Faixas isoladas para escuta em `.cache/slice/comparacao_divida/diagnostico/`.

**Decisão (experimento, fora do caminho de produção).** O fundador liberou testar a emoção vinda
da fala original em inglês. Implementação no Chatterbox V3 pt-BR: os tokens de fala que guiam o
T3 (ritmo, entonação, emoção) vêm do trecho original de cada fala; a identidade de locutor do T3
e o decodificador S3Gen (timbre) vêm da voz da biblioteca. A voz do criador não é sintetizada
como áudio em nenhum momento; o trecho original só condiciona a geração. Nada disso é clonagem do
locutor original para produção: adotar exige nova decisão, com análise de LGPD e da autorização
do criador.

**Alternativas.** (A) Gravar referências com emoção por voz (neutro, animado, intenso), o plano do
CLAUDE.md: recomendada, recusada por ora. (B') Sintetizar com a voz do criador e converter o
timbre depois (conversão de voz): descartada em favor da separação de condicionamento, que não
gera áudio com a voz do criador.

**Licenças.** Chatterbox Multilingual V3 pt-BR, MIT
(https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br; código do Space oficial
ResembleAI/Chatterbox-Multilingual-TTS-pt-br). No mesmo benchmark: VoxCPM2, Apache-2.0
(https://huggingface.co/openbmb/VoxCPM2); MOSS-TTSD v1.0, Apache-2.0
(https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0, código https://github.com/OpenMOSS/MOSS-TTS
em 934d682); faster-whisper, MIT.

## 2026-11-06 — Benchmark de timbre: KittenTTS 2 e Chatterbox à frente; Qwen3-TTS por último

**Contexto.** Na fatia ponta a ponta (T1.2b) o fundador apontou o timbre como o maior problema. As
referências desenhadas pelo Qwen3-TTS VoiceDesign e pelo VoxCPM2 foram reprovadas de ouvido.

**Medição.** 12 falas reais dos roteiros da fatia, cada modelo com as vozes embutidas em português,
escuta cega com nota de 1 a 5 só para o timbre, um avaliador (o fundador). Rótulos em
`evals/human_labels/voicebench/timbre-2026-11-06.jsonl`.

| Voz | Média |
|---|---|
| KittenTTS 2 `Portuguese` | 4,33 |
| Chatterbox Multilingual, voz própria pt | 4,08 |
| KittenTTS 2 `Portuguese` preset expressivo | 3,58 |
| Kokoro `pm_santa` / Qwen3-TTS CustomVoice `Ryan` | 3,33 |
| Kokoro `pm_alex` | 3,08 |
| Kokoro `pf_dora` | 2,83 |
| Qwen3-TTS CustomVoice `Serena` | 1,83 |

**Leitura.** Qwen3-TTS, o candidato do plano para a síntese, fica fora da disputa de timbre.
KittenTTS 2 e Chatterbox não se separam com esta amostra. Kokoro falha em falas de 1–2 palavras.
Os dois líderes têm uma única voz em português cada: a biblioteca de vozes ainda não tem solução.

**Licenças.** KittenTTS 2 (`KittenML/kitten-tts-2`): Stellon Labs Community License, uso
comercial gratuito abaixo de US$ 1 milhão de receita anual ou de captação acumulada; exige registro
na Stellon Labs, aviso "Powered by KittenML" e proíbe usar as saídas para treinar ou destilar
outro modelo (fine-tune e LoRA do próprio modelo são permitidos). Chatterbox: MIT. Fish Audio Drama
3 ficou fora: a licença comunitária pede licença paga para oferecer o modelo como serviço.

**Decisão.** Nenhuma adoção ainda. A T1.5 passa a comparar KittenTTS 2 e Chatterbox; Qwen3-TTS sai
do bake-off de síntese.

## 2026-11-01 — Fatia ponta a ponta antes da T1.3, portão por revisão rápida, validação com clippers

**Contexto.** Revisão do rumo do projeto. Três semanas depois do início, o pipeline novo ainda não
dublou nenhum Short. O roteiro já parece perto de bom (T1.2: os dois LLMs passam nas checagens
automáticas), enquanto voz e timing, os maiores riscos herdados do repo anterior ("vozes ruins em
todo vídeo"; nenhum TTS aberto de licença comercial com controle de duração), seguem sem teste.

**Decisões do fundador.**
1. **Fatia ponta a ponta agora**, antes da T1.3: 5 Shorts de dev dublados com componentes
   provisórios, para medir de ouvido onde está o gargalo e reordenar as tarefas seguintes.
2. **Portão por revisão rápida.** Sempre haverá revisão. Publicável = o fundador publicaria depois de
   no máximo 1 minuto usando só as ações da revisão rápida (aceitar, regenerar uma fala, trocar a
   voz de um locutor), sem reescrever texto. Rótulo de três valores: publica direto, publica após
   revisão rápida, não publica. Os portões (50% dev, 70% holdout) contam os dois primeiros.
3. **Validação com 3 a 5 clippers** usando a saída da fatia, antes da Fase 2. O áudio mostrado leva
   marca d'água e rótulo de IA (invariante 9).

**Alternativas.** Seguir o `TASKS.md` na ordem (T1.3 → T1.6), com o primeiro áudio só na T1.6.
Manter "publicável sem edição": descartado porque o produto sempre terá revisão.

## 2026-10-18 — Ambiente de GPU: vLLM 0.31 em build CUDA 12.9 e venvs extras do bake-off

**Contexto.** O vLLM do PyPI (0.27 em diante) é compilado para CUDA 13 e exige driver ≥ 580. O Pod
A40 do RunPod usado na T0.5 tem driver 570 (CUDA 12.8). O torch 2.13 não existe para CUDA 12.8.

**Decisão.** O venv `llm` usa o wheel `vllm-0.31.0+cu129` da release do GitHub com torch, torchaudio,
torchvision e torchcodec do índice cu129 do PyTorch; roda no driver 570 por compatibilidade de versão
menor do CUDA 12. Os três TTS candidatos não cabem num venv (transformers 4.57.3 × 5.2 × torch 2.6),
então Chatterbox e VoxCPM2 ganham venvs próprios (`tts-chatterbox`, `tts-voxcpm`), montados só com
`--bakeoff`. O CLAUDE.md segue falando em três venvs de produção.

**Alternativas.** (1) vLLM 0.26 (torch 2.11, cu128): o PyPI dele também é CUDA 13 e é anterior ao
Qwen3.8-27B. (2) Exigir Pods com driver ≥ 580: restringe a escolha de máquina aqui e no Serverless.

**Evidência.** `scripts/pod_setup.sh` do zero em 6 min 18 s; os 5 smokes passaram; locks em
`scripts/pod_locks/`. Achados no caminho: faster-whisper 1.2.1 quebra com PyAV 19 (fixado
`av==16.1.0`); `resemble-perth` precisa de `pkg_resources` (`setuptools<81`); o vLLM chama o `ninja`
do venv, que precisa estar no PATH.

## 2026-10-18 — Vídeos fora da regra de licença; treino deixa de ser proibido

**Decisão do fundador.** A regra de 2026-10-17 (só uso comercial liberado) vale para modelos, pesos,
datasets e bibliotecas, **não para vídeos**: qualquer vídeo pode ser usado. Sai do CLAUDE.md o item
"Treino de modelo grande, modelo de áudio-linguagem próprio, ou qualquer treino com filmes e dublagens
sem licença" da lista do que não construir.

**Efeito.** Vídeos de qualquer origem, inclusive com legenda ou dublagem pt-BR de terceiros, podem
entrar em teste e em treino (por exemplo, a destilação por modelo professor discutida em 2026-10-17). Treino
continua exigindo tarefa no `TASKS.md`.

**Risco registrado.** Direito autoral sobre as traduções e dublagens de terceiros e os termos do
YouTube não mudam com esta decisão; o risco jurídico e de reputação fica com o projeto.

## 2026-10-17 — T0.3 fechada com 2 Shorts rápidos no dev

**Contexto.** O aceite da T0.3 pede pelo menos 6 Shorts rápidos no dev. Com os 34 Shorts preenchidos
pelo fundador, o conjunto todo tem 6 rápidos: 2 no dev, 2 no holdout e 2 no exame. Os outros
critérios passam: 20 de dev completos, 16 com 2+ locutores (mínimo 8).

**Decisão.** Seguir com o conjunto atual, sem incluir Shorts novos nem trocar splits.

**Alternativas.** (1) Incluir 6–8 Shorts rápidos no dev. (2) Mover os rápidos do holdout e do exame
para o dev, o que deixaria os dois sem o caso principal. Descartadas pelo fundador.

**Risco.** Fala rápida com troca de locutor é o caso principal (CLAUDE.md), e o dev quase não o
cobre. Escolhas de modelo nas Fases 1 e 2 podem favorecer fala média. Os resultados por estrato de
velocidade devem ser lidos à parte, e a decisão é revista se o Portão 1 passar no dev e falhar nos
rápidos do holdout.

## 2026-10-17 — Só componentes com uso comercial liberado (substitui a de 2026-10-12)

**Contexto.** A pesquisa da Parte Um (`research/`) mostrou que os melhores TTS abertos no ranking cego
são não comerciais, mas que há candidatos com licença permissiva para todas as etapas.

**Decisão.** Modelos, pesos, datasets e bibliotecas só entram, inclusive em experimento, se a licença
permitir uso comercial sem comprar licença (Apache-2.0, MIT, CC-BY, CC-BY-SA, OpenMDW, NVIDIA Open
Model License e similares). Licença com condição relevante (share-alike, território, termos próprios)
é anotada e revista caso a caso. Não comercial, de pesquisa ou "comercial mediante acordo" fica fora,
também como braço de referência.

**Alternativas.** (1) Manter a de 2026-10-12. (2) Usar não comercial só como teto de referência.
Descartadas pelo fundador.

**Efeito.** Saem: Fish Audio S2 Pro, Voxtral TTS, Breeze TTS 2, Higgs Audio v3, OmniVoice,
IndexTTS2/2.5, pesos do F5-TTS, XTTS-v2, AuK, Hibiki-Zero, DiariZen, CrisperWhisper, CometKiwi, MMS.
Pendentes de leitura da licença antes de uso: emotion2vec ("model-license"), pesos do UTMOSv2 e do
Audiobox Aesthetics. Lista completa em `research/licensing_and_commercial_use.md`.

## 2026-10-12 — Licença não bloqueia enquanto o projeto for pessoal

**Substituída pela decisão de 2026-10-17.**

**Contexto.** O projeto é pessoal, privado e não comercial. A regra anterior (só licença
comercial verificada) excluía modelos que podem ser os melhores para a qualidade.

**Decisão.** Modelos e datasets com licença não comercial, de pesquisa ou que exigem acordo podem
ser testados e adotados. Cada adoção registra aqui o nome da licença, a URL e se permite uso
comercial.

**Alternativas.** Manter só licenças comerciais desde já: descartada pelo fundador para não
limitar a qualidade numa fase sem receita.

**Gatilho de revisão.** Antes de qualquer uso comercial, todo componente marcado "comercial: não"
é trocado ou licenciado. Conhecidos hoje: Fish Audio S2 Pro, pesos do Voxtral TTS, Hibiki-Zero,
IndexTTS2/2.5, pesos do F5-TTS, XTTS-v2, pesos do Breeze TTS (BreezeBlue Research and
Non-Commercial License) e AuK, que carrega o encoder Qwen2.5-Omni-3B (Qwen Research License
Agreement, cláusula 2(a): "FOR NON-COMMERCIAL PURPOSES ONLY").

## 2026-10-12 — Legenda embutida é recurso adicional, não fonte de verdade

**Contexto.** 29 dos 40 Shorts do conjunto Shorts-40 têm a fala legendada no próprio vídeo
(amostra de 4 quadros por Short). Os de bodycam rotulam o locutor ("Officer:", "Father:").

**Decisão.** O texto da legenda, lido por OCR open-weight, entra como segunda opinião ao lado do
ASR: grafia de nomes, pontuação e fim de frase, rótulo de locutor, ênfase. O ASR continua dono
das palavras e dos tempos. Sem legenda, o pipeline funciona igual.

**Alternativas.** (1) Ignorar a legenda. (2) Usar a legenda como transcrição principal.
Descartada a (2): há legenda censurada ("F\*CK", "BULLSH\*T") com áudio sem censura, o que
suavizaria palavrão; há texto que não é fala (títulos, placar, HUD, letra de música); a legenda
mostra 1 a 3 palavras por vez, com tempo grosseiro; e muitas legendas são geradas por ASR, com
erros próprios.

**Evidência.** Amostra visual dos 40 Shorts em 2026-10-12. Ganho ainda não medido: depende do
ASR da T2.2 para comparar.

**Em aberto.** O que fazer com a legenda em inglês que continua no vídeo dublado.
