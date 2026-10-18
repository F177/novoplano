# Decisões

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
