# Registro de fontes

Toda afirmação externa dos arquivos de `research/` cita um ID daqui. Consulta feita em 2026-10-12.

**Tipo:** `P` = primária (model card, repositório, LICENSE, artigo dos autores, página de preço oficial);
`S` = secundária (blog, agregador, imprensa, review de terceiro, página de fornecedor concorrente);
`I` = interna (este repo ou o repo anterior). Afirmação apoiada só em `S` vale como "não verificada".

**Marca `[memória]`** nos outros arquivos: fato que vem do conhecimento prévio do autor, não conferido
nesta sessão. Precisa de checagem antes de virar decisão.

## Internas

| ID | Fonte | Tipo | O que sustenta |
|---|---|---|---|
| I01 | `CLAUDE.md`, `TASKS.md`, `docs/decisoes.md` deste repo | I | Decisões, invariantes, plano atual |
| I02 | `F177/novoaudio@6e56281`: `CLAUDE.md`, `TASKS.md` (T0.5–T0.36) | I | Histórico de experimentos e achados do pipeline anterior |
| I03 | `novoaudio/docs/moss_tts_investigation.md` | I | Causa raiz do loop do MOSS, piso de 3,2 s, curvas da T0.26 |
| I04 | `novoaudio/videos/dublados/*_traducao.json` (5 Shorts × 6 variantes) | I | Traduções e segmentos reais da linha de base |
| I05 | `evals/human_labels/en-pt-BR/*.jsonl` | I | Rótulos humanos da linha de base (0 de 5 publicáveis) |
| I06 | `evals/sets/shorts40.json` | I | Conjunto Shorts-40 e estado do preenchimento |
| I07 | Execução local em 2026-10-12: `pytest` e `ruff` nos dois repos | I | Estado dos testes |

## Síntese de fala (TTS)

| ID | Fonte | Tipo | O que sustenta |
|---|---|---|---|
| S01 | [Qwen3-TTS-12Hz-1.7B-Base (HF)](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | P | Apache-2.0; variantes Base/CustomVoice/VoiceDesign; 10 línguas com português; WER pt 1,526 e SIM pt 0,817 (autorrelato); sem parâmetro de duração; vLLM-Omni só offline |
| S02 | [Qwen3-TTS Technical Report, arXiv 2601.15621](https://arxiv.org/abs/2601.15621) | P | Arquitetura e avaliação (citado pelo card) |
| S03 | [Qwen3-TTS docs, línguas (mintlify)](https://www.mintlify.com/QwenLM/Qwen3-TTS/concepts/languages) | S | Lista pt-BR e pt-PT como variantes |
| S04 | [README do Chatterbox (espelho do GitHub)](https://cdn.jsdelivr.net/gh/resemble-ai/chatterbox@master/README.md) | P | Variantes (Turbo, Nano, Multilingual V3 0,5B), 23 línguas, pacotes pt-BR e pt-PT, PerTh, `exaggeration`/`cfg_weight` |
| S05 | [ResembleAI/Chatterbox-Multilingual-pt-br (HF)](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) | P | Licença MIT; fine-tune pt-BR do Chatterbox; sem números de avaliação |
| S06 | [Resemble: Chatterbox Multilingual v3](https://www.resemble.ai/resources/chatterbox-multilingual-v3-tts-with-embedded-watermarking-for-25-languages) | P | Lançamento em 2026-06-10; marca PerTh embutida |
| S07 | [openbmb/VoxCPM2 (HF)](https://huggingface.co/openbmb/VoxCPM2) | P | Apache-2.0; 2B; 30 línguas com português; saída 48 kHz; voice design, clonagem, LoRA com 5–10 min; RTF ~0,13 (Nano-vLLM, RTX 4090); ~8 GB |
| S08 | [k2-fsa/OmniVoice (HF)](https://huggingface.co/k2-fsa/OmniVoice) e [discussão de licença](https://huggingface.co/k2-fsa/OmniVoice/discussions/29) | P | Pesos CC-BY-NC por causa do Emilia; 600+ línguas; RTF 0,025 |
| S09 | [Emilia-Dataset (termos de acesso)](https://huggingface.co/datasets/amphion/Emilia-Dataset) e [arXiv 2501.15907](https://arxiv.org/abs/2501.15907) | P | Emilia = CC-BY-NC; Emilia-YODAS = CC-BY-4.0 |
| S10 | [fishaudio/s2-pro (HF, gated)](https://huggingface.co/fishaudio/s2-pro) e [espelho do repo](https://github.com/forkgitss/fishaudio-fish-speech) | P/S | Fish Audio Research License, uso não comercial (texto da licença não lido diretamente) |
| S11 | [SiliconANGLE: Voxtral TTS](https://siliconangle.com/2026/03/26/mistral-releases-open-weights-speaking-AI-model-voxtral-tts/) | S | 4B, 9 línguas com português, pesos CC BY-NC 4.0 |
| S12 | [IndexTTS 2.5, arXiv 2601.03888](https://arxiv.org/abs/2601.03888) e [IndexTTS2, arXiv 2506.21619](https://arxiv.org/abs/2506.21619) | P | Controle de duração por tokens (IndexTTS2); 2.5 cobre zh/en/ja/es, sem português |
| S13 | [nvidia/magpie_tts_multilingual_357m](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) e [cobertura da versão 364M](https://www.creativeainews.com/articles/magpie-tts-multilingual-voice-agents/) | P/S | NVIDIA Open Model License; pt-BR adicionado em 2026-08; clonagem removida, 5 vozes fixas |
| S14 | [Artificial Analysis Speech Arena](https://artificialanalysis.ai/text-to-speech/leaderboard) | S | Elo por preferência cega; 16 de 96 modelos com pesos abertos; avaliação aparentemente em inglês |
| S15 | [WaveSpeed: review do Breeze TTS 2](https://wavespeed.ai/blog/commercial-compliance/breeze-tts-2-review/) | S | Pesos com licença de pesquisa e não comercial; card marcado en/zh |
| S16 | [Higgs Audio v3 (cobertura)](https://www.creativeainews.com/articles/higgs-audio-v3-tts-4b-100-languages-voice-chat-2026/) | S | 4B, ~100 línguas, licença de pesquisa e não comercial |
| S17 | [stepfun-ai/Step-Audio-EditX (HF)](https://huggingface.co/stepfun-ai/Step-Audio-EditX) | P | Apache-2.0; zh/en/dialetos/ja/ko; edição de emoção e paralinguagem |
| S18 | [tencent/AuK (HF)](https://huggingface.co/tencent/AuK) e [README](https://raw.githubusercontent.com/Tencent-Hunyuan/AuK/main/README.md) | P | Pesos MIT, mas o encoder Qwen2.5-Omni-3B é baixado à parte |
| S19 | [Página de CosyVoice3 em tts.ai](https://tts.ai/voices/cosyvoice3/?lang=es) | S | Lista de 9 línguas sem português (fonte fraca) |
| S20 | [Seed-VC, arXiv 2411.09943](https://arxiv.org/abs/2411.09943) | P | VC zero-shot por difusão; licença GPL-3.0 relatada por espelhos |

## Roteiro e tradução

| ID | Fonte | Tipo | O que sustenta |
|---|---|---|---|
| S21 | [google/gemma-4-31B-it (HF)](https://huggingface.co/google/gemma-4-31B-it) | P | Apache-2.0; 30,7B denso; 256K; família E2B/E4B/12B/26B A4B/31B; 31B sem entrada de áudio |
| S22 | [Qwen3.6-27B (NGC)](https://catalog.ngc.nvidia.com/orgs/nim/teams/qwen/models/qwen3.6-27b) e [OpenRouter](https://openrouter.ai/qwen/qwen3.6-27b) | S | Apache-2.0; 27,78B; 2026-04 |
| S23 | [eWeek: Qwen3.8-27B sob Apache 2.0](https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/) | S | Lançado ~2026-08-14; ~55,6 GB em BF16; variante FP8 oficial |
| S24 | [TranslateGemma, arXiv 2601.09012](https://arxiv.org/abs/2601.09012) | P | MT especializado 4B/12B/27B; MetricX WMT24++ (27B: 3,09); licença Gemma |
| S25 | [Licença Tencent Hunyuan Community](https://canirun.ai/license/tencent-hunyuan-community/) | S | Exclui UE, Reino Unido e Coreia do Sul |
| S26 | [Helsinki-NLP/opus-mt-tc-big-en-pt (HF)](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt) | P | CC-BY-4.0; BLEU 50,4 no flores101 |
| S27 | [google/metricx-24-hybrid-xxl-v2p6 (HF)](https://huggingface.co/google/metricx-24-hybrid-xxl-v2p6) | P | Apache-2.0; modo QE sem referência; tamanhos large/xl/xxl |
| S28 | [Duration-based Translation com LLM, EMNLP 2025 demos](https://aclanthology.org/2025.emnlp-demos.37) | P | Contagem de fonemas prevista pela duração da fala fonte; até 24% mais sobreposição de fala |
| S29 | [Tam et al., isocronia em NMT, Interspeech 2022](https://www.isca-archive.org/interspeech_2022/tam22_interspeech.pdf) | P | Isocronia como tarefa de tradução; métrica de alinhamento de pausas |
| S30 | [EAMT 2026: expressões multipalavra em legendagem](https://aclanthology.org/2026.eamt-1.29/) | P | Métricas de n-grama não correlacionam com especialistas; juízes neurais e por LLM, sim |
| S31 | [Prosa: avaliação de LLMs em chats pt-BR, arXiv 2605.01630](https://arxiv.org/pdf/2605.01630) | P | Qwen3-235B aberto em 4º, atrás de três proprietários |
| S32 | [Virkar et al. (lista de trabalhos)](https://www.catalyzex.com/author/Yogesh%20Virkar) | S | Naturalidade e tradução pesam mais que isometria e lip-sync em dublagem |

## Separação, ASR, alinhamento, diarização

| ID | Fonte | Tipo | O que sustenta |
|---|---|---|---|
| S33 | [Bandit v2 (GitHub)](https://github.com/kwatcharasupat/bandit-v2), [pesos no Zenodo](https://zenodo.org/records/12701995), [DnR v3, arXiv 2407.07275](https://arxiv.org/abs/2407.07275) | P | Código Apache-2.0; pesos CC BY-SA 4.0; fala/música/efeitos; checkpoints por língua e multilíngue |
| S34 | [Facing the Music, arXiv 2408.03588](https://arxiv.org/abs/2408.03588) | P | Canto é um problema específico da separação de diálogo |
| S35 | [AV-CASS, CVPR 2026](https://arxiv.org/html/2603.26113v1) | P | MOS 4,13 em clipes reais contra 3,78 do BandIt e 2,55 do MRX; pesos não confirmados |
| S36 | [DnR-nonverbal, arXiv 2506.02499](https://arxiv.org/abs/2506.02499) | P | Riso e grito vão parar em "efeitos" nos modelos treinados no DnR |
| S37 | [Cinematic separation com ducking (ICML 2026 workshop)](https://mlforaudioworkshop.github.io/accepted_submissions_2026/CameraReadys%204-83/53/CameraReady/Cinematic_Source_Separation__ML4Audio___ICML_26_%20(4).pdf) | P | Dado sintético não reproduz o ducking de mixagem real |
| S38 | [KimberleyJSN/melbandroformer (HF)](https://huggingface.co/KimberleyJSN/melbandroformer) | P | Tag MIT; README vazio; dados de treino não declarados |
| S39 | [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio) e [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam-audio/main/LICENSE) | P | SAM License (royalty-free, sem exclusão comercial expressa, com usos proibidos); prompt de texto |
| S40 | [nvidia/parakeet-tdt-0.6b-v3 (HF)](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | P | CC-BY-4.0; 25 línguas; timestamps por palavra; WER médio 6,34%; ruído SNR 0 → 11,66% |
| S41 | [Open ASR Leaderboard, arXiv 2510.06961](https://arxiv.org/abs/2510.06961) | P | Encoders Conformer + decoder LLM lideram em WER; CTC/TDT muito mais rápidos |
| S42 | [Cohere Transcribe (AI Business)](https://aibusiness.com/language-models/cohere-transcribe-open-source-small-speech-model-edge-devices) e [The Decoder](https://the-decoder.com/cohere-releases-open-source-model-that-tops-speech-recognition-benchmarks/) | S | Apache-2.0; 2B; 14 línguas; WER médio 5,42% |
| S43 | [Qwen3-ASR, arXiv 2601.21337](https://arxiv.org/abs/2601.21337) e [Qwen3-ForcedAligner-0.6B (HF)](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | P | Apache-2.0; alinhador em 11 línguas com português; erro médio de timestamp 42,9 ms contra 133,2 ms do WhisperX (autorrelato) |
| S44 | [CrisperWhisper (GitHub)](https://github.com/nyrahealth/CrisperWhisper) e [arXiv 2408.16589](https://arxiv.org/abs/2408.16589) | P | Transcrição literal com hesitações; código MIT, pesos não comerciais |
| S45 | [pyannote/speaker-diarization-community-1 (HF)](https://huggingface.co/pyannote/speaker-diarization-community-1) | P | CC-BY-4.0, gated; DER contra 3.1 |
| S46 | [Benchmarking Diarization Models, arXiv 2509.26177](https://arxiv.org/abs/2509.26177) | P | DiariZen e Sortformer v2 são os melhores abertos; perda de fala é o erro mais comum |
| S47 | [Unite.AI: Nemotron 3 Diarization](https://www.unite.ai/nvidia-releases-nemotron-3-diarization-open-weight-speaker-model/) e [RuntimeWire](https://runtimewire.com/article/nvidia-nemotron-diarization-eight-speakers-open-weights) | S | 2026-09-23; OpenMDW 1.1 (comercial); até 8 locutores; ~100M; prévia gated "evaluation-only" segundo uma fonte |
| S48 | [LibriConvo, arXiv 2510.23320](https://arxiv.org/abs/2510.23320) | P | Sortformer 11,1% × pyannote 3.1 24,4% de DER em conversa simulada |
| S49 | [Kili: guia de diarização 2026](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026) | S | DiariZen CC-BY-NC; Sortformer limitado a 4 locutores |

## Percepção, ponta a ponta, mixagem, marca d'água, avaliação, infraestrutura

| ID | Fonte | Tipo | O que sustenta |
|---|---|---|---|
| S50 | [emotion2vec_plus_large (HF)](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | P | Licença "model-license" (própria, não lida); 9 classes |
| S51 | [Simon Willison: Qwen3-Omni](https://simonwillison.net/2025/Sep/22/qwen) | S | Qwen3-Omni-30B-A3B Instruct/Thinking/Captioner em Apache-2.0 |
| S52 | [WESR, arXiv 2601.04508](https://arxiv.org/abs/2601.04508) | P | Detecção de eventos vocais por palavra (riso, choro) |
| S53 | [LocalAI: classificação de áudio (CED)](https://localai.io/docs/features/audio-classification/) | S | Tagger AudioSet de 527 classes, pesos Apache-2.0 |
| S54 | [Hibiki-Zero (ICML 2026)](https://icml.cc/virtual/2026/poster/66094) e [guia Soniqo](https://soniqo.audio/pt/guides/audio-translate) | P/S | Só X→inglês (fr/es/pt/de); licença conflitante |
| S55 | [COMPASS: Benchmarking S2ST, arXiv 2606.03241](https://arxiv.org/abs/2606.03241) | P | Preditores de MOS isolados não previram a preferência dos ouvintes |
| S56 | [UniSS, arXiv 2509.21144](https://arxiv.org/abs/2509.21144) | P | S2ST expressiva unificada; pesos e línguas não confirmados |
| S57 | [Seamless, arXiv 2312.05187](https://arxiv.org/abs/2312.05187) | P | Linhagem SeamlessExpressive |
| S58 | [Comparativo de ferramentas abertas de dublagem 2026](https://videodubbing.com/blog/post/best-open-source-video-dubbing-tools-2026/) | S | pyVideoTrans GPL-3.0; VideoLingo Apache-2.0 sem multilocutor |
| S59 | [Perso.ai: preços de dublagem 2026](https://perso.ai/blog/ai-dubbing-pricing-2026-cost-breakdown-for-every-major-tool) | S | ElevenLabs Dubbing v1 US$ 0,33–0,50/min; v2 US$ 2,20/min (não confirmado na página oficial) |
| S60 | [Sync.so: YouTube auto-dubbing](https://sync.so/blog/youtube-auto-dubbing) | S | Expressive speech em 8 línguas, com português |
| S61 | [Signalsmith Stretch (GitHub)](https://github.com/Signalsmith-Audio/signalsmith-stretch) | P | MIT; correção de formante; melhor entre 0,75× e 1,5× |
| S62 | [Rubber Band Library](https://breakfastquay.com/rubberband/) | P | GPL-2.0+ ou licença comercial; preservação de formante |
| S63 | [facebookresearch/audioseal](https://github.com/facebookresearch/audioseal) e [arXiv 2401.17264](https://arxiv.org/abs/2401.17264) | P | MIT inclusive pesos; detecção localizada; 16 bits de mensagem |
| S64 | [P2Mark, arXiv 2504.05197](https://arxiv.org/abs/2504.05197) e [AudioMarkBench, arXiv 2406.06979](https://arxiv.org/abs/2406.06979) | P | Sob AAC: WavMark 1,00 × AudioSeal 0,63 em uma tabela; sem robustez a ruído gaussiano |
| S65 | [RunPod: preços](https://www.runpod.io/pricing) e [docs de cobrança Serverless](https://docs.runpod.io/serverless/pricing) | P | Serverless 48 GB: A40 US$ 1,22/h, L40S US$ 1,75/h; regras de cobrança (início, execução, ociosidade de 5 s) |
| S66 | [Licenças de lip-sync 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/) | S | LatentSync 1.6 Apache-2.0 (~18 GB); MuseTalk MIT; Wav2Lip proíbe uso comercial |
| S67 | [Light-ASD, arXiv 2303.04439](https://arxiv.org/abs/2303.04439) e [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet_ASD) | P | Detecção de locutor ativo; licenças não lidas |
| S68 | [From Speech-to-Speech Translation to Automatic Dubbing, arXiv 2001.06785](https://arxiv.org/abs/2001.06785) | P | Re-reverberação por estimativa de RT60 + RIR sintética |
| S69 | [Gencho, arXiv 2602.09233](https://arxiv.org/abs/2602.09233) e [AV-RIR, arXiv 2312.00834](https://arxiv.org/abs/2312.00834) | P | Estimativa de RIR a partir de fala reverberada; código não confirmado |
| S70 | [UTMOSv2 (GitHub)](https://github.com/sarulab-speech/UTMOSv2) | P | Código MIT; licença dos pesos não declarada separadamente |
| S71 | [Audiobox Aesthetics (GitHub)](https://github.com/facebookresearch/audiobox-aesthetics) | P | Maior parte CC-BY 4.0; licença do checkpoint não declarada |
