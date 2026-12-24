# Adaptívny systém prekladu reči v reálnom čase s riadením latencie, plne duplexným zvukom a režimom pre hybridnú učebňu (Bakalárska práca — FEI STU)

> **Kontext a štandardizácia dokumentu:** Táto dokumentácia tvorí úplný vedecko-inžiniersky podklad bakalárskej práce na **Ústave multimediálnych informačných a komunikačných technológií (ÚMIKT), Fakulta elektrotechniky a informatiky Slovenskej technickej univerzity v Bratislave (FEI STU)** v študijnom programe **Informačné a komunikačné technológie (B-IKT)** v spolupráci s **Laboratóriom hybridnej komunikácie (LHC)**. Formálne náležitosti vychádzajú z platnej metodiky záverečných prác FEI STU a **Opatrenia rektora STU č. 1/2024 – O**.

---

## Formálny spisový list a overené požiadavky FEI STU

| Parameter úpravy | Overená požiadavka FEI STU | Realizácia v šablóne (Príloha A) |
|---|---|---|
| **Okraje strany** | Ľavý a pravý **2,75 cm**; horný a dolný **3,00 cm** | `geometry{left=2.75cm,right=2.75cm,top=3.0cm,bottom=3.0cm}` |
| **Riadkovanie** | **1,25** (LaTeX) alebo **1,3** (Word) | `\setstretch{1.25}` (`setspace`) |
| **Písmo (Word / LaTeX)** | 12 pt pätkové / `lmodern` (UTF-8, `T1`) | `\documentclass[12pt,a4paper]{report}` |
| **Nadpisy (Word ekvivalent)** | Úroveň 1: **20 pt**, Úroveň 2: **16 pt**, Úroveň 3: **14 pt** | `titlesec` + `20/16/14 pt` mapovanie |
| **Rozsah textu** | **1 – 2 autorské hárky** (~20 – 40 normostrán čistého textu) | Plná štruktúra 6 odborných kapitol + 1 príloha |
| **Citačný štandard** | **STN ISO 690** | `biblatex` / `iso-numeric` s úplným bibliografickým záznamom |
| **Povinná príloha AI** | **Použitie nástrojov umelej inteligencie** hneď za *Literatúrou* | Samostatná nečíslovaná sekcia PO podľa *Opatrenia rektora č. 1/2024 – O* |
| **Jazyk práce** | Primárne slovenčina; anglický abstrakt a resumé | SK hlavný text + SK/EN abstrakt a kľúčové slová |

---

## Abstrakt (Slovenský)

Táto bakalárska práca sa zaoberá návrhom, matematickým modelovaním, implementáciou a experimentálnym overením adaptívneho systému prekladu hovorenej reči v reálnom čase (primárne v smere $EN \rightarrow SK$ a obojsmerne pre $EN, SK, CS, DE, FR$) zameraného na nasadenie v hybridnom akademickom prostredí (Laboratórium hybridnej komunikácie FEI STU). Práca rieši tri vzájomne previazané úzke miesta súčasných kaskádových systémov ($STT \rightarrow MT \rightarrow TTS$): (1) akustické skreslenie aliasingom a degradáciu presnosti rozpoznávania pri naivnom prevzorkovaní prehliadačového zvuku z $48\,\text{kHz}$ na $16\,\text{kHz}$, (2) rastúcu kumulatívnu frontu oneskorenia pri kolísavom pomere reálneho času ($\text{RTF} > 1$) a (3) elektroakustickú spätnú väzbu pri súčasnom snímaní a prehrávaní syntetizovaného prekladu. Na klientskej strane je navrhnutý a v `AudioWorklet` vlákne realizovaný bikvadratický dolnopriepustný Butterworthov filter 4. rádu (sklon $-24\,\text{dB/okt}$, $f_c = 7{,}2\,\text{kHz}$) so stavovým lineárnym prevzorkovačom a plne duplexným stavovým automatom podporujúcim režim slúchadiel/virtuálneho kábla, útlm mikrofónu počas syntézy (*echo-guard*, $g = 0{,}1$) a prerušenie syntézy hlasom rečníka (*barge-in*). Výpočtové jadro kombinuje detekciu hlasovej aktivity s hysterézou, inkrementálne potvrdzovanie hypotéz `LocalAgreement-n` založené na najdlhšom spoločnom prefixe ($\text{LCP}$), kvantizovaný strojový preklad `CTranslate2 INT8` (`Opus-MT`) a adaptívne prispôsobenie tempa reči na vstupe syntetizátora (`length_scale`) aj na strane fronty prehrávania (`SessionPlayback`, rozsah $1{,}00\times$ až $1{,}45\times$ so zachovaním základnej frekvencie $F_0$). Výsledky ablačných experimentov na procesoroch Apple M1 a grafickom akcelerátore NVIDIA Tesla T4 preukazujú mediánovú latenciu $0{,}751\text{–}0{,}792\,\text{s}$ ($p_{90} = 1{,}387\,\text{s}$, rast fronty $-0{,}05\,\text{s/min}$, $\text{WER} = 5{,}2\,\%$), identifikujú príčinu nestability pri príliš agresívnom inkrementálnom kroku ($\Delta t = 0{,}35\,\text{s} \Rightarrow +0{,}60\,\text{s/min}$) a kvantifikujú limit sériového zámku neuronálnej syntézy pre 12 poslucháčov a 4 paralelných rečníkov.

**Kľúčové slová:** preklad reči v reálnom čase, LocalAgreement, plný duplex, AudioWorklet, Butterworthov filter, CTranslate2, Piper VITS, OmniVoice, Laboratórium hybridnej komunikácie.

---

## Abstract (English)

This Bachelor's thesis addresses the design, mathematical modeling, implementation, and empirical evaluation of an adaptive real-time spoken-language translation system (primarily $EN \rightarrow SK$ and bidirectional across $EN, SK, CS, DE, FR$) tailored for hybrid lecture halls such as the Laboratory of Hybrid Communication at FEI STU. The work resolves three coupled bottlenecks of cascaded speech translation pipelines ($STT \rightarrow MT \rightarrow TTS$): (1) spectral aliasing and browser AGC degradation when capturing and downsampling microphone streams from $48\,\text{kHz}$ to $16\,\text{kHz}$, (2) unbounded playback queue drift whenever inference real-time factor briefly exceeds unity ($\text{RTF} > 1$), and (3) electroacoustic feedback during simultaneous capture and translated speech output. On the browser side, an isolated `AudioWorklet` processor implements a 4th-order Butterworth low-pass anti-aliasing filter ($-24\,\text{dB/oct}$, $f_c = 7.2\,\text{kHz}$), stateful continuous linear resampling, and a three-mode full-duplex finite-state machine supporting headphone/virtual-cable isolation, playback ducking ($g = 0.1$), and speaker barge-in interruption. The server-side pipeline integrates hysteresis voice activity detection, `LocalAgreement-n` longest-common-prefix hypothesis commitment, `CTranslate2 INT8` neural machine translation (`Opus-MT`), prosody cadence matching (`length_scale`), and pitch-preserving queue-backlog playback acceleration (`SessionPlayback`, $1.00\times\text{–}1.45\times$) alongside adaptive inference step-down. Experimental ablation and multi-room benchmarks on Apple M1 CPU and NVIDIA Tesla T4 GPU demonstrate $0.751\text{–}0.792\,\text{s}$ median latency ($p_{90} = 1.387\,\text{s}$, queue drift $-0.05\,\text{s/min}$, $\text{WER} = 5.2\%$), expose queue instability under overly small step intervals ($\Delta t = 0.35\,\text{s} \Rightarrow +0.60\,\text{s/min}$), and quantify serialization bottlenecks across 12-listener broadcasts and 4 concurrent speakers.

**Keywords:** real-time speech translation, LocalAgreement, full-duplex audio, AudioWorklet, Butterworth filter, CTranslate2, Piper VITS, OmniVoice, Hybrid Communication Laboratory.

---

## Zoznam skratiek a matematických symbolov

| Symbol / Skratka | Význam a jednotka / definícia |
|---|---|
| $f_s, f_t$ | Vstupná vzorkovacia frekvencia prehliadača ($44{,}1 / 48\,\text{kHz}$) a cieľová frekvencia ($16\,\text{kHz}$) |
| $f_c, f_N$ | Medzná frekvencia filtra ($7{,}2\,\text{kHz}$) a Nyquistova frekvencia ($8\,\text{kHz}$) |
| $H(z)$ | Diskrétna prenosová funkcia bikvadratického IIR filtra v Z-rovine |
| $x[n], y[n]$ | Vstupný a výstupný diskrétny PCM signál v čase $n$ |
| $E_{\text{RMS}}$ | Efektívna hodnota (Root Mean Square) amplitúdy zvukového rámca |
| $\text{LCP}(H_{k-1}, H_k)$ | Najdlhší spoločný tokenový prefix dvoch po sebe idúcich hypotéz STT |
| $\text{RTF}$ | Pomer reálneho času ($\text{RTF} = T_{\text{infer}} / T_{\text{audio}}$); stabilita vyžaduje $\text{RTF}_{\text{eff}} < 1$ |
| $r_{\text{play}}$ | Faktor rýchlosti prehrávania so zachovaním výšky tónu ($r_{\text{play}} \in [1{,}00;\, 1{,}45]$) |
| $\lambda_{\text{scale}}$ | Parametrické škálovanie dĺžky foném v VITS/Piper ($\lambda_{\text{scale}} \approx 1 / \rho_{\text{tempo}}$) |
| $p_{50}, p_{90}$ | Medián a 90. percentil rozdelenia koncovej latencie [s] |
| $\text{WER}$ | Chybovosť slov (*Word Error Rate*, $\frac{S + D + I}{N}$) [%] |
| $\text{chrF}$ | F-skóre na úrovni znakových n-gramov pre hodnotenie strojového prekladu |
| **LHC / ÚMIKT** | Laboratórium hybridnej komunikácie / Ústav multimediálnych IKT FEI STU |
| **VAD / STT / MT / TTS** | Detekcia hlasovej aktivity / Prepis reči / Strojový preklad / Syntéza reči |

---

## 1. Úvod a formálna špecifikácia problému

### 1.1 Motivácia a kontext nasadenia v LHC FEI STU

Súčasné vysokoškolské prednášky, medzinárodné konferencie a hybridné semináre vyžadujú prístupnosť hovoreného prejavu v reálnom čase pre rôznojazyčných účastníkov prítomných priamo v prednáškovej sále aj pripojených vzdialene cez videokonferenčné platformy (Zoom, Microsoft Teams, Google Meet). V podmienkach **Laboratória hybridnej komunikácie (LHC) na FEI STU** vzniká špecifická komunikačná topológia: prednášajúci hovorí plynulo v anglickom jazyku, zatiaľ čo časť publika v miestnosti sleduje prednášku so slúchadlami na mobilných zariadeniach (v slovenčine, češtine alebo nemčine) a vzdialení účastníci prijímajú preložený zvukový kanál priamo v konferenčnom prenose cez virtuálne zvukové rozhranie.

Komerčné cloudové tlmočnícke platformy tento problém riešia za cenu troch zásadných obmedzení: (i) odosielajú kompletnú surovú biometrickú zvukovú stopu prednášajúceho a poslucháčov na servery tretích strán mimo infraštruktúru univerzity, (ii) vyžadujú nepretržité širokopásmové pripojenie bez garancie lokálneho núdzového chodu pri výpadku siete a (iii) neposkytujú otvorenú, parametricky riaditeľnú orchestráciu latencie ani možnosť vedecky analyzovať vplyv jednotlivých krokov reťazca na výsledné oneskorenie. Cieľom tejto práce je preto navrhnúť a empiricky overiť **plne modulárny, lokálno-hybridný systém prekladu reči v reálnom čase**, ktorý je schopný fungovať autonómne na bežnom pracovnom notebooku (CPU / Apple Silicon MPS) aj na dedikovanom grafickom uzle (NVIDIA Tesla T4), s voliteľným záložným prepojením na moderné multimodálne API.

### 1.2 Formálna definícia problému a bilančná rovnica latencie

Nech je vstupom systému spojitý akustický rečový signál $s(t)$ rozdelený na sled postupných rečových segmentov alebo inkrementálnych okien $\{S_1, S_2, \dots, S_m\}$ so začiatkami reči v okamihoch $t_i^{\text{start}}$ a koncami v okamihoch $t_i^{\text{end}}$. Pre poslucháča je vnímané oneskorenie $i$-tého segmentu (*End-of-Speech to First-Translated-Audio Latency*, skrátene EoS-to-Audio) určené ako:

$$L_i = t_i^{\text{play\_start}} - t_i^{\text{end}} = T_{\text{VAD}, i} + T_{\text{net}, i} + T_{\text{STT}, i} + T_{\text{MT}, i} + T_{\text{TTS}, i} + T_{\text{queue}, i}$$

kde:
- $T_{\text{VAD}, i}$ je oneskorenie uzavretia okna (buď tichové oneskorenie konca pauzy $\tau_{\text{sil}}$, alebo doba čakania inkrementálnej dohody),
- $T_{\text{net}, i}$ predstavuje prenosovú réžiu WebSocket spojenia ($< 15\,\text{ms}$ v lokálnej sieti LAN LHC),
- $T_{\text{STT}, i}, T_{\text{MT}, i}, T_{\text{TTS}, i}$ sú časy dopredného výpočtu modulov rozpoznávania reči, strojového prekladu a hlasovej syntézy,
- $T_{\text{queue}, i}$ je čas čakania vygenerovaného zvukového klipu v prehrávacom fronte za predchádzajúcimi nevypočutými segmentmi.

Ak systém pracuje v inkrementálnom prúdovom režime, predchádzajúci preložený úsek môže začať hrať ešte pred $t_i^{\text{end}}$, takže efektívna latencia prvého slova je dokonca menšia než dĺžka vety. Naopak, pri dlhých prednáškach vzniká kritický jav **divergencie fronty**: ak je stredný čas syntézy a prehrávania preloženého ekvivalentu dlhší ako čas originálnej reči, člen $T_{\text{queue}, i}$ rastie neohraničene ako $O(i)$.

### 1.3 Výskumné otázky, hypotézy a ciele práce

Na základe analýzy úzkych miest stanovujeme tri výskumné otázky ($VO_1\text{–}VO_3$) a testovateľné inžinierske hypotézy ($H_1\text{–}H_3$):

1. **$VO_1$ (Kvalita snímania a inkrementálneho prepisu):** Ako ovplyvňuje prehliadačová úprava zvuku (`AGC / NS / AEC`) a krok inkrementálnej dohody `LocalAgreement` stabilitu prepisu ($\text{WER}$), latenciu a sklon fronty v reálnom čase?
   - *$H_1$:* Odstránenie agresívneho antialiasového skreslenia bikvadratickým Butterworthovým filtrom 4. rádu v kombinácii s dvojstupňovou dohodou `LocalAgreement-2` s primeraným krokom ($\Delta t \approx 0{,}5\text{–}0{,}8\,\text{s}$) udrží $\text{WER} \le 6\,\%$ a záporný rast fronty ($\le 0\,\text{s/min}$), zatiaľ čo príliš malý krok ($\Delta t = 0{,}35\,\text{s}$) vyvolá preťaženie autoregresívneho dekodéra Whisper a nárast fronty nad hranicu stability ($> +0{,}5\,\text{s/min}$).
2. **$VO_2$ (Ohraničenie fronty a plný duplex):** Dokáže kombinácia adaptívneho zrýchlenia prehrávania so zachovaním výšky tónu ($r_{\text{play}} \le 1{,}45$) a prispôsobenia tempa syntézy ($\lambda_{\text{scale}}$) eliminovať divergenciu fronty bez deformácie prozodickej kvality?
   - *$H_2$:* Dynamické riadenie rýchlosti `SessionPlayback` zníži koncovú latenciu $p_{90}$ a zabráni kumulácii fronty v 60-sekundovej aj dlhodobej prednáškovej záťaži pri zachovaní nulového prepisu vlastnej ozveny v plne duplexnom stave.
3. **$VO_3$ (Škálovateľnosť LHC Room Mode):** Aké sú výpočtové hranice viacposlucháčskeho a viacjazyčného režimu na dostupnom akademickom hardvéri (Tesla T4 vs. M1 CPU)?
   - *$H_3$:* Zdieľanie jedného STT prepisu a kešovanie MT+TTS na úrovni cieľových jazykov umožní obslúžiť tucty poslucháčov ($N = 12$) s nízkou sieťovou réžiou ($< 0{,}05\,\text{s}$), pričom hlavným úzkym miestom súbežnej komunikácie viacerých rečníkov sa stane serializovaný zámok neuronálneho TTS akcelerátora.

---

## 2. Matematicko-teoretický rozbor komponentov reťazca

### 2.1 Prenosové vlastnosti vstupného spracovania zvuku v prehliadači

Webové rozhranie `MediaDevices.getUserMedia` poskytuje v desktopových prehliadačoch Chromium a Firefox surový zvukový tok najčastejšie pri vzorkovacej frekvencii $f_s = 48\,000\,\text{Hz}$ (prípadne $44\,100\,\text{Hz}$). Modely rozpoznávania reči (Whisper, Parakeet, Silero VAD) však operujú striktne na vstupe s frekvenciou $f_t = 16\,000\,\text{Hz}$, kde Nyquistova hranica leží na $f_N = f_t / 2 = 8\,000\,\text{Hz}$.

Ak sa prevzorkovanie vykoná priamym riedením (*decimation*) alebo prostým priemerovaním bez spektrálneho obmedzenia, všetky frekvenčné zložky sykaviek a vysokofrekvenčného šumu v pásme $[f_N,\, f_s/2] = [8\,000,\, 24\,000]\,\text{Hz}$ sa vplyvom vzorkovacej vety zrkadlia (*aliasing*) do pásma reči $[0,\, 8\,000]\,\text{Hz}$ podľa vzťahu:

$$f_{\text{alias}}(f) = \left| f - k \cdot f_t \right|, \quad k \in \mathbb{Z}$$

Tento falošný spektrálny šum skresľuje Mel-spektrogramové príznaky (najmä vyššie pásma $4\text{–}8\,\text{kHz}$) a znižuje spoľahlivosť rozpoznávania spoluhlások (*s, z, š, ž, f*).

Preto je priamo v izolovanom audio vlákne (`AudioWorkletProcessor`, súbor `ui/live-speech/audio-processor.js`) implementovaný **dolnopriepustný Butterworthov filter 4. rádu** s maximálne plochou priepustnou charakteristikou (bez zvlnenia v rečovom pásme) a medznou frekvenciou $f_c = 7\,200\,\text{Hz}$ (ponecháva $800\,\text{Hz}$ prechodové pásmo do Nyquistovej hranice $8\,000\,\text{Hz}$):

$$|H_B(j\Omega)|^2 = \frac{1}{1 + \left(\frac{\Omega}{\Omega_c}\right)^{2N}}, \quad N = 4 \implies \text{sklon } -24\,\text{dB/okt}$$

Póly analógového prototypu 4. rádu na jednotkovej kružnici v ľavej polrovine s-roviny sú usporiadané v dvoch komplexne združených dvojiciach s uhlami $\theta_k = \frac{\pi}{2} + \frac{(2k-1)\pi}{8}$ pre $k \in \{1,2\}$, čo zodpovedá koeficientom tlmenia $1/Q_1 = 2\cos(3\pi/8) \approx 0{,}7654$ ($Q_1 \approx 0{,}5412$) a $1/Q_2 = 2\cos(\pi/8) \approx 1{,}8478$ ($Q_2 \approx 1{,}3066$). Aplikáciou **bilineárnej transformácie** s predskreslením (*frequency pre-warping*) $K = \tan\left(\pi \frac{f_c}{f_s}\right)$:

$$s = \frac{1 - z^{-1}}{K(1 + z^{-1})}$$

dostaneme kaskádu dvoch bikvadratických sekcií (*Direct Form I / II*) s diskrétnou prenosovou funkciou:

$$H(z) = \prod_{m=1}^{2} \frac{b_{0,m} + b_{1,m} z^{-1} + b_{2,m} z^{-2}}{1 + a_{1,m} z^{-1} + a_{2,m} z^{-2}}$$

kde koeficienty každej sekcie pre predskreslenú tangentu $K$ a kvalitu $Q_m$ sú:

$$\Delta_m = 1 + \frac{K}{Q_m} + K^2, \quad b_{0,m} = b_{2,m} = \frac{K^2}{\Delta_m}, \quad b_{1,m} = 2 b_{0,m}, \quad a_{1,m} = \frac{2(K^2 - 1)}{\Delta_m}, \quad a_{2,m} = \frac{1 - \frac{K}{Q_m} + K^2}{\Delta_m}$$

Filtrovaný signál následne prechádza **spojitým stavovým prevzorkovačom**, ktorý si medzi 128-vzorkovými kvantami (`render quantum`) uchováva neceločíselnú fázu $\phi \in [0, R)$, pričom krok $R = f_s / f_t$ (napr. $R = 3{,}0$ pre $48\,\text{kHz}$ alebo $R = 2{,}75625$ pre $44{,}1\,\text{kHz}$) zaručuje fázovú kontinuitu bez praskania na hraniciach blokov.

Súčasne s filtrovaním sa v `getUserMedia` potláča `autoGainControl: false` a `noiseSuppression: false` v situáciách priameho mikrofónu (a v plne duplexnom režime slúchadiel aj `echoCancellation: false`), pretože vstavané agresívne AGC v Chromium sťahuje zisk počas krátkych pauz a degraduje tiché koncové slabiky pred detektorom VAD.

### 2.2 Detekcia hlasovej aktivity (VAD) a ohraničenie segmentov

V akusticky nestabilnom prostredí učebne je nutné odlíšiť rečový signál od ustáleného šumu (projektor, klimatizácia, dozvuk sály). Použitá energetická metrika na rámci $k$ dĺžky $M$ vzoriek je definovaná ako:

$$E_{\text{RMS}}[k] = \sqrt{\frac{1}{M}\sum_{n=0}^{M-1} y_k[n]^2}$$

Čisté prahovanie $E_{\text{RMS}}[k] > \theta$ by však pri konštantnom šume s nulovou varianciou alebo pri krátkych spoluhláskových prestávkach v strede slova vyvolávalo kmitavé prepínanie (*chattering*). Systém preto uplatňuje dvojprúdovú stratégiu:
1. **Hysterézny energetický automat (`guards.py` + prehliadačový merací most):** Sleduje adaptívne dno šumu $\mu_{\text{noise}}$ exponenciálnym kĺzavým priemerom mimo reči a rozlišuje prah otvorenia $\theta_{\text{on}} = \max(\theta_{\min}, 2{,}5\,\mu_{\text{noise}}, 0{,}25\,E_{\text{peak}})$ a prah zatvorenia $\theta_{\text{off}} = 0{,}6\,\theta_{\text{on}}$, doplnený o minimálnu dobu doznievania (*hangover*) a maximálnu dĺžku segmentu ($T_{\max} \approx 2{,}8\text{–}3{,}2\,\text{s}$).
2. **Neuronálna brána Silero VAD (backend):** Pred samotným vyhodnotením `Whisper` modelu filtruje ne-rečové šumy pomocou ľahkej rekurentnej siete (LSTM) nad akustickými príznakmi a tým eliminuje známe halucinácie Whisperu pri tichu (*"Thanks for watching"*, *"Subtitles by..."*).

### 2.3 Matematický základ rozpoznávania reči: Whisper vs. CTC/TDT a príčina 30 s réžie

Prevod reči na text prebieha nad Mel-škálovaným logaritmickým spektrogramom (80 pásiem, $f_{\text{mel}} = 2595 \cdot \log_{10}(1 + f / 700)$, okno $25\,\text{ms}$, posun $10\,\text{ms}$). Každý blok dekódovania využíva mechanizmus mnohonásobnej pozornosti (*Multi-Head Scaled Dot-Product Attention*):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

Kľúčovou architektonickou príčinou rozdielov latencie medzi rodinou **Whisper** (enkóder-dekóder Transformer) a prúdovými modelmi (**Nemotron / Parakeet CTC/TDT / Voxtral**) je práca enkodéra:
- **Enkodér Whisper** očakáva konštantný vstupný tenzor reprezentujúci **$30\,\text{s}$ zvuku ($3000$ Mel rámcov)** bez ohľadu na to, či aktuálny úsek rečníka trvá $1{,}2\,\text{s}$ alebo $20\,\text{s}$. Kratší úsek sa dopĺňa nulami (*zero-padding*). Zložitostná náročnosť samopozornosti je $O(T_{\text{enc}}^2 \cdot d)$, čo znamená, že aj pri krátkej dvojsekundovej vete musí enkodér vykonať plný výpočet nad $1500$ komprimovanými časovými rámcami a následne dekodér autoregresívne generuje každý token po jednom ($\approx 30\text{–}50\,\text{ms/token}$ na CPU).
- **Modely CTC (*Connectionist Temporal Classification*) a TDT (*Token-and-Duration Transducer*)** naproti tomu vykonávajú dopredný prechod bez autoregresívneho čakania na jednotlivé výstupné znaky, prípadne umožňujú preskakovať viacero tichých akustických rámcov v jedinom kroku (`TDT duration prediction`), čím znižujú latenciu krátkych vstupov o rád.
- **Prúdové multimodálne LLM (Voxtral vLLM)** zachovávajú udržiavaný **KV-cache** stav medzi postupnými blokmi zvuku, vďaka čomu sa staršie kontextové okná neprepočítavajú od začiatku (meraná réžia prírastkového bloku $\approx 0{,}08\,\text{s}$ na GPU Tesla T4).

### 2.4 Inkrementálne potvrdzovanie hypotéz: `LocalAgreement-n` a `AlignAtt`

Aby systém nemusel čakať na úplnú pauzu na konci dlhého súvetia, využíva mechanizmus `LocalAgreement-n` (implementovaný na strane backendového jadra v `backend/stt/incremental.py` podľa prístupu *Whisper-Streaming*). V krokoch $\Delta t$ sa nad postupne rastúcim zvukovým kontextom $A_k$ generujú úplné textové hypotézy $H_k = (w_{k,1}, w_{k,2}, \dots, w_{k,|H_k|})$.

**Definícia (Stabilizačný operátor LCP):** Pre dvojicu po sebe idúcich normalizovaných hypotéz $H_{k-1}$ a $H_k$ (resp. posledných $n$ hypotéz pri $n \ge 2$) definujeme najdlhší spoločný prefix ako:

$$\text{LCP}(H_{k-1}, H_k) = (w_1, \dots, w_p), \quad p = \max \left\{ j \ge 0 \;\middle|\; \forall i \le j:\; \text{norm}(w_{k-1, i}) = \text{norm}(w_{k, i}) \right\}$$

Z takto potvrdeného prefixu sa odošlú do strojového prekladu MT iba novopotvrdené tokeny za posledným uvoľneným kurzorom $c_{k-1}$:

$$\Delta_{\text{commit}, k} = \text{LCP}(H_{k-1}, H_k)[c_{k-1} + 1 : p], \qquad c_k \leftarrow p$$

Keďže na okraji rečového okna býva posledné nedopovedané slovo foneticky neúplné, $\text{LCP}$ ho prirodzene nezahrnie do $p$, až kým nasledujúci krok $k+1$ nepotvrdí jeho znenie identicky.

```text
Algoritmus 1: Inkrementálny príjem a potvrdzovanie LocalAgreement-n
Vstup: prúd audio rámcov x, krok Δt, počet dohôd n ≥ 2, ochrana hranice B_end
Inicializácia: buffer B ← [], committed_tokens ← [], cursor ← 0, H_hist ← []

pre každý nový rámec dĺžky Δt v x urob:
    B ← B || x_new
    ak je detegovaná reč (Silero VAD) alebo |B| ≥ T_min potom:
        H_k ← STT_decode(B, prompt = committed_tokens[-K:])
        H_hist.append(tokenize_normalized(H_k))
        ak |H_hist| ≥ n potom:
            P ← LCP(H_hist[-n], ..., H_hist[-1])
            ak |P| > cursor potom:
                delta ← P[cursor : |P|]
                ak NOT trailing_incomplete_word(delta) potom:
                    cursor ← |P|
                    emit_to_MT_and_TTS(delta)
        ak |B| > T_context_max potom:
            trim_audio_before_timestamp(B, timestamp_of(committed_tokens[cursor]))
```

Doplnkovou metódou nižšej výpočtovej réžie je **`AlignAtt`**, ktorá nevyžaduje opakované zrovnávanie celého textového reťazca: priamo v posledných vrstvách krížovej pozornosti dekodéra (*cross-attention weights* $\alpha_{t, \tau}$) sleduje, či sa pozornosť aktuálne generovaného tokenu $y_t$ zameriava na posledné neuzavreté rámce zvuku ($\arg\max_\tau \alpha_{t,\tau} > T_{\text{frames}} - \delta$). Ak áno, dekódovanie sa okamžite zastaví pred vyslovením nestabilného okrajového slova.

### 2.5 Kvantizovaný strojový preklad (`CTranslate2 INT8`) a preklápacia stratégia

Textové delty $\Delta_{\text{commit}, k}$ smerujú do neuronálneho prekladača založeného na architektúre `MarianMT / Opus-MT` (`Helsinki-NLP/opus-mt-en-sk`, prípadne `NLLB-200`) konvertovaného do enginu `CTranslate2`. Pre zrýchlenie na CPU sa váhy tenzorov prevádzajú z 32-bitovej pohyblivej rádovej čiarky do symetrickej alebo afínnej **8-bitovej celočíselnej kvantizácie (`INT8`)**:

$$q = \text{round}\left(\frac{w}{s}\right) + z, \qquad s = \frac{w_{\max} - w_{\min}}{255}$$

Pre normované váhy v intervale $w \in [-1, 1]$ je krok kvantizácie $s \approx 0{,}00784$, čím maximálna chyba zaokrúhlenia jedného koeficientu nepresahuje $\pm 0{,}00392$. Vďaka štatistickému priemerovaniu cez milióny parametrov v maticových násobeniach (`GEMM`) ostáva zachovaná kvalita prekladu (`chrF` pokles pod $0{,}3$ bodu), pričom rýchlosť prekladu krátkych viet na bežnom CPU klesá na $\approx 0{,}07\text{–}0{,}10\,\text{s}$ a na GPU Tesla T4 na $\approx 0{,}07\,\text{s}$ oproti $0{,}51\text{–}0{,}59\,\text{s}$ pri neoptimalizovanom CPU volaní. Dekódovanie používa lúčové vyhľadávanie (*beam search*) s malou šírkou lúča ($b \in \{1, 2\}$), ktoré predchádza chamtivej lokálnej pasci pri skloňovaní slovenských pádov.

### 2.6 Syntéza reči: VITS/Piper oproti Flow-Matching (OmniVoice) a Zonos3

V záverečnom stupni reťazca ponúka systém dve zásadne odlišné generácie syntézy reči (TTS):

1. **Varianta A — VITS (`Piper` CPU, jednoprechodová nízkolatenčná syntéza):** Architektúra VITS (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*) spája variačný autoenkodér (VAE), normalizačné toky (*Normalizing Flows*), dynamické programovanie **Monotonic Alignment Search (MAS)** na párovanie foném a akustických rámcov bez externej anotácie dĺžok a adversariálny vokodér **HiFi-GAN**. Jej celková účelová funkcia optimalizuje:
   $$\mathcal{L}_{\text{VITS}} = \mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{KL}} + \mathcal{L}_{\text{dur}} + \mathcal{L}_{\text{adv}}(G, D) + \mathcal{L}_{\text{fm}}(G)$$
   Kľúčovým parametrom pre riadenie tempa reči je stochastický prediktor trvania foném násobený hyperparametrom $\lambda_{\text{scale}}$ (`length_scale`): zníženie $\lambda_{\text{scale}} < 1{,}0$ lineárne zrýchľuje dikciu syntetizovaného hlasu priamo v latentnej časovej osi bez potreby dodatočného časového rozťahovania výsledného PCM signálu. Výsledkom je extrémne nízky faktor reálneho času ($\text{RTF} \approx 0{,}04$ na CPU, latencia $\approx 0{,}10\text{–}0{,}13\,\text{s}$).

2. **Varianta B — Podmienený Flow-Matching / Difúzia (`OmniVoice`, `Zonos3` na GPU):** Moderné modely na klonovanie hlasu (*zero-shot voice cloning* z 5–15 sekundovej referencie) pracujú v spojitom priestore Mel-spektrogramov alebo diskrétnych zvukových tokenov učením vektorového poľa rýchlosti $v_\theta(x_t, t, c)$ pozdĺž lineárnej transportnej trajektórie $x_t = (1 - t) x_0 + t x_1$ medzi šumom $x_0 \sim \mathcal{N}(0, I)$ a cieľovým spektrom $x_1$:
   $$\frac{dx_t}{dt} = v_\theta(x_t, t, \text{text}, \text{ref\_audio}), \qquad t \in [0, 1]$$
   Numerická integrácia riešičom ODE v $K$ krokoch ($K = 16$ pre nízkolatenčný profil namiesto predvolených $32$) spôsobuje sekvenčnú závislosť krokov podľa Amdahlovho zákona: na M1 MPS dosahuje $\text{RTF} \approx 2{,}5$ (preto nie je použiteľná v reálnom čase na notebooku bez CUDA GPU), zatiaľ čo na GPU Tesla T4 dosahuje pre sekvenčného jedného rečníka $\text{RTF} \approx 0{,}32$ ($19{,}67\,\text{s}$ TTS pre $60{,}99\,\text{s}$ zvuku). V projekte bol zároveň empiricky odhalený a opravený jav zosilňujúcej degenerácie predikcie v modeli **Zonos3**, ktorý bez tvrdého ohraničenia parametra rozprávacej rýchlosti (`speaking_rate` clamping) pri dlhších vetách kolaboval.

### 2.7 Veta o stabilite fronty a matematický model adaptívneho dobiehania tempa

Pre dlhodobú prevádzku systému (napr. 90-minútová univerzitná prednáška) je nutné dokázať podmienku ohraničenosti oneskorenia fronty $T_{\text{queue}}(t)$.

**Veta (O stabilite prekladovej fronty):** Uvažujme reťazec produkujúci preložený zvukový tok s efektívnym výpočtovým pomerom $\text{RTF}_{\text{inf}} = T_{\text{compute}} / T_{\text{src}}$, pričom dĺžka preloženého textu v cieľovom jazyku má jazykový expanzný pomer $\gamma = T_{\text{tgt\_spoken}} / T_{\text{src}}$ (pre pár $EN \rightarrow SK$ platí typicky $\gamma \in [1{,}05;\, 1{,}22]$, keďže slovenčina má dlhšie flektívne koncovky a viacslabičné väzby). Ak poslucháč prehráva preložený zvuk rýchlosťou $r_{\text{play}} \ge 1$, potom je fronta prehrávania stabilná (t. j. $\lim_{t \to \infty} \mathbb{E}[T_{\text{queue}}(t)] < \infty$) práve vtedy, keď sú splnené obe podmienky:

1. **Výpočtová priepustnosť:** $\text{RTF}_{\text{inf}} < 1$ (inferencia stíha prítok reči),
2. **Prehrávacia priepustnosť:** $\frac{\gamma}{r_{\text{play}}} < 1 \iff r_{\text{play}} > \gamma$.

Ak pri pevnej rýchlosti $r_{\text{play}} = 1{,}0$ platí $\gamma = 1{,}15$, fronta narastá rýchlosťou $+0{,}15\,\text{s}$ za každú sekundu neprerušovanej reči ($+9\,\text{s/min}$)! Preto systém realizuje dvojvrstvový **adaptívny regulátor tempa**:
- **Predikčná úprava prozódiou (`pace_sync`):** Z reálnej rýchlosti rečníka v slovách za sekundu ($w_{\text{src}} = N_{\text{words}} / T_{\text{src}}$) voči konverzačnému základu $2{,}5\,\text{slova/s}$ odvodzuje pomer tempa $\rho = \text{clamp}(w_{\text{src}} / 2{,}5,\; 0{,}82,\; 1{,}25)$ a nastavuje $\lambda_{\text{scale}} = 1 / \rho$, čím znižuje pôvodný expanzný pomer $\gamma$ smerom k $1{,}0$.
- **Spätnoväzbová stupňovitá regulácia `SessionPlayback`:** Na základe okamžitého nahromadeného backlogu $B(t)$ vo fronte prehliadača sa aplikuje plynulé zrýchlenie *so zachovaním výšky hlasu* (`audio.preservesPitch = true`):

$$r_{\text{play}}(B) = \begin{cases} 1{,}00 & \text{ak } B < 1{,}0\,\text{s} \\ 1{,}15 & \text{ak } 1{,}0\,\text{s} \le B < 2{,}5\,\text{s} \\ 1{,}30 & \text{ak } 2{,}5\,\text{s} \le B < 4{,}0\,\text{s} \\ 1{,}45 & \text{ak } B \ge 4{,}0\,\text{s} \end{cases}$$

Akonáhle backlog presiahne tvrdý bezpečnostný rozpočet $B_{\max} = 10{,}0\,\text{s}$, systém frontu kontrolovane zastaví a na backend odošle signál adaptívneho kroku nadol (**RTF step-down**: prechod z *phrase* do rýchlejšieho profilu *agree* / z *OmniVoice* na *Piper*), namiesto toho, aby poslucháč počúval prejav s minútovým posunom.

---

## 3. Súčasný stav poznania a kritická analýza alternatív

V oblasti simultánneho strojového tlmočenia rozlišujeme tri hlavné architektonické paradigmy:

| Architektonický prístup | Zástupca / Technológia | Meraná / udávaná latencia | Podpora SK / CS (kvalita) | Lokalizácia & súkromie | Hlavný technický limit |
|---|---|---|---|---|---|
| **Kaskádový modulárny reťazec (táto práca)** | `Whisper/Parakeet` + `Opus-MT (CT2)` + `Piper/OmniVoice` | **$0{,}60\text{–}1{,}89\,\text{s}$** (M1 / T4) | Vysoká (`Opus-MT` + `Piper-SK`) | **100 % lokálne** + voliteľné API | Propagácia chyby STT $\rightarrow$ MT |
| **Jednovrstvový E2E AST model** | `Canary-1B-v2` (NVIDIA), `SeamlessM4T` | **$0{,}204\,\text{s}$** (`SK→EN` na T4) | Dobrá pre `EN↔CS/SK`, slabšia pre čistý `SK ASR` ($\text{WER}=36{,}36\,\%$) | Lokálne na GPU (1,84 GiB VRAM) | Chýba natívne prúdové inkrementálne okno pre SK výstup |
| **Natívny prúdový Speech-LLM** | `Voxtral` (vLLM), `Gemini Live API` | **$0{,}08\,\text{s}$ ASR** (T4 vLLM) | `Voxtral`: EN/DE výborné, **SK chýba**; `Gemini`: vyžaduje cloud | Voxtral lokálne GPU; Gemini iba cloud | Vysoké VRAM nároky ($> 16\,\text{GiB}$) / závislosť od internetu |

Kritická analýza ukazuje, že pre slovenské akademické prostredie FEI STU neexistuje v roku 2026 jediný monolitický end-to-end otvorený model, ktorý by súčasne zabezpečil nízkolatenčné prúdové rozpoznávanie aj prirodzenú syntézu v slovenčine na bežnom CPU. Preto je **hybridná adaptívna kaskáda s inteligentným smerovačom podľa detegovaného hardvéru** jedinou konštrukčne životaschopnou cestou.

---

## 4. Architektúra a realizácia navrhovaného systému

### 4.1 Jednorazová kalibrácia zariadenia a priamy štart do živej relácie

Pre praktické použitie v učebni je kľúčová ergonomická zásada *Zero-Friction Launch*:
- Pri **prvom otvorení** na novom počítači alebo pripojenom virtuálnom audiokábli aplikácia automaticky nasmeruje používateľa na konzolu kalibrácie (`/ui/models/models.html?onboarding=1`), ktorá zmeria dostupný hardvér (`CPU / Apple M1 MPS / NVIDIA CUDA`), spustí jedným kliknutím slučkový test latencie (`POST /api/pipeline/selftest` — zmeria skutočný čas $T_{\text{STT}}, T_{\text{MT}}, T_{\text{TTS}}$), ponúkne os-špecifický návod na virtuálny kábel (*BlackHole*, *VB-CABLE*, *PipeWire null-sink*) a otestuje zvolený zvukový výstup kalibračným tónom ($440/660\,\text{Hz}$ cez `HTMLAudioElement.setSinkId`).
- Úspešná kalibrácia zapíše podpis zariadenia (`bp.deviceCalibration.v1`) do `localStorage`. Pri **každom ďalšom spustení** systém obíde úvodnú stránku a otvorí priamo pracovnú obrazovku **Live Speech** (`/ui/live-speech/live.html`) s predvyplneným smerom ($EN \rightarrow SK$) a overeným výstupným zariadením.

![Topológia nasadenia pre LHC FEI STU](../visuals/lhc_hybrid_topology.svg)

### 4.2 Plne duplexný zvukový stavový automat (`Headphones`, `Echo Guard`, `Barge-in`)

Pri prevádzke na reproduktoroch bez slúchadiel hrozí akustická slučka (*syntetizovaný slovenský výstup $\rightarrow$ mikrofón $\rightarrow$ falošný prepis*). Systém preto implementuje trojrežimový stavový automat synchronizovaný medzi prehliadačovým `AudioWorklet` vláknom (`postMessage({ type: 'duplex_gate', gain })`) a serverovým WebSocket spojom (`type: 'duplex_state'`):

```text
                       [ IDLE / LISTENING ]
                     (duplex_gate gain = 1.0)
                      /          |          \
     režim=headphones/           |           \režim=barge_in &
    (izolované audio)            |            E_RMS(mic) > 0.035 (počas TTS)
                    /   režim=duck_during_tts \
                   v    & event=tts_play_start v
     [ FULL DUPLEX ]         [ ECHO GUARD ]         [ BARGE-IN INTERRUPT ]
     (súbežné STT + TTS)     (gain ← 0.1 + flush)   (playback.interrupt() → okamžité
                              po tts_ended → 1.0)    zastavenie syntézy + návrat do LISTENING)
```

Okrem toho sa v `room.html` a `listen.html` uplatňuje časovo zarovnané sekvenčné plánovanie WebAudio zdrojov (`nextPlayAt = Math.max(ctx.currentTime, nextPlayAt)`), čím sa vylučuje prekrývanie viet pri rýchlej kadencii viacerých rečníkov. Pri manuálnom zastavení mikrofónu odošle klient riadiacu správu `{ type: 'flush' }`, ktorá okamžite spracuje poslednú rozohranú časť vety ($\ge 0{,}1\,\text{s}$) namiesto čakania na limit ticha, a všetky WebSocket cesty (`/ws`, `/ws/listen`, `/ws/room`) vyžadujú autentifikáciu krátkodobým hosťovským JWT tokenom z `/api/guest`.

### 4.3 Multi-jazyková architektúra LHC Room Mode a správa zdrojov

Režim sály (`/ws/listen`, `/ws/room`) pracuje podľa vzoru **1× STT $\rightarrow$ N× (MT + TTS) podľa unikátnych cieľových jazykov** (`transcribeSpeechSegment` je volaný raz na jeden rečový úsek rečníka). Ak je v sále 60 poslucháčov a používajú spolu 3 cieľové jazyky (`sk`, `de`, `fr`), server vykoná rozpoznávanie len 1-krát a preklad s TTS len 3-krát (nie 60-krát), pričom výsledný binárny rámec WAV rozošle skupinám asynchrónne s izolovanou časovou bránou (`3 s send timeout`), takže jeden pomalý mobilný klient na slabom Wi-Fi nikdy nezablokuje ostatných poslucháčov. Pre zachovanie prehľadnosti v prednáškovej sále používa rozhranie jednotný vizuálny systém (`DESIGN.md`: akcent FEI Navy `#0A1C4F` a Lingonberry `#C41E3A` na neutrálnom kamennom podklade `#FAFAF9`).

---

## 5. Experimentálne výsledky a kritické vyhodnotenie

Všetky údaje v tejto kapitole pochádzajú priamo z reprodukovateľných záznamov meraní uložených v adresári `documentation/evidence/` a `bench/results/`.

### 5.1 Ablačná štúdia stratégie delenia a kroku dohody (`2026-11-15`)

Cieľom experimentu bolo zmerať vplyv veľkosti kroku $\Delta t$, čakacej ochrany (*wait*) a orezávania krížovou koreláciou (*guard_xf*) na koncovú latenciu, chybovosť prepisu ($\text{WER}$) a sklon rastu fronty na lokálnom CPU (akceptačná brána: $\text{rast fronty} \le +0{,}50\,\text{s/min}$):

| Variant konfigurácie | Medián latencie ($p_{50}$) [s] | 90. percentil ($p_{90}$) [s] | Sklon fronty [s/min] | $\text{WER}$ [%] | Dokončené vety | Verdikt brány |
|---|---|---|---|---|---|---|
| **`A_baseline`** (základ) | $0{,}751$ | $1{,}802$ | $-0{,}33$ | $5{,}2\,\%$ | $21/21$ | **PASS** |
| **`B_guard_xf`** (ochrana prekryvu) | $1{,}073$ | $1{,}573$ | $-0{,}13$ | $5{,}2\,\%$ | $22/22$ | **PASS** |
| **`C_step035`** (agresívny krok $\Delta t = 0{,}35\,\text{s}$) | $0{,}528$ | $1{,}500$ | **$+0{,}60$** | $4{,}2\,\%$ | $22/22$ | **FAIL** ($> 0{,}50$) |
| **`D_wait05`** (čakanie $0{,}5\,\text{s}$) | $0{,}792$ | **$1{,}387$** | **$-0{,}05$** | $5{,}2\,\%$ | $27/27$ | **PASS (odporúčaný)** |

**Dôležité negatívne zistenie (`C_step035`):** Zníženie kroku inkrementálneho vyhodnocovania na $\Delta t = 0{,}35\,\text{s}$ síce znížilo surový medián prvého výstupu na $0{,}528\,\text{s}$ a $\text{WER}$ na $4{,}2\,\%$, ale takmer trojnásobilo frekvenciu plných 30-sekundových prechodov enkodéra Whisper. Výpočtový čas prekročil rýchlosť reči a fronta rástla tempom **$+0{,}60\,\text{s/min}$** (po 10 minútach prednášky by vzniklo vyše 6-sekundové neakceptovateľné oneskorenie). Naopak variant **`D_wait05`** dosiahol najnižší horný kvantil $p_{90} = 1{,}387\,\text{s}$ pri prakticky nulovom sklone fronty ($-0{,}05\,\text{s/min}$).

![Rozklad latencie kaskádového reťazca](../visuals/pipeline_latency_budget.svg)

### 5.2 Overenie adaptívneho zrýchlenia fronty (`route_nemotron_en_sk_real_speech_mac.json`)

Na súbore reálnej anglickej reči ($N = 26$ segmentov v priebehu $60\,\text{s}$, CPU Apple Silicon, trasa Nemotron/STT $\rightarrow$ Opus-MT $\rightarrow$ Piper SK) sme porovnali pevné prehrávanie ($1{,}00\times$ a $1{,}25\times$) s naším adaptívnym regulátorom `SessionPlayback`:

| Režim rýchlosti prehrávania | $p_{50}$ [s] | $p_{90}$ [s] | Max [s] | Koncové oneskorenie [s] | Kumulatívny posun [s] |
|---|---|---|---|---|---|
| Pevná rýchlosť $1{,}00\times$ | $1{,}098$ | $2{,}263$ | $2{,}627$ | $1{,}94$ | $+0{,}288$ |
| Adaptívny regulátor ($1{,}00\text{–}1{,}45\times$) | $1{,}098$ | $2{,}174$ | $2{,}511$ | **$1{,}67$** | redukovaný |
| Pevné zrýchlenie $1{,}25\times$ | **$0{,}553$** | **$1{,}699$** | **$2{,}032$** | $1{,}38$ | $-0{,}15$ (rýchle dobiehanie) |

Adaptívny režim zachováva prirodzenú rýchlosť $1{,}00\times$ v pokojových úsekoch (rovnaký medián $1{,}098\,\text{s}$ bez pocitu zrýchleného hlasu) a aktivuje zvýšené tempo výlučne v záťažových špičkách, čím znižuje koncové oneskorenie z $1{,}94\,\text{s}$ na $1{,}67\,\text{s}$ a zráža $p_{90}$ pod $2{,}18\,\text{s}$.

### 5.3 Multi-poslucháčske merania LHC Room Mode a saturácia TTS na GPU Tesla T4

Merania z testovacích relácií `room_test_t4_v3.json` (2026-11-10) a `room_mode.json` (2026-12-01) na grafickej karte NVIDIA Tesla T4 ($16\,\text{GiB}$ VRAM) odhalili zásadný rozdiel medzi sieťovým distribuovaním (*fan-out*) a súbežnou syntézou viacerých hlasov:

| Scenár / Konfigurácia (Tesla T4) | Popis záťaže | Medián / celková latencia | $p_{90}$ [s] | Kritické úzke miesto |
|---|---|---|---|---|
| Základný 1-na-1 (`baseline`) | 1 rečník $\rightarrow$ 1 poslucháč | $1{,}97\,\text{s}$ | $3{,}04\,\text{s}$ | Štandardná referencia |
| `room3` (CPU MT) | 3 jazyky, MT na CPU | $6{,}96\,\text{s}$ | $8{,}14\,\text{s}$ | MT na CPU trvá $0{,}51\text{–}0{,}59\,\text{s}$ |
| **`room3_mtgpu`** (GPU MT) | 3 jazyky, MT na T4 GPU | **$4{,}00\,\text{s}$** | **$5{,}32\,\text{s}$** | Presun MT na GPU skrátil MT na **$0{,}07\,\text{s}$** |
| **`room12`** (12 poslucháčov) | 12 klientov (`fr, de, sk`) | $7{,}23\,\text{s}$ | $8{,}16\,\text{s}$ | Sieťový broadcast: **$0{,}03\,\text{s}$**, **0 chýb** |
| `OmniVoice` 1 rečník (`EN→CS`) | $60{,}99\,\text{s}$ reči ($20$ blokov) | $21{,}22\,\text{s}$ spolu | — | $\text{MT}=1{,}54\,\text{s}$, $\text{TTS}=19{,}67\,\text{s}$ ($\text{RTF}=0{,}32$) |
| **`OmniVoice` 4 súbežní rečníci** | 4× paralelné prúdy naraz | **$85{,}03\,\text{s}$ wall** | — | **Serializovaný GPU zámok TTS** ($20{,}07+22{,}22+20{,}13+22{,}51=84{,}93\,\text{s}$) |

Tieto výsledky empiricky dokazujú, že zatiaľ čo **počet poslucháčov v sále škáluje takmer bez réžie** ($0{,}03\,\text{s}$ pre 12 WS klientov vďaka zdieľaniu preložených klipov na jazyk), nasadenie difúznej syntézy (`OmniVoice`) pri **viacerých súbežne hovoriacich účastníkoch** naráža na globálny serializačný zámok modelu ($\text{RTF}_{\text{wall}} = 85{,}03 / 60{,}99 \approx 1{,}39 > 1$). Pri súbežnej diskusii v režime *Room* je preto architektonicky nevyhnutné prepnúť TTS na paralelizovateľný ľahký engine **Piper VITS** ($\text{RTF} = 0{,}04$) alebo alokovať samostatné inštancie TTS na každý rečnícky kanál.

### 5.4 Porovnanie end-to-end modelu Canary-1B-v2 (`kaggle-canary-2026-11-03.json`)

Na rovnakej GPU Tesla T4 ($1{,}842\,\text{GiB}$ alokovanej VRAM) sme overili model `nvidia/canary-1b-v2`:
- **EN ASR:** $0{,}258\,\text{s}$ ($\text{RTF}=0{,}036$, $\text{WER}=5{,}88\,\%$),
- **CS ASR:** $0{,}226\,\text{s}$ ($\text{RTF}=0{,}040$, $\text{WER}=28{,}57\,\%$),
- **SK $\rightarrow$ EN AST (priamy preklad reči):** $0{,}204\,\text{s}$ ($\text{RTF}=0{,}029$),
- **SK ASR (studený štart):** $4{,}605\,\text{s}$ ($\text{RTF}=0{,}658$, **$\text{WER}=36{,}36\,\%$**).

Nízka presnosť čistého slovenského rozpoznávania na Canary ($36{,}36\,\%$ WER) potvrdzuje správnosť nášho rozhodnutia ponechať hlavnú prednáškovú trasu $EN \rightarrow SK$ postavenú na anglickom rozpoznávaní ($5{,}2\text{–}5{,}88\,\%$ WER) + špecializovanom neurálnom prekladači `Opus-MT`, kým slovenský ASR smer zostáva označený ako experimentálny.

### 5.5 Ohrozenia validity experimentov (Threats to Validity)

1. *Interná validita:* Časť porovnaní bola vykonaná na rozdielnych výpočtových platformách (M1 CPU vs. cloudová Tesla T4 v Kaggle); preto latencie nie sú priamo krížovo porovnávané ako jeden hardvér, ale vždy v rámci danej platformy a konštantného referenčného zvukového vstupu.
2. *Externá validita:* Korpus `route_nemotron_en_sk` a ablačné sady `A–D` obsahujú čistú predčítanú reč; akustický šum reálnej plnej učebne FEI STU s dozvukom $RT_{60} > 0{,}6\,\text{s}$ môže posunúť ideálnu hodnotu prahu VAD $\theta_{\text{RMS}}$ smerom nahor (preto má používateľ k dispozícii priamu živú kalibráciu v rozhraní *Settings*).
3. *Konštruktová validita:* Hoci $\text{WER}$ a $\text{chrF}$ presne zachytávajú lexikálnu a tvaroslovnú zhodu, subjektívnu počúvateľnosť klonovaných hlasov (`OmniVoice` vs. `Piper`) je nutné v nadväzujúcej práci doplniť o riadené posluchové testy **MOS (*Mean Opinion Score*)** s rodenými hovoriacimi slovenčiny.

---

## 6. Záver a prínosy práce

V tejto bakalárskej práci bol navrhnutý, matematicky zdôvodnený a kompletne zrealizovaný adaptívny systém prekladu reči v reálnom čase pripravený pre prevádzku v hybridnom prostredí Laboratória hybridnej komunikácie FEI STU. Medzi hlavné technické a vedecké prínosy patria:
1. **Bezpečný vstupný akustický reťazec:** Eliminácia aliasingu v prehliadači pomocou bikvadratického Butterworthovho filtra 4. rádu v `AudioWorklet` vlákne so stavovým prevzorkovaním do $16\,\text{kHz}$ a potlačením rušivej úpravy zisku AGC.
2. **Plne duplexné riadenie a adaptívna fronta:** Stavový automat pre slúchadlá/kábel, útlm mikrofónu (*echo-guard*) a okamžité prerušenie (*barge-in*), spojený s matematicky podloženým stabilizátorom fronty (`SessionPlayback` $1{,}00\text{–}1{,}45\times$, `length_scale`, RTF step-down).
3. **Hardvérovo vedomá hybridná architektúra a LHC Room Mode:** Automatická detekcia procesora/GPU pri jednorazovej kalibrácii, priamy štart do živej relácie a efektívny viacjazyčný rozptyl pre publikum cez QR kód ($0{,}03\,\text{s}$ distribučná réžia pre 12 poslucháčov na T4).
4. **Empiricky identifikované hranice stability:** Kvantifikované zlyhanie príliš agresívneho inkrementálneho kroku ($0{,}35\,\text{s} \Rightarrow +0{,}60\,\text{s/min}$), úspora GPU prekladu ($0{,}59\,\text{s} \rightarrow 0{,}07\,\text{s}$) a odhalenie serializačného zámku difúznej syntézy pri viacerých súbežných rečníkoch.

---

## Príloha A: Pripravená LaTeX preambula pre FEI STU (všetky overené pravidlá)

```latex
\documentclass[12pt,a4paper,oneside]{report}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[slovak]{babel}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx,svg}
\usepackage{booktabs,tabularx}
\usepackage{setspace}
\usepackage[left=2.75cm,right=2.75cm,top=3.0cm,bottom=3.0cm]{geometry}
\usepackage{titlesec}
\usepackage[backend=biber,style=iso-numeric]{biblatex}
\usepackage{hyperref}

\setstretch{1.25} % Oficiálne riadkovanie pre LaTeX na FEI STU
% Nadpisy zladené s Word škálou FEI STU (20 / 16 / 14 pt)
\titleformat{\chapter}[display]{\normalfont\fontsize{20}{24}\selectfont\bfseries}{\chaptername\ \thechapter}{12pt}{\fontsize{20}{24}\selectfont\bfseries}
\titleformat{\section}{\normalfont\fontsize{16}{20}\selectfont\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}{\normalfont\fontsize{14}{17}\selectfont\bfseries}{\thesubsection}{1em}{}

\addbibresource{literatura.bib}
```

---

## Literatúra (STN ISO 690)

1. MACHÁČEK, Dominik, DABRE, Raj a BOJAR, Ondřej. Turning Whisper into Real-Time Transcription System. In: *Proceedings of the 13th International Joint Conference on Natural Language Processing and the 3rd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics: System Demonstrations*. Bali: ACL, 2023, s. 17–24.
2. RADFORD, Alec, KIM, Jong Wook, XU, Tao, BROCKMAN, Greg, McLEAVEY, Christine a SUTSKEVER, Ilya. Robust Speech Recognition via Large-Scale Weak Supervision. In: *Proceedings of the 40th International Conference on Machine Learning (ICML)*. PMLR, 2023, s. 28492–28518.
3. KIM, Jaehyeon, KONG, Jungil a SON, Juhee. Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS). In: *Proceedings of the 38th International Conference on Machine Learning (ICML)*. PMLR, 2021, s. 5530–5540.
4. PAPI, Sara, GAIDO, Marco, NEGRI, Matteo a TURCHI, Marco. Over-Generation Cannot Be Rewarded: Length-Adaptive Average Lagging for Simultaneous Speech Translation. In: *Proceedings of the Third Workshop on Automatic Simultaneous Translation*. Seattle: ACL, 2022, s. 12–17.
5. TIEDEMANN, Jörg a THOTTINGAL, Santhosh. OPUS-MT — Building open translation services for the World. In: *Proceedings of the 22nd Annual Conference of the European Association for Machine Translation (EAMT)*. Lisboa: EAMT, 2020, s. 479–480.
6. KLEIN, Guillaume, HERNANDEZ, François, NGUYEN, Vincent a SENELLART, Jean. The OpenNMT Neural Machine Translation Toolkit: 2020 Edition. In: *Proceedings of the 14th Conference of the Association for Machine Translation in the Americas (AMTA)*. 2020, s. 102–109.
7. LIPMAN, Yaron, CHEN, Ricky T. Q., BEN-HAMU, Heli, NICKEL, Maximilian a LE, Matt. Flow Matching for Generative Modeling. In: *International Conference on Learning Representations (ICLR)*. 2023.
8. SLOVENSKÁ TECHNICKÁ UNIVERZITA V BRATISLAVE. *Smernica rektora č. 2/2021 o záverečných prácach a Opatrenie rektora STU č. 1/2024 – O o používaní nástrojov umelej inteligencie*. Bratislava: STU, 2024.

---

## Použitie nástrojov umelej inteligencie (PO — povinná príloha podľa Opatrenia rektora STU č. 1/2024 – O)

Pri príprave a vypracovaní tejto práce boli použité nástroje generatívnej umelej inteligencie výhradne ako podporný nástroj na návrh kostry testovacích skriptov, štruktúrovanie technickej dokumentácie a typografickú kontrolu LaTeX preambuly. Konkrétne išlo o veľké jazykové modely v úlohe programátorského asistenta pri implementácii prehliadačového spracovania signálu (bikvadratický Butterworthov filter v `AudioWorklet`), návrhu responzívneho webového rozhrania a kontrole štylistickej jednotnosti slovenského odborného textu. Všetky namerané experimentálne dáta ($\text{WER}$, latencie $p_{50}/p_{90}$, sklon fronty v `evidence/`), matematické odvodenia a finálna interpretácia výsledkov boli overené, skontrolované a schválené autorom práce, ktorý nesie plnú zodpovednosť za ich obsah a správnosť.
