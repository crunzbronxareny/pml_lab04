# Rancangan Penelitian Pemrosesan Sinyal Wicara (*Speech Signal Processing*): ASR, TTS, dan Evaluasi *Closed-Loop* pada *Low-Resource Language* (Bahasa Jawa)

**Referensi Tugas:** `Lab4-PML_Gasal_2026-2027 TASK.pdf`  
**Fokus Dokumen:** Pemetaan pertanyaan penelitian, landasan konsep pemrosesan sinyal & arsitektur model, metodologi solusi eksperimental, serta definisi matematis dan operasional seluruh matriks pengukuran (*evaluation metrics*) tanpa menyertakan hasil eksekusi AI.

---

## Ringkasan Ruang Lingkup Penelitian

Penelitian ini mengkaji dua tugas utama pemrosesan sinyal wicara (*speech signal processing*) serta satu tugas evaluasi terpadu (*closed-loop*) pada bahasa sumber daya rendah (*low-resource language*), yaitu **Bahasa Jawa**:

| Bagian | Tugas | Dataset & Split | Framework | Model Target |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1** | *Automatic Speech Recognition* (ASR) | Subset OpenSLR 35 (`_0.zip` & `_1.zip`, split tetap) | Hugging Face Transformers | `openai/whisper-tiny` (multilingual), `openai/whisper-tiny.en` (English-only) |
| **Task 2** | *Text-to-Speech* (TTS) | Subset OpenSLR 41 (split tetap) | NVIDIA NeMo (`nemo_toolkit[tts]==2.5.0`) | `tts_en_fastpitch`, `tts_en_hifigan`, `tts_en_lj_vits` |
| **Task 3 [Bonus]** | Evaluasi *Closed-Loop* ASR ke TTS | Audio sintesis test set Task 2 + rekaman asli | Model ASR terbaik Task 1 | Checkpoint terbaik Task 1 (`WER val` terendah) |

> **Aturan Validitas Eksperimen:** Seluruh eksperimen wajib menggunakan dataset dan pembagian (*split*) yang telah disediakan. Pengunduhan data eksternal atau pembuatan ulang *split* dilarang untuk menjaga integritas perbandingan antar-pendekatan dan mencegah kebocoran data (*data leakage*).

---

## Task 1: *Automatic Speech Recognition* (ASR) pada Bahasa Jawa

### 1.1 Pertanyaan & Instruksi Tugas
1. **EDA & Preprocessing:**
   - Melakukan *Exploratory Data Analysis* (EDA) singkat: jumlah ujaran dan penutur per split, distribusi durasi audio, distribusi panjang transkrip (kata & karakter), serta kata dan karakter paling sering muncul.
   - Mengidentifikasi dan menampilkan contoh anomali transkrip (tanda baca, huruf kapital, angka, karakter tidak lazim, atau variasi ejaan).
   - Melakukan *preprocessing* audio: *resample* ke **16 kHz mono**, lalu ekstraksi fitur **log-Mel** menggunakan `WhisperFeatureExtractor`.
   - Membuat satu fungsi normalisasi teks (misalnya `BasicTextNormalizer` Whisper atau setara) yang konsisten untuk seluruh *run* dan evaluasi, serta menjelaskan proses normalisasinya.
   - Melakukan tokenisasi menggunakan `WhisperTokenizer`, mengatur `language` dan `task` untuk model multilingual, serta menjelaskan peran *special tokens*.
2. **Baseline Zero-Shot:**
   - Mengevaluasi `whisper-tiny` dan `whisper-tiny.en` pada *test set* (dengan pengaturan `language` dan `task` untuk model multilingual).
   - Melaporkan **WER** dan **CER**, menampilkan contoh output, serta menganalisis jenis kegagalan (salah bahasa, halusinasi, pengulangan kata).
3. **Fine-Tuning Strategies, Training, and Optimization:**
   - Menjalankan 3 skenario dengan hiperparameter terkontrol (`max_steps = 3000`, `effective batch = batch_per_device × gradient_accumulation = 32`, `seed = 42`, `learning_rate awal = 1e-5` atau disesuaikan asalkan identik di semua *run*):
     - **Run 1 (*From scratch*):** Arsitektur `whisper-tiny` dengan inisialisasi bobot acak dari konfigurasi (tanpa bobot *pretrained*).
     - **Run 2:** *Full fine-tuning* pada `openai/whisper-tiny.en`.
     - **Run 3:** *Full fine-tuning* pada `openai/whisper-tiny`.
   - *[Opsional]* Mengulangi Run 3 dengan *seed* berbeda untuk mengukur varians antar-seed (selisih WER & CER).
   - Evaluasi *validation set* secara berkala menggunakan proses `generate`, menyimpan *checkpoint*, memilih *checkpoint* dengan **WER val terendah**, dan memplot kurva *training loss* serta *WER val* terhadap *step*.
4. **Evaluation & Error Analysis:**
   - Menyusun tabel rekapitulasi seluruh pendekatan (2 *zero-shot* + 3 *fine-tuning*).
   - Melaporkan WER & CER (2 angka di belakang koma), jumlah parameter, waktu inferensi (total & per ujaran), waktu latih, **RTF**, dan **Peak VRAM**.
   - Membandingkan WER dengan dan tanpa normalisasi teks pada *run* terbaik beserta penjelasan penyebab selisihnya.
   - Melakukan *error analysis* pada minimal 5 ujaran *test set* (referensi vs hipotesis seluruh model), merinci substitusi, delesi, insersi, kata serapan, ejaan, halusinasi, atau pengulangan, serta mengaitkannya dengan arsitektur *encoder-decoder* dan *tokenizer* Whisper.
   - Membandingkan hasil *from scratch* vs *fine-tuning*, serta `whisper-tiny.en` vs `whisper-tiny` multilingual dengan dukungan angka tabel.
   - Mendiskusikan keterbatasan eksperimen.

---

### 1.2 Konsep Pemrosesan Sinyal & Rancangan Solusi

#### A. *Preprocessing* Sinyal Audio (16 kHz Mono & Log-Mel Spectrogram)
1. **Resampling ke 16 kHz Mono:**
   - Berdasarkan **Teorema Sampling Nyquist-Shannon** ($f_s \ge 2 f_{\max}$), laju cuplik $16.000\text{ Hz}$ mampu merepresentasikan frekuensi sinyal wicara hingga $8.000\text{ Hz}$ tanpa *aliasing*. Rentang ini mencakup frekuensi fundamental vokal ($f_0 \approx 85\text{–}255\text{ Hz}$), seluruh forman utama ($F_1, F_2, F_3$ di bawah $4\text{ kHz}$), serta energi konsonan frikatif dan sibilan (/s/, /ʃ/, /f/) hingga $8\text{ kHz}$.
   - Konversi ke **mono** (rata-rata kanal jika stereo) menghilangkan redundansi spasial dan potensi perbedaan fasa antar-kanal yang tidak relevan untuk pengenalan fonem.
2. **Ekstraksi Fitur Log-Mel (`WhisperFeatureExtractor`):**
   - Sinyal waktu-diskrit $x[n]$ dipecah menjadi *frame* berjendela (*windowed frames*, panjang $25\text{ ms}$, *hop/stride* $10\text{ ms}$ sehingga menghasilkan $100\text{ frame/detik}$) dan ditransformasikan ke domain frekuensi melalui *Short-Time Fourier Transform* (STFT).
   - Spektrum daya diproyeksikan ke **80 filterbank skala Mel** ($m = 2595 \log_{10}(1 + f/700)$) yang meniru resolusi frekuensi non-linear sistem pendengaran manusia (lebih sensitif pada frekuensi rendah daripada frekuensi tinggi).
   - Transformasi **logaritmik** ($\log_{10}$) diterapkan pada energi Mel untuk mengompresi rentang dinamis amplitudo—menyesuaikan hukum persepsi kenyaringan manusia (Weber-Fechner) dan menstabilkan gradien saat pelatihan.
   - Whisper menstandarkan panjang input menjadi $30\text{ detik}$ ($3000\text{ frame}$ melalui *padding* atau *truncation*) sehingga menghasilkan tensor masukan berdimensi tetap $(80 \times 3000)$.

#### B. Normalisasi Teks & Tokenisasi
1. **Normalisasi Teks:**
   - Teks mentah sering mengandung variasi non-akustik (kapitalisasi, tanda baca, spasi ganda, angka numerik seperti `2026`, atau simbol asing). Fungsi normalisasi tunggal (seperti `BasicTextNormalizer`) menyeragamkan teks menjadi huruf kecil (*lowercase*), menghapus tanda baca, dan menstandarkan spasi.
   - **Prinsip Keadilan Evaluasi:** Fungsi normalisasi yang sama wajib diterapkan pada referensi dan hipotesis di seluruh *run* agar metrik WER/CER murni mengukur akurasi pengenalan fonem/kata, bukan perbedaan format penulisan.
2. **Tokenisasi & Peran *Special Tokens* (`WhisperTokenizer`):**
   - Whisper menggunakan *byte-level Byte-Pair Encoding* (BPE). Untuk Bahasa Jawa (yang tidak memiliki kosakata khusus sebesar bahasa Inggris pada model `.en`), kata yang jarang muncul dipecah menjadi sub-kata atau urutan *byte*.
   - **Peran *Special Tokens*:** Pada arsitektur *encoder-decoder*, *decoder* bekerja secara autoregresif dengan diawali urutan token kontrol (*prompt tokens*):
     - `<|startoftranscript|>`: Menandai awal proses dekode transkrip.
     - `<|jv|>` (untuk multilingual): Mengondisikan *decoder* pada distribusi fonotaktik dan leksikon Bahasa Jawa.
     - `<|transcribe|>`: Mengarahkan tugas ke transkripsi (bukan `<|translate|>` ke bahasa Inggris).
     - `<|notimestamps|>`: Menonaktifkan prediksi token stempel waktu agar model fokus pada teks.
     - `<|endoftext|>`: Penanda akhir ujaran (*End-of-Sequence* / EOS) untuk menghentikan generasi token.

#### C. Strategi Pelatihan & Pemilihan Model
- **Kontrol Variabel:** Dengan mengunci `max_steps = 3000`, `effective batch = 32`, `seed = 42`, dan `lr = 1e-5`, perbedaan performa antara Run 1, Run 2, dan Run 3 dapat diatribusikan secara valid kepada faktor inisialisasi bobot (*random* vs *pretrained*) dan cakupan bahasa *pretraining* (`.en` vs multilingual).
- **Evaluasi Berkala dengan `generate`:** Berbeda dengan *teacher forcing* (yang hanya menghitung *cross-entropy loss* dengan input token ground-truth), evaluasi menggunakan `generate` melakukan *autoregressive decoding* penuh sehingga mencerminkan kondisi inferensi sebenarnya—termasuk mendeteksi akumulasi kesalahan (*exposure bias*) atau *looping* token.

---

### 1.3 Matriks Pengukuran & Definisi Matematis (Task 1)

#### Tabel Rekapitulasi Task 1
| Pendekatan | WER (%) | CER (%) | Jumlah Parameter | Waktu Latih | RTF | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `whisper-tiny.en` | ... | ... | ... | — | ... | ... |
| Zero-shot `whisper-tiny` | ... | ... | ... | — | ... | ... |
| Run 1: *From scratch* | ... | ... | ... | ... | ... | ... |
| Run 2: *Fine-tune* `whisper-tiny.en` | ... | ... | ... | ... | ... | ... |
| Run 3: *Fine-tune* `whisper-tiny` | ... | ... | ... | ... | ... | ... |

#### Definisi & Rumus Metrik Task 1
1. **Word Error Rate (WER):**  
   Mengukur jarak penyuntingan (*Levenshtein distance*) pada tingkat kata antara hipotesis model dan transkrip referensi:
   $$\text{WER} = \frac{S + D + I}{N} \times 100\%$$
   Di mana $S$ = jumlah kata substitusi (*substitution*), $D$ = jumlah kata delesi (*deletion*), $I$ = jumlah kata insersi (*insertion*), dan $N$ = total kata pada referensi. Dilaporkan hingga **2 angka di belakang koma**.
2. **Character Error Rate (CER):**  
   Menggunakan rumus yang sama ($\frac{S_c + D_c + I_c}{N_c} \times 100\%$) pada tingkat **karakter**. Pada *low-resource language* seperti Bahasa Jawa, CER sangat penting karena mampu menangkap kedekatan fonetik meskipun terdapat kesalahan batas kata atau variasi ejaan (misalnya *dh/d*, *th/t*, *a/o*).
3. **Real-Time Factor (RTF):**  
   Mengukur efisiensi kecepatan komputasi inferensi terhadap durasi sinyal audio masukan:
   $$\text{RTF} = \frac{T_{\text{inferensi}}}{T_{\text{audio\_test}}}$$
   Di mana $T_{\text{inferensi}}$ adalah total waktu pemrosesan inferensi pada *test set* dan $T_{\text{audio\_test}}$ adalah total durasi audio *test set*. Nilai $\text{RTF} < 1.0$ menandakan sistem mampu memproses lebih cepat daripada *real-time*.
4. **Metrik Sumber Daya & Efisiensi:**
   - **Jumlah Parameter:** Total parameter model (*trainable* dan *non-trainable*) untuk membandingkan kapasitas arsitektur.
   - **Waktu Inferensi Total & per Ujaran:** Total durasi dekode seluruh *test set* dan rata-rata waktu per berkas audio ($\text{Total} / M_{\text{ujaran}}$).
   - **Waktu Latih:** Durasi *wall-clock* pelatihan hingga 3000 *steps*.
   - **Peak VRAM:** Konsumsi memori GPU maksimum (misalnya melalui `torch.cuda.max_memory_allocated()`) selama fase pelatihan dan inferensi.

---

## Task 2: *Text-to-Speech* (TTS) pada Bahasa Jawa

### 2.1 Pertanyaan & Instruksi Tugas
1. **EDA & Preprocessing:**
   - EDA singkat: jumlah ujaran dan total durasi per *split*, distribusi durasi, distribusi panjang kalimat.
   - *Resample* seluruh audio ke **22.050 Hz mono** dan simpan di direktori terpisah agar audio asli tidak tertimpa, serta jelaskan mengapa tahap ini wajib dilakukan.
   - Normalisasi teks dan jelaskan transformasinya.
   - Membuat berkas `manifest.json` NeMo untuk tiap *split* dalam format **JSON Lines** (satu objek JSON per baris, bukan satu array JSON; *field*: `audio_filepath`, `text`, `duration`). Melakukan verifikasi integritas: file audio ada, teks tidak kosong, *sample rate* tepat 22.050 Hz, dan tidak ada audio di lebih dari satu *split*.
   - Memvisualisasikan *mel-spectrogram* minimal 2 sampel.
2. **Baseline Pretrained:**
   - Sintesis kalimat *test set* tanpa pelatihan menggunakan `FastPitch + HiFi-GAN` dan `VITS` *pretrained*.
   - Menghitung **MCD**, mendengarkan hasil, serta menganalisis kegagalan terkait bagaimana *tokenizer* dan kamus fonem bahasa Inggris menangani teks Bahasa Jawa.
3. **Fine-Tuning Strategies, Training, and Optimization:**
   - Melakukan *fine-tuning* 3 model dengan hiperparameter dasar seragam (**100 epoch**, **batch size 16**, **seed 42**; *learning rate*, *optimizer*, dan *scheduler* bebas dieksplorasi dari *config* resmi NeMo asalkan dilaporkan):
     - **Run 1:** FastPitch (`tts_en_fastpitch`).
     - **Run 2:** HiFi-GAN (`tts_en_hifigan`) menggunakan **mel keluaran FastPitch Run 1** (manifest wajib memiliki *field* `mel_filepath`; Run 1 harus selesai sebelum Run 2).
     - **Run 3:** VITS *end-to-end* (`tts_en_lj_vits`).
   - Memilih *checkpoint* hanya berdasarkan `val_loss`.
   - Membandingkan 3 konfigurasi sintesis:
     1. FastPitch *fine-tuned* + HiFi-GAN *pretrained*
     2. FastPitch *fine-tuned* + HiFi-GAN *fine-tuned*
     3. VITS *fine-tuned*
   - Menampilkan kurva *training/validation loss* dari TensorBoard dan mencatat *wall-clock training time*.
4. **Evaluation & Error Analysis:**
   - Menyusun tabel rekapitulasi seluruh konfigurasi (2 *baseline* + 3 *fine-tuned*).
   - Menghitung **MCD-DTW** pada *test set* menggunakan `compute_mcd()` di `metric.py` (parameter mel 22.050 Hz identik, rata-rata 2 angka di belakang koma) dan menjelaskan cara kerja MCD-DTW.
   - Mencatat jumlah parameter, waktu sintesis total & per kalimat, **RTF**, dan **Peak VRAM**.
   - Memvisualisasikan perbandingan *mel-spectrogram* referensi vs sintesis dan menyajikan minimal 5 pasang audio.
   - Analisis kualitatif mendengarkan minimal 5 kalimat: **kewajaran** (*naturalness*), **kesalahan pelafalan**, dan **kestabilan prosodi**.
   - Analisis konseptual: (1) apakah *fine-tuning* HiFi-GAN diperlukan (Konfigurasi 1 vs 2); (2) pendekatan dua tahap vs *end-to-end* (Konfigurasi 2 vs 3) dikaitkan dengan peran *duration & pitch predictor* FastPitch, *vocoder* HiFi-GAN, dan komponen VITS; serta pemilihan pendekatan terbaik untuk data & sumber daya terbatas.
   - Mendiskusikan keterbatasan eksperimen.

---

### 2.2 Konsep Pemrosesan Sinyal & Rancangan Solusi

#### A. Mengapa *Resampling* ke 22.050 Hz Mono di Direktori Terpisah Wajib Dilakukan?
1. **Preservasi Data & Reprodusibilitas:** Menyimpan audio hasil *resample* di direktori terpisah memastikan sinyal mentah (*ground-truth*) tidak rusak atau tertimpa, sehingga proses pra-pemrosesan dapat diaudit atau diulang dengan parameter berbeda.
2. **Kesesuaian Domain Frekuensi & Bobot *Pretrained*:** Model NeMo TTS (`tts_en_fastpitch`, `tts_en_hifigan`, `tts_en_lj_vits`) dilatih pada laju cuplik $22.050\text{ Hz}$ (batas Nyquist $11.025\text{ Hz}$). Berbeda dengan ASR yang cukup di $16\text{ kHz}$, TTS memerlukan rentang frekuensi lebih tinggi agar kualitas timbre, desah udara (*aspiration*), dan kecerahan suara terdengar alami tanpa beban komputasi berlebih seperti $44.1\text{ kHz}$.
3. **Konsistensi Matematis STFT & Mel-Filterbank:** Jika *sample rate* input berbeda dari $22.050\text{ Hz}$, pemetaan frekuensi bin STFT (`n_fft`, `hop_length`, `win_length`) dan rentang *filterbank* Mel akan bergeser, merusak representasi harmonik dan menimbulkan artefak distorsi pada *vocoder*.

#### B. Manifest NeMo & Verifikasi Integritas
- **Format JSON Lines:** Setiap baris merupakan objek JSON independen (`{"audio_filepath": "...", "text": "...", "duration": ...}`), memungkinkan *streaming* pembacaan data secara efisien saat pelatihan tanpa memuat seluruh array ke RAM.
- **Verifikasi 4 Pilar:** Memastikan (1) semua jalur audio valid, (2) transkrip tidak kosong, (3) seluruh audio seragam di $22.050\text{ Hz}$ mono, dan (4) tidak ada irisan (*overlap*) ID audio antar *split* `train`, `val`, dan `test`.

#### C. Arsitektur Dua Tahap vs *End-to-End*
1. **Pendekatan Dua Tahap (FastPitch + HiFi-GAN):**
   - **Tahap 1 — Acoustic Model (FastPitch):** Arsitektur non-autoregresif berbasis *Feed-Forward Transformer* yang dilengkapi **Duration Predictor** (memprediksi berapa *frame* mel per fonem/karakter) dan **Pitch Predictor** (memprediksi kontur frekuensi fundamental $f_0$). Keduanya memungkinkan kontrol eksplisit terhadap ritme dan intonasi Bahasa Jawa.
   - **Tahap 2 — Neural Vocoder (HiFi-GAN):** Jaringan *Generative Adversarial Network* yang merekonstruksi gelombang waktu (*waveform* 1D) dari representasi *mel-spectrogram* 2D menggunakan *Multi-Period Discriminator* dan *Multi-Scale Discriminator* untuk menangkap struktur periodik suara.
   - **Mengapa Run 2 Menggunakan Mel Keluaran FastPitch Run 1 (`mel_filepath`)?** Pada inferensi nyata, HiFi-GAN tidak menerima mel *ground-truth*, melainkan mel prediksi FastPitch yang cenderung lebih halus (*over-smoothed*). Melakukan *fine-tuning* HiFi-GAN pada mel keluaran FastPitch Run 1 (*predicted-mel fine-tuning*) melatih *vocoder* untuk mengompensasi ketidaksesuaian distribusi tersebut dan menghilangkan artefak metalik/robotik.
2. **Pendekatan *End-to-End* (VITS):**
   - Menggabungkan *Variational Autoencoder* (VAE), *Normalizing Flows*, *Stochastic Duration Predictor*, dan *HiFi-GAN Decoder* dalam satu grafik komputasi terpadu. VITS memetakan teks langsung ke *waveform* tanpa membutuhkan ekstraksi *mel-spectrogram* perantara saat inferensi, sehingga menghilangkan kesenjangan antara model akustik dan *vocoder*.

---

### 2.3 Matriks Pengukuran & Cara Kerja MCD-DTW (Task 2)

#### Tabel Rekapitulasi Task 2
| Pendekatan | MCD (dB) | Parameter | Waktu Latih | RTF | Peak VRAM | [Bonus] Intelligibility WER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline FastPitch + HiFi-GAN (*pretrained*) | ... | ... | — | ... | ... | ... |
| Baseline VITS (*pretrained*) | ... | ... | — | ... | ... | ... |
| FastPitch *fine-tuned* + HiFi-GAN *pretrained* | ... | ... | ... | ... | ... | ... |
| FastPitch *fine-tuned* + HiFi-GAN *fine-tuned* | ... | ... | ... | ... | ... | ... |
| VITS *fine-tuned* | ... | ... | ... | ... | ... | ... |

#### Cara Kerja MCD-DTW (Berdasarkan Implementasi `metric.py`)
**Mel-Cepstral Distortion (MCD)** dengan **Dynamic Time Warping (DTW)** mengukur jarak spektral antara sinyal audio referensi dan sinyal hasil sintesis. Pada berkas [metric.py](file:///d:/UI/PML/LAB4/metric.py), fungsi `compute_mcd(ref_mel, pred_mel, n_mfcc=13, sr=22050)` bekerja melalui tahapan berikut:
1. **Ekstraksi MFCC:** Kedua *mel-spectrogram* berdimensi `(n_mels, frames)` (yang diekstrak pada `sr = 22050 Hz` dengan parameter identik) dikonversi menjadi **13 koefisien MFCC** (*Mel-Frequency Cepstral Coefficients*) menggunakan `librosa.feature.mfcc`.
2. **Penyelarasan Temporal dengan DTW:** Karena kecepatan bicara (*duration*) hasil sintesis TTS hampir selalu berbeda panjang *frame*-nya dengan rekaman manusia, `librosa.sequence.dtw` mencari jalur penyelarasan optimal (*warping path*) non-linear antara deret MFCC referensi dan prediksi.
3. **Fungsi Biaya Jarak Desibel (`log_spec_dB_dist`):** Jarak lokal antar-frame $x$ dan $y$ dihitung dalam skala desibel (dB):
   $$d(x, y) = \frac{10}{\ln(10)} \sqrt{2} \sqrt{\sum_{k=1}^{13} (x_k - y_k)^2}$$
4. **Agregasi & Normalisasi:** Total biaya sepanjang jalur optimal DTW dijumlahkan, dibagi dengan panjang jalur (`path_length`), lalu dinormalisasi terhadap jumlah *frame* prediksi (`pred_mel.shape[1]`). **Semakin kecil nilai MCD, semakin mirip karakteristik spektral sinyal sintesis dengan rekaman asli.** Nilai dilaporkan sebagai rata-rata seluruh *test set* dengan **2 angka di belakang koma**.

#### Real-Time Factor (RTF) pada TTS
$$\text{RTF} = \frac{T_{\text{sintesis}}}{T_{\text{audio\_dihasilkan}}}$$
Di mana $T_{\text{sintesis}}$ adalah waktu komputasi untuk membangkitkan sinyal, dan $T_{\text{audio\_dihasilkan}}$ adalah total durasi audio yang disintesis. Nilai $\text{RTF} \ll 1.0$ menandakan *vocoder*/model mampu mensintesis suara jauh lebih cepat daripada durasi audionya.

---

## [Bonus] Task 3: Evaluasi *Closed-Loop* ASR ke TTS

### 3.1 Pertanyaan & Instruksi Tugas
1. **Intelligibility WER:**
   - Mentranskripsikan seluruh audio sintesis dari tiap konfigurasi TTS pada Task 2 (2 *baseline* + 3 *fine-tuned*) menggunakan **model ASR terbaik dari Task 1** (*checkpoint* dengan `WER val` terendah).
   - Menghitung **WER** dan **CER** antara hasil transkripsi ASR dan teks masukan TTS menggunakan fungsi normalisasi teks yang sama dengan Task 1 -> disebut **Intelligibility WER** (diisikan ke kolom bonus tabel Task 2).
   - Mentranskripsikan juga **rekaman asli (*ground-truth*)** untuk kalimat yang sama dengan model ASR yang sama sebagai **batas bawah (*lower bound*)** kesalahan yang berasal dari model ASR itu sendiri.
2. **Analisis Korelasi & Kegagalan:**
   - Menghitung korelasi (**Pearson** atau **Spearman**) antara **MCD** dan **Intelligibility WER** per kalimat untuk menguji apakah MCD rendah selalu berarti ucapan lebih mudah dipahami.
   - Mengidentifikasi konfigurasi yang paling mudah dipahami oleh ASR dan menyajikan minimal 3 contoh kalimat yang gagal ditranskripsikan beserta analisis penyebabnya.
   - Mendiskusikan keterbatasan pendekatan *closed-loop*: kapasitas ASR `whisper-tiny` yang terbatas, ketidakcocokan domain teks dan penutur antara OpenSLR 35 (ASR) dan OpenSLR 41 (TTS), serta ambiguitas bahwa *Intelligibility WER* dapat mencerminkan kelemahan ASR, bukan kualitas TTS.

---

### 3.2 Konsep & Matriks Pengukuran (Task 3)

| Metrik / Konsep | Definisi & Peran dalam Analisis |
| :--- | :--- |
| **Intelligibility WER & CER** | Mengukur sejauh mana informasi linguistik (kata/fonem) dalam sinyal sintesis dapat direkonstruksi kembali oleh sistem pengenalan suara otomatis. Berfungsi sebagai proksi objektif tingkat keterpahaman (*intelligibility*). |
| **Lower Bound (ASR pada Audio Asli)** | Nilai WER/CER model ASR terbaik pada rekaman manusia OpenSLR 41. Selisih antara *Intelligibility WER* TTS dan *Lower Bound* ini menunjukkan degradasi informasi yang murni disebabkan oleh artefak sintesis TTS. |
| **Korelasi Pearson ($r$) / Spearman ($\rho$)** | Mengukur hubungan linear ($r$) atau monotonik ($\rho$) antara MCD per kalimat dan *Intelligibility WER* per kalimat. Secara teoretis pemrosesan sinyal, **MCD rendah tidak selalu menjamin inteligibilitas tinggi**: MCD sangat sensitif terhadap kemiripan energi spektral global dan timbre, sementara inteligibilitas sangat bergantung pada kejelasan transisi forman dan ketepatan artikulasi konsonan berdurasi singkat. |
| **Faktor Perancu (*Confounding Factors*)** | Pergeseran distribusi (*domain shift*) kosakata, gaya bicara, dan karakteristik akustik penutur antara korpus multi-penutur OpenSLR 35 (ASR) dan korpus penutur tunggal OpenSLR 41 (TTS) dapat memicu kesalahan transkripsi pada ASR terlepas dari seberapa jernih audio TTS yang dihasilkan. |
