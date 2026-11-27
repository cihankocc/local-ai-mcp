# `local-ai-mcp` — Yerel Hibrit RAG, Tree-sitter AST, CUDA/C++ Autotuner & Antigravity MCP App

Antigravity ajanını doğrudan yereldeki **NVIDIA GPU (6 GB VRAM)** donanımına, çok dilli **Tree-sitter AST + Dijkstra** kod grafına, **SQLite WAL + FTS5 Hibrit RRF RAG** deposuna, **WSL GCC 15.2 + RTX 4050 CUDA (`nvcc --ptxas-options=-v`) Kapalı Döngü Çekirdek Optimizasyonuna** ve **Antigravity MCP App Kontrol Paneline (`ui://local-ai/dashboard.html`)** bağlayan stdio MCP sunucusu.

## Piyasadakilerden Farkı ve Mimari Katmanlar

1. **Hibrit SQLite WAL + FTS5 BM25 + AST-Bilinçli Yoğun Vektör RRF Arama (`LM Studio` + `nomic-embed-text-v1.5`)**
   - Kod dosyalarını kör satır pencereleri yerine **Python `ast` / Tree-sitter sembol sınırlarından** böler, değişen sembollerin başlık bilgisini embedding kartına ekler, `.ino` dahil 12+ dili destekler (`1 MB` sınırına kadar).
   - SQLite **WAL modu**, dosya bazlı `sha256` artımlı indeksleme, toplu embedding kuyruğu ve bellek-içi vektör matrisi önbelleğiyle aramaları hızlandırır (`rag_search(..., mode="hybrid")`); LM Studio çevrimdışıyken otomatik BM25'e düşer.
2. **Gerçek Çok Dilli Tree-sitter AST Çağrı Grafı (`data/brain.sqlite`)**
   - Python (`ast`) ve **C, C++/CUDA/Arduino (`.ino`), Kotlin, JS/TS/TSX, Java, C#, Rust, Go, Dart** (`Tree-sitter`) dosyalarını `sha256` önbelleğiyle artımlı analiz eder (yorum/string içi sahte çağrıları elemez; nitelikli `obj.method`/`Ns::fn` hedeflerini disambigüe eder; sınıf içi işlevleri `method` olarak sınıflar).
   - **Dijkstra** tabanlı `code_graph_blast_radius` / `code_graph_path` / `git_diff_impact` (silinen semboller + `broken_callers`) + çevrimdışı sözlüksel fallback sunar.
3. **RTX 4050 CUDA Kernel Verifier & Autotuner (`cuda_verify_kernel`, `cuda_autotune`)**
   - Yerel `nvcc --ptxas-options=-v` + MSVC BuildTools ile `.cu` çekirdeklerini aktif `sm_XX` mimarisine göre derler; thread başına **register sayısı**, **stack/local spill byte'ları**, **shared memory**, **teorik SM doluluğu (%)** ve `cudaEventElapsedTime` mikrosaniye kıyaslamasını çıkarır.
   - `#define` makro uzayını (`BLOCK_SIZE`, `TILE`, `UNROLL`) doğruluk kapısı + RTX 4050 CUDA WOA surrogate ile otomatik optimize eder.
4. **Kapalı Döngü CUDA Surrogate + 2 Aşamalı WSL GCC 15.2 C/C++ Autotuner (`cpp_autotune`)**
   - WSL GCC 15.2 **1. Aşama Güvenlik Kapısı** (`-O1 -Wall -Wextra -fsanitize=address,undefined`) ve **2. Aşama Temiz `-O3 -march=native`** (`taskset` + SIMD ASM sayımı) ölçümlerini GPU üzerinde **CUDA warp-seçimli WOA (`warp_selection.cu`)** surrogate ile birleştirir.
5. **Antigravity İnteraktif MCP App Kontrol Paneli (`local_ai_dashboard`)**
   - `ui://local-ai/dashboard.html` üzerinden yan panel (`aux_pane`) ve sol menüde (`global`) canlı açılır: GPU VRAM barı & Ollama boşaltma, interaktif **SVG AST Çağrı Grafı** (tıkla -> Antigravity yan panelde dosyayı aç / prompt'a bağla), **Hibrit RAG + Q-Memory (+Q/-Q)** konsolu ve **C++/CUDA Lab** sonuç grafikleri.
6. **Yerel LLM Çıkarımı (`Ollama` + `qwen2.5-coder:7b`) & Q-Learning Episodik Hafıza**
   - 6 GB VRAM sınırına sığan `CREATE_NO_WINDOW` alt süreç hijyeni, tek bağlantılı toplu iş (`local_llm_batch`) ve FTS5 destekli offline Q-Memory (`memory_*`).

## Sunulan MCP Araçları (26 Model Aracı + 2 Uygulama Aracı + 1 UI Kaynağı)

| Araç | Görev |
| :--- | :--- |
| `local_ai_dashboard` | Antigravity yan panel / sidebar'da interaktif Local AI Lab MCP App arayüzünü açar (`ui://local-ai/dashboard.html`) |
| `local_ai_status` | GPU VRAM/sıcaklık/mimari, LM Studio, Ollama, RAG, beyin grafı, CUDA ve NeuroGraph durumunu raporlar |
| `context_pack` | Tek çağrıda sıkı kapsamlı hibrit RAG + Tree-sitter AST/Dijkstra etki alanı + Q-hafıza kayıtlarını paketler |
| `git_diff_impact` | `git diff` + izlenmeyen kod dosyalarındaki değişen/silinen sembolleri bulup `broken_callers` ve etki alanını analiz eder |
| `rag_index_directory` | Klasörü AST-bilinçli parçalarla artımlı olarak FTS5 + vektör indeksine ekler |
| `rag_search` | İndekslenen kod/dokümanlarda `hybrid` (FTS5 BM25 + Vektör RRF), `dense` veya `bm25` arama yapar |
| `rag_list_collections` | Mevcut RAG koleksiyonlarını listeler |
| `rag_delete_collection` | Bir RAG koleksiyonunu ve FTS5/vektör kayıtlarını siler |
| `local_llm_chat` | Yerel modele tekil sorgu atar (`ollama` varsayılan, `num_ctx` destekli) |
| `local_llm_batch` | Liste halindeki öğelere tek HTTP istemcisiyle toplu işlem uygular |
| `local_llm_unload` | Ollama modellerini GPU VRAM'den boşaltır |
| `cuda_verify_kernel` | CUDA `.cu` çekirdeğini `nvcc --ptxas-options=-v` ile derler; register/spill/occupancy ve `cudaEvent` medyan süresini ölçer |
| `cuda_autotune` | CUDA `#define` makro uzayını (`BLOCK_SIZE`, `TILE` vb.) `ptxas` + doğruluk kapısı + CUDA WOA surrogate ile optimize eder |
| `neurograph_verify_cpp` | C/C++ kodunu 2 aşamalı WSL GCC 15.2 (ASan/UBSan + temiz `-O3` ASM/benchmark + ön-derlemeli harness) hattından geçirir |
| `cpp_autotune` | `#define` parametre uzayını ASan/UBSan güvenlik kapısı + gerçek `-O3` süre + RTX 4050 CUDA surrogate ile otomatik optimize eder |
| `neurograph_route` | Sistem/C/C++ sorgusunu NeuroGraph-DQ 3 adımlı kavram grafı ve Dijkstra ile yönlendirir |
| `neurograph_distill` | Doğrulanmış çözümü NeuroGraph-DQ bilgi grafına damıtır |
| `neurograph_consolidate` | Dijkstra-Q uyku pekiştirmesini (`dry_run` destekli) çalıştırır |
| `code_graph_index` | Kod tabanından Python AST / Tree-sitter çağrı grafı ve SHA-256 + vektör önbellekli semboller çıkarır |
| `code_graph_blast_radius` | Dijkstra ile bir sembolü değiştirmenin etki alanını bulur |
| `code_graph_path` | İki sembol arasındaki en kısa çağrı/kalıtım zincirini bulur |
| `memory_record` | Hata/çözüm/kararı Q-Learning + FTS5 episodik hafızaya kaydeder (offline destekli) |
| `memory_recall` | Benzerlik + FTS5 BM25 + Q-skoru + güncellik ile geçmiş çözümleri çağırır |
| `memory_feedback` | Çözümün faydasına göre episot ve komşu bağların Q-skorunu günceller |
| `memory_manage` | Episodik hafızadaki kayıtları listeler, tekil siler veya düşük Q-puanlıları budar |
| `gpu_meta_optimize` | CUDA warp-seçimli ABC, WOA veya HHO ile GPU üzerinde AST-doğrulamalı sayısal optimizasyon yapar |

Uygulama içi (`visibility: ["app"]`) yardımcılar: `app_get_graph_neighborhood`, `app_get_lab_runs`.

## Kurulum ve Test

```powershell
python -m pip install -r requirements.txt
cd ui && npm install && npm run build && cd ..
python -m pytest -v -s
```

Antigravity yapılandırması `%USERPROFILE%\.gemini\config\mcp_config.json` içinde `local-ai` adıyla kayıtlıdır (`command: python`, `args: ["<REPO_ROOT>/run_server.py"]`).
