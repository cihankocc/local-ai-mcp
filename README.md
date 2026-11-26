# `local-ai-mcp` — Yerel Hibrit RAG, Tree-sitter AST, CUDA Autotuner & NeuroGraph-DQ MCP Köprüsü

Antigravity ajanını doğrudan yereldeki **NVIDIA GPU (6 GB VRAM)** donanımına, çok dilli **Tree-sitter AST + Dijkstra** kod grafına, **SQLite FTS5 Hibrit RRF RAG** deposuna ve **WSL GCC 15.2 + CUDA Kapalı Döngü C/C++ Çekirdek Optimizasyonuna** bağlayan stdio MCP sunucusu.

## Piyasadakilerden Farkı ve Mimari Katmanlar

1. **Hibrit SQLite FTS5 BM25 + Yoğun Vektör RRF Arama (`LM Studio` + `nomic-embed-text-v1.5`)**
   - Yaklaşık ~84 MB VRAM ile `.py`, `.c/.cpp/.h`, `.kt/.kts`, `.java`, `.cs`, `.dart`, `.rs`, `.go`, `.ts/.tsx`, `.ino/.cu`, `.frag/.vert/.mat/.xml` dosyalarını (`1 MB` sınırına kadar) artımlı (`sha256`) olarak indeksler (`data/rag_index.sqlite`).
   - `rag_search(..., mode="hybrid")` çağrısı **SQLite FTS5 BM25** (tam hata kodları, makrolar ve sembol adları için) ile **dense kosinüs benzerliğini** *Reciprocal Rank Fusion (RRF)* ile birleştirir; LM Studio çevrimdışıyken bile otomatik olarak BM25'e düşer.
2. **Gerçek Çok Dilli Tree-sitter AST Çağrı Grafı (`data/brain.sqlite`)**
   - Python için `ast`, diğer 11+ dil (**C, C++/CUDA, Kotlin, JavaScript, TypeScript/TSX, Java, C#, Rust, Go, Dart**) için ise gerçek **Tree-sitter** dilbilgisi ayrıştırıcısı kullanır (yorum satırı ve string içindeki sahte çağrıları elemez; yalnızca gerçek AST düğümlerini alır).
   - Değişmeyen sembollerin vektörlerini SQLite önbelleğinden yeniden kullanır ve **Dijkstra** tabanlı `code_graph_blast_radius` / `code_graph_path` / `git_diff_impact` (silinen semboller + `broken_callers`) analizi sunar.
3. **Kapalı Döngü CUDA Surrogate + 2 Aşamalı WSL GCC 15.2 C/C++ Autotuner (`cpp_autotune`)**
   - Aday `#define` parametre uzayını (`UNROLL`, `TILE`, `SAFE_MODE` vb.) önce WSL GCC 15.2 **1. Aşama Güvenlik Kapısı** (`-O1 -Wall -Wextra -fsanitize=address,undefined`, ayrı TU doğrulama) ardından **2. Aşama Temiz `-O3 -march=native`** (`taskset` çekirdek sabitlemeli medyan süre + Intel SIMD ASM sayımı) ile ölçer.
   - Elde edilen güvenli/hatalı gerçek donanım ölçümlerine RTX 4050 CUDA üzerinde **IDW + UCB vekil model (surrogate)** kurarak GPU üzerinde **CUDA warp-seçimli WOA (`warp_selection.cu`)** ile bir sonraki en umut verici parametre kombinasyonunu önerir; ASan'da patlayan kombinasyonları ağır cezalandırıp eler.
4. **Yerel LLM Çıkarımı (`Ollama` + `qwen2.5-coder:7b`)**
   - 6 GB VRAM sınırına tam sığacak şekilde (`LOCAL_AI_NUM_CTX`, varsayılan `2048`; çağrı bazlı `num_ctx`) `CREATE_NO_WINDOW` alt süreç hijyeniyle GUI penceresi açmadan çalışır.
5. **NeuroGraph-DQ & Q-Learning Episodik Hafıza**
   - `neurograph_route`, `neurograph_distill`, `neurograph_consolidate` (`LOCAL_AI_NEUROGRAPH_DIR`, varsayılan `<USER_HOME>/Desktop/models`) ve Bellman Q-değerli yaşayan hata/çözüm hafızası (`memory_*`).

## Sunulan MCP Araçları (23 Araç)

| Araç | Görev |
| :--- | :--- |
| `local_ai_status` | GPU VRAM, LM Studio, Ollama, RAG, beyin grafı/hafızası ve NeuroGraph durumunu raporlar |
| `context_pack` | Tek çağrıda sıkı kapsamlı hibrit RAG + Tree-sitter AST/Dijkstra etki alanı + Q-hafıza kayıtlarını paketler |
| `git_diff_impact` | `git diff` + izlenmeyen kod dosyalarındaki değişen/silinen sembolleri bulup `broken_callers` ve etki alanını analiz eder |
| `rag_index_directory` | Klasörü artımlı olarak FTS5 + vektör indeksine ekler |
| `rag_search` | İndekslenen kod/dokümanlarda `hybrid` (FTS5 BM25 + Vektör RRF), `dense` veya `bm25` arama yapar |
| `rag_list_collections` | Mevcut RAG koleksiyonlarını listeler |
| `rag_delete_collection` | Bir RAG koleksiyonunu ve FTS5/vektör kayıtlarını siler |
| `local_llm_chat` | Yerel modele tekil sorgu atar (`ollama` varsayılan, `num_ctx` destekli) |
| `local_llm_batch` | Liste halindeki öğelere toplu işlem uygular |
| `local_llm_unload` | Ollama modellerini GPU VRAM'den boşaltır |
| `neurograph_verify_cpp` | C/C++ kodunu 2 aşamalı WSL GCC 15.2 (ASan/UBSan + temiz `-O3` ASM/benchmark + ön-derlemeli harness) hattından geçirir |
| `cpp_autotune` | `#define` parametre uzayını ASan/UBSan güvenlik kapısı + gerçek `-O3` süre + RTX 4050 CUDA surrogate ile otomatik optimize eder |
| `neurograph_route` | Sistem/C/C++ sorgusunu NeuroGraph-DQ 3 adımlı kavram grafı ve Dijkstra ile yönlendirir |
| `neurograph_distill` | Doğrulanmış çözümü NeuroGraph-DQ bilgi grafına damıtır |
| `neurograph_consolidate` | Dijkstra-Q uyku pekiştirmesini (`dry_run` destekli) çalıştırır |
| `code_graph_index` | Kod tabanından Python AST / Tree-sitter çağrı grafı ve artımlı önbellekli sembol vektörleri çıkarır |
| `code_graph_blast_radius` | Dijkstra ile bir sembolü değiştirmenin etki alanını bulur |
| `code_graph_path` | İki sembol arasındaki en kısa çağrı/kalıtım zincirini bulur |
| `memory_record` | Hata/çözüm/kararı Q-Learning episodik hafızaya kaydeder |
| `memory_recall` | Benzerlik + Q-skoru + güncellik ile geçmiş çözümleri çağırır |
| `memory_feedback` | Çözümün faydasına göre episot ve komşu bağların Q-skorunu günceller |
| `memory_manage` | Episodik hafızadaki kayıtları listeler, tekil siler veya düşük Q-puanlıları budar |
| `gpu_meta_optimize` | CUDA warp-seçimli ABC, WOA veya HHO ile GPU üzerinde sayısal/parametre optimizasyonu yapar |

## Kurulum ve Test

```powershell
python -m pip install -r requirements.txt
python -m pytest -v -s
```

Antigravity yapılandırması `%USERPROFILE%\.gemini\config\mcp_config.json` içinde `local-ai` adıyla kayıtlıdır (`command: python`, `args: ["<REPO_ROOT>/run_server.py"]`).
