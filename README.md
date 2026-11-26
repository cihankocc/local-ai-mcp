# `local-ai-mcp` — Yerel Yapay Zeka + NeuroGraph-DQ MCP Köprüsü

Antigravity ajanını yereldeki **NVIDIA GPU (6 GB VRAM)** donanımındaki yerel modellere, AST/Dijkstra kod çağrı grafına ve **NeuroGraph-DQ** ekosistemine bağlayan stdio MCP sunucusu.

## Mimari ve VRAM Yönetimi

1. **Yerel Semantik Arama / RAG (`LM Studio` + `text-embedding-nomic-embed-text-v1.5`)**
   - Yaklaşık ~84 MB VRAM kullanarak dosya/klasörleri (`.py`, `.c/.cpp/.h`, `.kt/.kts`, `.java`, `.cs`, `.dart`, `.ino/.cu`, `.frag/.vert/.mat/.xml` vb.; 1 MB dosya sınırına kadar) artımlı (`sha256`) olarak indeksler (`data/rag_index.sqlite`) ve kosinüs benzerliği ile anlam bazlı arama yapar.
2. **Yerel LLM Çıkarımı (`Ollama` + `qwen2.5-coder:7b`)**
   - 6 GB VRAM sınırına tam sığacak şekilde (`LOCAL_AI_NUM_CTX`, varsayılan `2048`; araç üzerinden `num_ctx` ile artırılabilir) tekil (`local_llm_chat`) ve toplu (`local_llm_batch`) çıkarım yapar.
   - Gerekirse `ollama serve` arka planda GUI tetiklemeden (`CREATE_NO_WINDOW`) başlatılır.
   - `LM Studio` sohbet backend'i büyük (örn. 14B) modelleri yanlışlıkla VRAM'e taşırmamak için yalnızca halihazırda yüklü olan modellerle çalışır.
3. **NeuroGraph-DQ Entegrasyonu (`LOCAL_AI_NEUROGRAPH_DIR`, varsayılan `<USER_HOME>/Desktop/models`)**
   - `neurograph_verify_cpp`: Kalıcı 2 aşamalı WSL GCC 15.2 kum havuzu — **1. Aşama Güvenlik Kapısı** (`-O1 -g -march=native -Wall -Wextra`, opsiyonel `-Werror`, `-fsanitize=address,undefined -fno-sanitize-recover=all`, ayrı TU diferansiyel test kabuğu; harness nesne dosyaları ön-derlemeyle yeniden kullanılır) + **2. Aşama Temiz Hız Kapısı** (`-O3 -march=native -fopt-info-vec-*`, izole Intel packed-SIMD ASM analizi, `taskset`-sabitlenmiş medyan süre ölçümü ve `baseline_code` hızlanma kıyası).
   - `neurograph_route`: Sistem/C/C++ sorgusunu 3 adımlı jeodezik kavram grafı ve Min-Plus Dijkstra üzerinden yönlendirir.
   - `neurograph_distill`: Doğrulanmış C/C++ çözümlerini tekilleştirerek `train_master_dataset.jsonl` bilgi grafına ekler.
   - `neurograph_consolidate`: Önce Ollama VRAM'ini boşaltır (`keep_alive: 0`), ardından `dream_consolidate.py` ile 6 GB bütçe içinde Dijkstra-Q sparse-LoRA pekiştirmesini izole alt süreçte çalıştırır.
4. **AST Kod Çağrı Grafı + Q-Learning Episodik Hafıza (`data/brain.sqlite`)**
   - `code_graph_*`: Python `ast` ve Kotlin/C/C++/Java/C#/Dart/Arduino/JS/TS regex çıkarımı + SQLite önbellekli artımlı `nomic-embed` sembol vektörleri + Dijkstra etki analizi (`blast_radius`) ve en kısa çağrı yolu (`path`).
   - `context_pack`: RAG parçalarını (`repo_path` verilmişse otomatik indeksler, koleksiyon bazlı sıkı kapsamla sızmasız çalışır), AST etki grafını ve episodik hafızayı tek çağrıda birleştirir.
   - `git_diff_impact`: `git diff` + izlenmeyen (`untracked`) kod dosyalarındaki değişen/silinen sembolleri bulur, `broken_callers` ve Dijkstra etki alanıyla risk seviyesi üretir.
   - `memory_*`: Hata, kök neden ve çözümleri Bellman Q-değeri ve episodik bağlantılarla (`episode_links`) saklayıp deneyime göre sıralayan yaşayan mühendislik hafızası.
5. **CUDA Warp-Seçimli Meta-Optimizatör (`gpu_meta_optimize`)**
   - `cuda/warp_selection.cu` (`__shfl_xor_sync` Turnuva + `ρ = 1/32` göç ve `__ballot_sync` / `__popc` / `__ffs` Ballot-Local) ile GPU üzerinde ABC, WOA ve HHO optimizasyonu. İlk kullanımda `data/warp_selection.dll` yerel olarak derlenir.

## Sunulan MCP Araçları (22 Araç)

| Araç | Görev |
| :--- | :--- |
| `local_ai_status` | GPU VRAM, LM Studio, Ollama, RAG, beyin grafı/hafızası ve NeuroGraph durumunu raporlar |
| `context_pack` | Tek çağrıda sıkı kapsamlı RAG parçaları + AST/Dijkstra etki alanı + Q-hafıza kayıtlarını paketler |
| `git_diff_impact` | `git diff` + izlenmeyen kod dosyalarındaki değişen/silinen sembolleri bulup `broken_callers` ve etki alanını analiz eder |
| `rag_index_directory` | Klasörü artımlı olarak vektör indeksine ekler |
| `rag_search` | İndekslenen kod/dokümanlarda anlam bazlı arama yapar |
| `rag_list_collections` | Mevcut RAG koleksiyonlarını listeler |
| `rag_delete_collection` | Bir RAG koleksiyonunu ve ilişkili dosya/parça vektörlerini siler |
| `local_llm_chat` | Yerel modele tekil sorgu atar (`ollama` varsayılan, `num_ctx` destekli) |
| `local_llm_batch` | Liste halindeki öğelere toplu işlem uygular |
| `local_llm_unload` | Ollama modellerini GPU VRAM'den boşaltır |
| `neurograph_verify_cpp` | C/C++ kodunu 2 aşamalı WSL GCC 15.2 (ASan/UBSan güvenlik kapısı + temiz `-O3` ASM/benchmark) hattından geçirir |
| `neurograph_route` | Sistem/C/C++ sorgusunu NeuroGraph-DQ 3 adımlı kavram grafı ve Dijkstra ile yönlendirir |
| `neurograph_distill` | Doğrulanmış çözümü NeuroGraph-DQ bilgi grafına damıtır |
| `neurograph_consolidate` | Dijkstra-Q uyku pekiştirmesini (`dry_run` destekli) çalıştırır |
| `code_graph_index` | Kod tabanından AST/regex çağrı grafı ve artımlı önbellekli sembol vektörleri çıkarır |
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

Antigravity yapılandırması `%USERPROFILE%\.gemini\config\mcp_config.json` içinde `local-ai` adıyla kayıtlıdır (`command: python`, `args: ["<REPO_ROOT>/run_server.py"]`). Yapılan güncellemelerden sonra yeni araçların aktifleşmesi için Antigravity MCP sunucularını yenilemek yeterlidir.
