"""Labelled lessons and queries for the retrieval test.

Queries avoid the wording of the lesson they look for. English and Turkish are
mixed on purpose, and some queries are in the other language than their lesson.
"""

LESSONS: dict[str, tuple[str, str, list[str]]] = {
    "migrate-first": (
        "Run database migrations before starting the API",
        "The API checks the schema version at startup and exits when a migration is missing. "
        "Run `make migrate` first, then start the server.",
        ["database", "deploy"],
    ),
    "no-edit-migration": (
        "Never edit a migration that has been applied",
        "Changing an applied migration file breaks its checksum on every other machine. "
        "Add a new migration that corrects the old one.",
        ["database"],
    ),
    "hmac-compare": (
        "Compare tokens with hmac.compare_digest",
        "The == operator returns early at the first different byte, which leaks timing information to an attacker.",
        ["security"],
    ),
    "docker-platform": (
        "Build Docker images for linux/amd64",
        "Images built on an Apple Silicon laptop crash on the server with an exec format error. "
        "Pass --platform linux/amd64 to docker build.",
        ["docker", "deploy"],
    ),
    "volume-backup": (
        "Docker volume silmeden önce yedek al",
        "docker compose down -v komutu adlandırılmış volume'leri de siler ve veritabanı geri gelmez.",
        ["docker", "database"],
    ),
    "flaky-clock": (
        "Freeze the clock in tests that check expiry",
        "Tests that compared timestamps failed once in a while around midnight UTC. "
        "Inject a fixed clock instead of calling now().",
        ["tests"],
    ),
    "test-before-done": (
        "Testleri çalıştırmadan işi tamamlandı sayma",
        "Kullanıcı, çalıştığı kanıtlanmamış bir işin bitti diye raporlanmasını istemiyor. Önce test çıktısını göster.",
        ["workflow"],
    ),
    "short-answers": (
        "The user wants short answers",
        "Long explanations were corrected twice. Give the result first and add details only when asked.",
        ["workflow"],
    ),
    "pdf-font": (
        "PDF raporlarına Türkçe karakter destekleyen font göm",
        "Varsayılan font ğ, ş ve ı harflerini kutu olarak basıyor. DejaVu Sans gömülünce düzeldi.",
        ["report"],
    ),
    "money-decimal": (
        "Store money as integer cents",
        "Adding float prices produced invoices that were off by one cent. Use integers or Decimal, never float.",
        ["billing"],
    ),
    "stripe-idempotency": (
        "Send an idempotency key with every payment request",
        "A network timeout made the client retry, and the customer was charged twice.",
        ["billing"],
    ),
    "cache-headers": (
        "Statik dosyalarda hash'li dosya adı kullan",
        "Tarayıcılar eski app.js dosyasını önbellekten okuduğu için yeni sürüm kullanıcılara ulaşmadı.",
        ["frontend", "deploy"],
    ),
    "n-plus-one": (
        "Load order lines with a join",
        "The order list ran one query per order and took nine seconds for 400 rows. A single join takes 40 ms.",
        ["database", "performance"],
    ),
    "env-secrets": (
        "Keep .env files out of git",
        "An API key was committed and had to be revoked. .env is in .gitignore; use .env.example for the names.",
        ["security"],
    ),
    "timezone-utc": (
        "Tarihleri veritabanında UTC olarak sakla",
        "Yerel saatle kaydedilen randevular yaz saati değişiminde bir saat kaydı. Dönüşümü yalnız arayüzde yap.",
        ["database"],
    ),
    "rate-limit": (
        "Back off when the search API returns 429",
        "Immediate retries extended the block to an hour. Wait for Retry-After, then double the delay.",
        ["integration"],
    ),
    "csv-encoding": (
        "Excel için CSV dosyasını BOM ile yaz",
        "Excel, BOM olmayan UTF-8 dosyada Türkçe harfleri bozuk gösteriyor. utf-8-sig kullan.",
        ["report"],
    ),
    "ios-safe-area": (
        "Respect the safe area on iPhone",
        "The bottom button was hidden behind the home indicator. Add env(safe-area-inset-bottom) to its padding.",
        ["frontend"],
    ),
    "worker-restart": (
        "Restart the queue worker after a deploy",
        "The worker keeps the old code in memory, so jobs ran with the previous version for two days. See OPS-1412.",
        ["deploy"],
    ),
    "index-lock": (
        "Create Postgres indexes concurrently",
        "A plain CREATE INDEX locked the orders table for six minutes in production.",
        ["database", "performance"],
    ),
}

# query -> key of the lesson that answers it
QUERIES: dict[str, str] = {
    "server exits right after boot because the schema is out of date": "migrate-first",
    "sunucu açılışta şema hatası verip kapanıyor": "migrate-first",
    "can I fix a typo in an old schema change file": "no-edit-migration",
    "is it safe to check a secret with ==": "hmac-compare",
    "zamanlama saldırısı nasıl önlenir": "hmac-compare",
    "container works on my Mac but not on the server": "docker-platform",
    "exec format error": "docker-platform",
    "compose ortamını sıfırlarken veri kaybı": "volume-backup",
    "wiping containers deleted our data": "volume-backup",
    "a test that only fails at night": "flaky-clock",
    "when may I tell the user that the task is finished": "test-before-done",
    "how verbose should my replies be": "short-answers",
    "cevaplar ne kadar uzun olmalı": "short-answers",
    "raporda ş ve ğ harfleri kare çıkıyor": "pdf-font",
    "invoice total is wrong by a penny": "money-decimal",
    "fiyatları hangi veri tipiyle tutmalıyım": "money-decimal",
    "customer billed two times for one order": "stripe-idempotency",
    "users still see the old JavaScript after a release": "cache-headers",
    "sipariş listesi çok yavaş açılıyor": "n-plus-one",
    "somebody pushed credentials to the repository": "env-secrets",
    "randevu saatleri bir saat ileri kaymış": "timezone-utc",
    "daylight saving bug in appointments": "timezone-utc",
    "too many requests response from a third party": "rate-limit",
    "umlauts and special letters are broken when the export is opened in Excel": "csv-encoding",
    "button is not reachable at the bottom of the phone screen": "ios-safe-area",
    "background jobs still run the previous release": "worker-restart",
    "OPS-1412": "worker-restart",
    "adding an index blocked writes in production": "index-lock",
}

# Nothing in LESSONS answers these.
UNRELATED: list[str] = [
    "best recipe for sourdough bread",
    "İstanbul'da hafta sonu hava nasıl olacak",
    "history of the Ottoman navy",
    "kuantum dolanıklık",
    "train a puppy to sit",
    "gitar akoru nasıl basılır",
]
