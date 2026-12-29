# webapp.md — веб-слой wordcracker (S6+)

Сервис `wordcracker-api` (FastAPI, :8000) + React SPA (`web/`). Параллелен
`chat_server` (:8890) — тот же образ и v2-движок, другой HTTP-слой.
Решения: `docs/v2/decisions.md` → D17 (стек), D18 (раздача статики).

## Архитектура

```
Браузер (React SPA, Vite; prod — статика с того же :8000)
   │  fetch POST /api/query   (стрим тела ответа; НЕ EventSource — он GET-only)
   ▼
FastAPI api/main.py  →  scripts/api_loop.stream_answer()
   │  sync-генератор в threadpool; SSE-кадры
   ▼
scripts/v2/rag_v2.ask_stream(stream_render=True, skip_render=data_only)
   │  planner → router → tools → renderer (stream) → critic/audit
   ▼
Ollama НАТИВНЫЙ /api/chat (НИКОГДА /v1 — теряет tool-call дельты) + ChromaDB
```

## Контракт API

### `POST /api/query`

```json
{ "question": "string", "data_only": false }
```

Оба сервиса используют до 50 последних реплик (до 64 КиБ UTF-8). Принимаются только роли user и assistant с непустым текстом. Историю передаёт клиент.
Ответ — `text/event-stream`.

| event | data | смысл |
|-------|------|-------|
| `thinking` | `{"delta"}` | размышления модели; клиент прячет по умолчанию (Q1) |
| `token` | `{"delta"}` | дельта финального ответа (markdown) |
| `tool_call` | `{"name","args"}` | вызов инструмента |
| `tool_result` | `{"name","elapsed","ok"}` | elapsed в секундах |
| `table` | `{"tool","columns","rows","col_meta"?}` | структурные данные; ячейки — нативные скаляры (N1) |
| `trace` | `{"kind",...}` | v2-события (intent/plan/v4_plan/critic/clarify/…) для трасс-блока |
| `error` | `{"message","kind"}` | ошибка; после неё ВСЁ РАВНО придёт `done` |
| `done` | envelope ↓ | **всегда последний кадр** |

**Envelope `done`:**

```json
{
  "query_id": "uuid",
  "answer_md": "...",
  "tables": [ {"tool","columns","rows","col_meta"?} ],
  "entities": [],
  "tool_trace": [ {"name","args","elapsed","ok"} ],
  "data_only": false,
  "stop_reason": "complete | max_iterations | tool_error"
}
```

Правила для клиента:
- **`done` — источник истины**: стримленные `table`-события замещаются
  `envelope.tables`, накопленные `token`-дельты — `envelope.answer_md`
  (критик/аудит дописывают аннотации после стрима).
- `stop_reason` ≠ событие `error`: `max_iterations` → мягкая плашка, не error-UI (Q2).
- Неизвестные `event`/`kind` молча игнорировать (forward-compat).
- `entities` всегда `[]` до S10 — поле есть, парсер не переписывать потом.

### Как читать стрим на клиенте

`fetch POST` → `response.body.getReader()` + `TextDecoder` → буфер →
кадры резать **и по `\r\n\r\n`, и по `\n\n`** (fastapi.sse шлёт `\n`,
sse-starlette — `\r\n`) → из кадра `event:` + склейка `data:`-строк →
JSON.parse → диспатч. Реализация: `web/src/sse.ts`.

### `POST /api/export/xlsx`

```json
{ "tables": [ {"tool","columns","rows"} ], "filename": "wordcracker_export.xlsx" }
```

Файл `.xlsx`, один лист на таблицу (имя = `tool`: ≤31 символ, `[]:*?/\` → `_`,
дубли — `_2/_3`). Числа остаются числами (N1). В S7 переключим на `?query_id=` из БД.

### `GET /api/health` / `GET /api/ready`

- `/api/health` — чистый liveness, **это** docker healthcheck. Ollama НЕ
  проверяет (иначе рестарт Ollama → restart-петля api). (Q3)
- `/api/ready` — readiness: Ollama reachable + эмбеддер прогрет; 503 пока нет.
  Для смоука/оператора, в healthcheck НЕ вешать.

## B105 — кликабельные ячейки

`table.col_meta = {"<колонка>": {"kind": "book"|"word", "id_col": "pg_id"?}}`
(опционально; без него ячейка просто не кликабельна). Фронт ставит
`data-query="book:PG1342"` / `"word:ardour"` и по клику отправляет шаблонный
запрос в чат. Расширенный UX (шаблоны, hover) — S6.5/S7.

## Задокументированные упрощения S6

- **`data_only` = «стоп после первого набора тулов»**: рендер, критик и
  numeric-аудит пропускаются; многошаговые планы не продолжаются. Clarify /
  out-of-scope текст приходит и в data_only (юзер должен видеть вопрос).
- **disconnect** = отмена в пределах ~одного токена: закрытие соединения →
  GeneratorExit → `cancel_event` → Ollama абортит генерацию на следующем чанке.
- **`keep_alive=-1`** пинит qwen3 в VRAM навсегда — ок для выделенной 3090;
  появятся другие модели → пересмотреть на конечное значение.
- **VRAM-бюджет (N2)**: эмбеддер запросов на CUDA с авто-фолбэком на CPU
  (`rag_tools._resolve_embedder_device`); 3090 24GB = qwen3:14b ≈ 11.7GB
  pinned + эмбеддер/reranker ≤ 3GB. **mem-limit api-контейнера не выставлен
  намеренно** — сначала замер RSS/VRAM под реальным `semantic_search`
  (`docker stats` + `nvidia-smi`), цифры в `infra.md`, лимит follow-up-коммитом.
- SPA catch-all отсутствует (один экран); `/api/*` роуты регистрируются до
  маунта статики.

## Dev-цикл

```bash
# бэкенд (нужны fastapi/uvicorn/openpyxl + остальной стек)
uvicorn api.main:app --reload --port 8000
# фронт: Vite dev-сервер :5173, /api проксируется на :8000
cd web && npm install && npm run dev
# typecheck фронта (build её не гоняет — см. package.json)
cd web && npm run typecheck
# тесты веб-слоя (без Ollama/Chroma/GPU)
python -m pytest tests/webapp -q
```

Прод: образ собирает фронт в multi-stage (`Dockerfile` → stage `webbuild`),
FastAPI раздаёт `web/dist` через StaticFiles. nginx-сайдкара нет (D18).

## Smoke

```bash
docker compose ps                      # ollama, chat, admin, wordcracker-api — Up
curl -s localhost:8000/api/health      # {"ok": true, ...} мгновенно
curl -s localhost:8000/api/ready       # 503 → 200 после прогрева
curl -N -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"дай статистику по автору Достоевский"}'        # …→ done
curl -N -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"топ-15 биграмм Достоевского","data_only":true}' # table+done, без token
curl -s -X POST localhost:8000/api/export/xlsx -H 'Content-Type: application/json' \
  -d '{"tables":[{"tool":"t","columns":["a","b"],"rows":[[1,2]]}]}' -o out.xlsx
python -c "import openpyxl; print(openpyxl.load_workbook('out.xlsx').sheetnames)"
```

В логе api при старте: `embedder device: cuda` (или WARNING + cpu-фолбэк).

## Диалог и проверяемые ограничения (2.7.41)

Уточнения меняют соответствующие параметры последнего связного запроса.
Для подбора книг сохраняются язык, страна автора, CEFR и размер выдачи.
Новый вопрос разрывает цепочку. При переходе к другому изданию используется
его собственный PG ID. Вопрос об одном самом частом слове показывает также
результат с учётом стоп-слов.

При уточнении про список принимается одна таблица с первым столбцом
«Слово» или «Word» из последнего ответа. Движок обрабатывает до 50 английских
слов. При неоднозначном выборе или превышении лимита он просит уточнение.

* Для употребительности ориентиром служит локальный [wordfreq 3.1.1](https://github.com/rspeer/wordfreq)
  с [данными до 2021 года](https://github.com/rspeer/wordfreq/blob/master/SUNSET.md).
  Порог 10 вхождений на миллион (Zipf ≥ 4) выбран для интерфейса.
  Оценка относится к словоформе в целом. Она не подтверждает употребление
  сегодня, конкретное значение или динамику. Отсутствие оценки выводится отдельно.
  Производные таблицы частот распространяются на условиях
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Источники включают Robyn Speer (wordfreq), Google Books Ngram Viewer и
  SUBTLEX (Marc Brysbaert и Boris New). В Docker зависимости уже установлены.
  Зависимость для локального запуска входит в `requirements.lock`.
* Для динамики по книгам используется общий проход по счётчикам слов.
  Приближённая датировка и пропуски отражаются в результате. При явном запросе
  года издания в сравнении списка используются только известные даты публикации.

Стрим отправляет событие `tool_call` до запуска шага. Событие содержит
`step_idx` и `total`. При остановке по бюджету или сбое части расчётов
проверяйте `partial` и `stop_reason` в итоговом событии. Неполный результат
не получает отметку об успешной проверке.

## Блокнот и ветки диалога в 3.0

Оба интерфейса умеют открыть прошлый результат, отметить слова, выполнить действие
и продолжить с новой таблицей. Например, из характерной лексики Уайльда можно
выбрать `charm` и `realism`, сравнить с Диккенсом, вернуться к исходному списку
и запросить цитаты. «Очистить» убирает результаты работы, подборки остаются.
Частотность wordfreq основана на источниках до 2021 года. Перевод и CEFR
помечены как оценки модели. Для сравнений указываются фактические объёмы выборок.

### Запрос

`/api/chat`, `/api/chat/stream` и `/api/query` принимают необязательное поле `research`.
У нового диалога `source` равен `null`. Состояние можно передать в следующем виде.

```json
{
  "question": "Сравни с Диккенсом",
  "research": {
    "version": 1,
    "source": {
      "id": "r1",
      "words": ["artistic", "charm", "realism"],
      "scope": {"intent": "author_vocab", "author_label": "wilde"}
    },
    "selected": ["charm", "realism"],
    "action": "compare",
    "params": {"author": "Oscar Wilde", "author2": "Charles Dickens"}
  }
}
```

* `id` связывает результаты. Сервер вычисляет данные заново, принимает только
  проверенные поля и не ищет объекты других пользователей по этому идентификатору.
* Пустой выбор означает весь список. Подмножество обрабатывается в исходном порядке.
  Для `translate` и `level` предел равен 30, для остальных действий 50.
* `usage`, `common`, `translate`, `level` работают без параметров. Для `period` обязательны
  `year_from` и `year_to`, допустимы `basis` со значениями `auto` и `pub_year`.
  `examples` ищет по корпусу, автору (`author`) или изданию (`pg_id`).
  `compare` принимает автора и опционально второго автора. По умолчанию база сравнения —
  английский корпус SPGC.
* Без `action` общий планировщик разбирает вопрос и уточнения к активному результату.
  Запросы старых клиентов без `research` продолжают использовать ограниченную переписку.
* Из ответа или события `done` сохраните `research.result` и передайте только
  `id`, `words`, `scope` как следующий источник. `parent_id` указывает предка.
  Не меняйте источник при отмене, ошибке, неполном результате, отсутствии поля
  или `keep: true`. Явный `result: null` без `keep` снимает выбор.
  Ограничение протокола для таблиц одного снимка составляет 64 КиБ.

### Вход через Google

При отсутствии `WC_GOOGLE_CLIENT_ID` и `WC_ACCOUNT_DB` данные остаются в браузере.
Этот режим рассчитан на закрытый стенд. Пустые значения включают проверку конфигурации,
и при ошибке доступ к защищённым операциям закрывается.

Создайте [веб-клиент Google Identity Services](https://developers.google.com/identity/gsi/web/guides/get-google-api-clientid)
для точного HTTPS origin. Интерфейс использует JS callback и публичный идентификатор.
Задайте обоим сервисам один и тот же каталог на локальном диске с правами доступа
только у владельца. Разместите его вне корпуса, статики и каталогов экспорта.
Следующий файл подключается дополнительным аргументом `-f` только для режима аккаунтов.

```yaml
x-accounts: &accounts
  environment:
    WC_GOOGLE_CLIENT_ID: ${WC_GOOGLE_CLIENT_ID:?set the public Web client ID}
    WC_PUBLIC_ORIGIN: https://slovoeb.net
    WC_ACCOUNT_DB: /workspace/accounts/wordcracker.sqlite
  volumes:
    - /srv/wordcracker-accounts:/workspace/accounts
services:
  chat: *accounts
  api: *accounts
```

После сборки проверьте объединённую конфигурацию обеих служб. Для проверки маршрутов
и существующих анонимных проб используйте приватный стенд с тем же образом.
После включения входа запрос без сеанса с правильным Origin должен возвращать 401,
а с неверным Origin — 403. Старый сценарий деплоя с анонимными пробами для такого
режима неприменим. Существующая внешняя защита стенда управляется отдельно.

Клиент вызывает POST `/api/account/bootstrap` с JSON и `X-WC-Client: 1`, передаёт
`nonce` в Google и отправляет `credential` с `nonce` на `/api/account/google`.
Сервер выполняет [проверку ID-токена](https://developers.google.com/identity/gsi/web/guides/verify-google-id-token)
и одноразового подтверждения браузера. При первом входе создаётся запись по `sub`.
Сеанс действует 7 дней. Для запросов к чату, выгрузке, сохранению и выходу нужны
cookie сеанса и `X-WC-CSRF` из повторного bootstrap. Серверу нужен HTTPS-доступ
к сертификатам Google. Вход с настоящим аккаунтом проверяется на разрешённом origin.

`/api/account/notebook` принимает `state` и `revision`. При конфликте версии сервер
отвечает 409 и сохраняет более свежую копию. Блокнот хранит до 150 результатов,
50 подборок по 200 слов и выбор пользователя, общий размер с обёрткой до 2 МиБ.
При повторном входе открываются сохранённые результаты. Служебные реплики, отменённые
запросы и старая локальная история других пользователей не импортируются.
`/api/account/logout` завершает текущий сеанс. Отдельные эксплуатационные журналы
подчиняются настройкам сервера.
