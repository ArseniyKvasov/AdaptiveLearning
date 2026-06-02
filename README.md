# Adaptive Learning

Платформа для анализа учебных записей и построения адаптивного обучения.

Система умеет:
- загружать аудио/видео преподавателя;
- запускать асинхронную обработку записи;
- делать транскрипцию по чанкам;
- собирать конспект, тест и практику;
- показывать аналитику для преподавателя;

## Архитектура

- **`backend/`** — основное FastAPI-приложение, API, хранилище, websocket-обновления;
- **`worker/`** — фоновый пайплайн генерации;
- **`ml_reference/`** — локальная ML-заглушка с контрактом, совместимым с основным приложением;
- **`contracts/`** — схемы и соглашения между сервисами;
- **`web/`** — единый фронтенд для преподавателя и ученика;
- **`deployment/`** — готовые конфигурации для развёртывания, в том числе Nginx;
- **`tests/`** — тесты контрактов и API.

## Требования

- Python **3.9+**
- `ffmpeg` и `ffprobe` в `PATH`
- `pip`
- для production — **Docker** и **Docker Compose**

## Быстрый старт локально

### 1. Клонировать проект

```bash
git clone <repo-url>
cd "Adaptive Learning"
```

### 2. Создать виртуальное окружение и установить зависимости

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Настроить переменные окружения

Скопируйте шаблон:

```bash
cp .env.example .env
```

Для локальной разработки обычно достаточно:

```env
APP_ENV=development
DATABASE_URL=sqlite:///./data/app.db
REDIS_URL=
SESSION_SECRET=change-me
ML_URL=http://127.0.0.1:8081
ML_API_KEY=
ML_SCHEMA_VERSION=v1
MAX_INFLIGHT_ML=4
UPLOAD_DIR=./data/uploads
PORT=8090
```

### 4. Запустить ML-reference сервис

В отдельном терминале:

```bash
source .venv/bin/activate
uvicorn ml_reference.app:app --host 0.0.0.0 --port 8081
```

Проверка:

```bash
curl http://127.0.0.1:8081/health
```

### 5. Запустить backend

В отдельном терминале:

```bash
source .venv/bin/activate
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8090
```

### 6. Запустить worker

Пайплайн обработки запускается фоновым воркером:

```bash
source .venv/bin/activate
python -m worker.runner
```

### 7. Открыть приложение

Откройте в браузере:

- `http://127.0.0.1:8090/` — основная страница;
- `http://127.0.0.1:8090/teacher` — интерфейс преподавателя;
- `http://127.0.0.1:8090/material/{generation_id}` — student-view по ссылке.

## Запуск через Docker Compose

Для полного стека (backend + worker + ML reference + PostgreSQL + Redis):

Перед запуском создайте `.env` по образцу `.env.example`. Для продакшена важно задать:

- `PORT` — внешний порт, который будет опубликован на хосте;
- `ML_URL` — адрес ML-сервиса, который будет использовать backend и worker.

Пример для локального compose-стека:

```env
PORT=8093
ML_URL=http://ml:8081
```

```bash
docker compose up -d --build
```

После запуска:

- backend: `http://127.0.0.1:8090`
- ML reference: `http://127.0.0.1:8081`

Остановить стек:

```bash
docker compose down
```

Если на сервере уже запущен внешний Redis, можно переиспользовать его без запуска отдельного контейнера, указав:

```env
REDIS_URL=redis://host.docker.internal:6379/0
```

На Linux этот адрес уже проброшен через `extra_hosts`, поэтому контейнеры смогут достучаться до Redis на хосте.

## Развёртывание через Nginx

В папке `deployment/` лежит готовый конфиг `deployment/nginx.conf` для reverse proxy на backend.

### 1. Скопировать конфиг

Если Nginx ещё не установлен:

```bash
sudo apt update
sudo apt install -y nginx
```

```bash
sudo cp deployment/nginx.conf /etc/nginx/sites-available/adaptive-learning.conf
```

### 2. Указать домен

Откройте файл `/etc/nginx/sites-available/adaptive-learning.conf` и замените:

```nginx
server_name _;
```

на ваш домен или IP, например:

```nginx
server_name example.com www.example.com;
```

### 3. Подключить сайт

```bash
sudo ln -s /etc/nginx/sites-available/adaptive-learning.conf /etc/nginx/sites-enabled/adaptive-learning.conf
```

### 4. Проверить и перезагрузить Nginx

```bash
sudo nginx -t
sudo systemctl reload nginx
```

### 5. Что должно быть запущено

Конфигурация проксирует запросы на локальный backend:

- backend должен быть доступен на `127.0.0.1:8090`;
- если используете Docker Compose, убедитесь, что контейнер `app` публикует порт `8090:8090`;
- websocket `/ws/generations` также уже проксируется.

### 6. При необходимости — HTTPS

После установки конфигурации можно подключить TLS через `certbot` или другой ACME-клиент и заменить `listen 80;` на HTTPS-конфигурацию с сертификатом.

## Конфигурация

Основные переменные:

- `APP_ENV` — окружение (`development` / `production`);
- `DATABASE_URL` — строка подключения к БД;
- `REDIS_URL` — Redis для очередей и realtime-обновлений;
- `SESSION_SECRET` — секрет сессии;
- `ML_URL` — адрес ML-сервиса; в Docker Compose задаётся через `.env`;
- `ML_API_KEY` — ключ доступа к ML;
- `ML_SCHEMA_VERSION` — версия схемы ML-контракта (`v1`);
- `UPLOAD_DIR` — каталог для загруженных файлов;
- `MAX_INFLIGHT_ML` — лимит параллельных ML-запросов;
- `PORT` — внешний порт Docker/Compose, публикуемый на хосте.

## Тесты

Запуск тестов:

```bash
pytest -q
```

## Краткий сценарий работы

1. Преподаватель загружает запись урока.
2. Backend ставит задачу в очередь.
3. Worker режет запись на чанки, отправляет их в ML и собирает результат.
4. На основе транскрипта формируются:
   - конспект;
   - тест;
   - аналитика;
   - практические материалы.
5. Ученик открывает ссылку на материал, проходит тест и практику.

## Полезные ссылки

- `/health` — health-check backend;
- `/api/generations` — список материалов;
- `/api/generations/{generation_id}` — данные конкретной генерации;
- `/api/student/{generation_id}` — student-метаданные и результаты;
- `/ws/generations` — websocket-обновления.
