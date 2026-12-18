# Заявки в веломастерскую

Я сделала классификатор для приёмщика веломастерской. Он подсказывает, что проверить в первую очередь. Например, по заявке "После прокола скинул колесо и теперь слетает цепь" модель предлагает проверить трансмиссию, хотя в тексте есть и колесо, и прокол.

Приёмщик видит одну категорию и сам решает, верна ли подсказка.

| Класс | Что проверить |
| --- | --- |
| wheel | колесо, шину, камеру |
| brake | тормоза |
| drive | трансмиссию |

Вариант В. Логистическая регрессия с TF-IDF на фрагментах слов правильно определила категорию в 16 случаях из 18. В [паспорте](project_passport.md) я разобрала обе ошибки. Данные лежат в репозитории, обучение идёт на CPU.

## Быстрый запуск

Команды для PowerShell 7. Нужны Git, Docker с Linux-контейнерами и Compose v2. Для первой сборки нужен интернет. Для сборки с Airflow рекомендую выделить Docker 4 ГБ памяти и 10 ГБ на диске. Для скриптов на хосте нужен Python 3.12. Если Python установлен через Windows Launcher, замените `python` на `py -3.12`.

```powershell
git clone https://github.com/natalyaalansi/bike-service.git
Set-Location bike-service
$env:CODE_VERSION = git rev-parse HEAD
docker compose build ml api
docker compose run --rm ml python -m pytest -q -p no:cacheprovider
docker compose run --rm ml python -m pipeline.evaluate short
docker compose run --rm ml python -m pipeline.run all short
docker compose up -d --wait api
python scripts/smoke.py short
```

Последняя команда проверяет состояние, версию, три класса и два отказа. Сервис открывается на [localhost:8000/docs](http://localhost:8000/docs). Для полного прогона с историей выпусков перейдите к разделу [Airflow и MLflow](#airflow-и-mlflow) сразу после клонирования.

При изменениях кода или CSV повторите сборку и задайте актуальный CODE_VERSION. Если переменная не задана, в MLflow попадёт метка local. Значения портов можно задать через .env по примеру [.env.example](.env.example). Если меняете API_PORT, задайте его также в сеансе PowerShell для smoke.py.

## Проверка качества

[Обучение](data/train.csv) и [проверка](eval/cases.csv) разделены заранее. Векторизатор строит словарь только на 48 учебных текстах. Для сравнения использую одни и те же 18 размеченных заявок и два некорректных ввода. [Правила разметки](eval/README.md) и [порог](pipeline/gate.py) зафиксированы в коммите 9730312.

| Признаки | Верно | Accuracy | Отказы | Выпуск |
| --- | ---: | ---: | ---: | --- |
| baseline, слова | 13/18 | 72,2% | 2/2 | заблокирован |
| long, фрагменты слов длиной 3-5 | 15/18 | 83,3% | 2/2 | разрешён |
| short, фрагменты длиной 2-4 | 16/18 | 88,9% | 2/2 | выбран |

На Windows можно сравнить модели в отдельном окружении без Docker.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m pipeline.evaluate baseline
$LASTEXITCODE
.\.venv\Scripts\python -m pipeline.evaluate long
.\.venv\Scripts\python -m pipeline.evaluate short
```

Команда печатает прогнозы и матрицу ошибок. Строки соответствуют разметке, столбцы прогнозу. Порядок указан в labels. Невалидные строки проверяются отдельно. При accuracy ниже 0,80 или ошибке на невалидном вводе код выхода 1, иначе 0.

## Airflow и MLflow

Запускаю [bike_release](dags/bike.py) вручную через `airflow dags test`. У каждого запуска свой каталог в томе models.

1. prepare копирует CSV и записывает хеши и версии в inputs.json.
2. evaluate обучает модель, создаёт eval.json и сохраняет эксперимент в MLflow.
3. validate проверяет отчёт и порог. При успехе появляется approved.json.
4. publish сверяет хеши, регистрирует модель и записывает её в releases с именем run ID. Файл current переключается последним.

```powershell
$env:CODE_VERSION = git rev-parse HEAD
docker compose build
docker compose run --rm airflow long
docker compose run --rm airflow baseline
docker compose run --rm airflow short
docker compose run --rm airflow short
docker compose run --rm --entrypoint python airflow /work/scripts/history.py
docker compose run --rm ml python scripts/experiments.py
docker compose up -d ml
docker compose up -d --force-recreate --wait api
python scripts/smoke.py short
```

Для baseline ожидается ошибка validate. Остальные команды выполняются по очереди. В [MLflow](http://localhost:5000) откройте Experiments, затем bike-repairs. В Models выберите одноимённую модель. Статус FINISHED у baseline означает, что оценка завершена. В Registry этой модели нет. После повтора short появится новый run с той же оценкой. Номера версий зависят от истории локального тома, а ID запусков каждый раз новые.

## API и логи

```powershell
$api = "http://127.0.0.1:8000"
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/version"
Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json; charset=utf-8" -Body '{"text":"Слетает цепь"}'
docker compose logs --no-log-prefix api
docker compose logs --no-log-prefix api | python scripts/summary.py
```

GET /health возвращает status со значением ok. GET /version показывает вариант признаков, run_id, registry_version и commit. POST /predict принимает только строку text до 300 символов с хотя бы одной буквой. В ответе на пример будут label со значением drive, version с ID запуска MLflow и request_id. Этот же ID есть в заголовке X-Request-ID. Неверная схема или пустая строка дают HTTP 422 до обращения к модели. Ошибка обработки даёт HTTP 500.

## Переключение версии

При старте API читает current. Уже запущенный процесс продолжает использовать модель в памяти. После запуска DAG можно вернуться к последней зарегистрированной версии long, проверить её и снова включить short.

```powershell
$history = docker compose run --rm ml python scripts/experiments.py | ConvertFrom-Json
$old = $history.runs | Where-Object { $_.params.variant -eq "long" -and $_.registry_version } | Select-Object -Last 1
$env:RELEASE_ID = $old.run_id
docker compose up -d --force-recreate --wait api
python scripts/smoke.py long

Remove-Item Env:RELEASE_ID
docker compose up -d --force-recreate --wait api
python scripts/smoke.py short
```

## Диагностика

- Нет state/current при старте API. Проверьте успешный publish и запустите контейнер заново.
- При несовпадении хеша API не загружает модель. Выберите исправный run через RELEASE_ID. Используйте только собственные артефакты, загрузка чужого pickle опасна.
- При ошибке database is locked дождитесь конца текущего запуска. У MLflow локальная SQLite, параллельную запись здесь не использую.
- Если порт занят, измените API_PORT или TRACKING_PORT. Для остановки выполните `docker compose down`. Именованные тома сохранятся.

[GitHub Actions](https://github.com/natalyaalansi/bike-service/actions/workflows/ci.yml) запускает [проверки](.github/workflows/ci.yml) при push и pull request. Вручную их можно запустить кнопкой Run workflow. После выпуска short в CI запускается baseline. Проверка проходит, если порог блокирует baseline, а текущая версия и список моделей в Registry остаются прежними. Затем smoke-test проверяет запущенный контейнер.

## Ограничения

Я выбирала признаки на том же небольшом наборе, на котором сравнивала качество. Оценку на новых данных пока не проводила. Для сообщений про вилку или раму модель тоже выберет один из трёх классов. Такие случаи и заявки с несколькими поломками нужно разбирать вручную.
