# Llumnix

Llumnix переносит выполняющиеся LLM-запросы вместе с KV-кэшем между экземплярами модели для балансировки нагрузки, дефрагментации памяти и поддержки приоритетов.

[Задание P24](https://distsys.ru/osukhoroslov/nis2/src/branch/main/project-tasks/p24-llumnix.md) по [статье Llumnix, OSDI 2024](https://www.usenix.org/system/files/osdi24-sun-biao.pdf)

Участники команды № 3:

- Артёмов Михаил
- Фоминых Дарья
- Шевляков Фёдор

Материалы КТ1:

- [Описание проекта](nis/project.md)
- [План эксперимента](nis/experiment-plan.md)
- [Отчёт КТ1](nis/checkpoints/01.md)
- [Ручные примеры политик](nis/checkpoints/01.md#расчётная-проверка)
- [Учебный расчёт метрик и способ повторения](nis/checkpoints/01.md#проверка-расчёта-метрик)
- [Модель и источник профилей](nis/checkpoints/01.md#модель-и-источник-профилей)

## Тесты

Для запуска тестов нужен Python 3.10+. Запускайте их из корня репозитория.

```sh
python3 -m unittest discover -s tests -v
```

Команда проверяет движок, планировщик, нагрузки, журналы и метрики.

## Движок и планировщик КТ2

`Simulator` из `simulator.engine` принимает трассу `TraceRequest` из
`workloads`. В `choose_node(time, nodes, request)` передаётся поступивший
запрос и состояние узлов, в `choose_migrations(time, nodes)` — только
состояние узлов. Время в секундах. Снимки содержат очередь, активные
запросы, занятые и зарезервированные блоки. Длины будущих ответов не
передаются. Первый callback возвращает имя узла, второй —
последовательность `MigrationDecision(request_id, source, destination)`.
Движок вызывает второй callback каждые 100 мс, пока есть запросы в работе.
Без второго callback переносы выключены.

Пример с фиксированным назначением одного запроса нужен для проверки
запуска и записи журнала:

```python
from metrics import RunMeta, write_event_log
from simulator.engine import Simulator
from workloads.trace import TraceRequest

capacities = {"A": 963, "B": 963}
instances = {name: {"capacity_blocks": size} for name, size in capacities.items()}
meta = RunMeta("engine-demo", "fixed", False, instances)
engine = Simulator(capacities, choose_node=lambda time, nodes, request: "A")
events = engine.run([TraceRequest("example", 0, 128, 32)])
write_event_log("/tmp/llumnix-engine.jsonl", meta, events)
```

[Материалы КТ2](nis/checkpoints/02.md) · [Формат трасс и журнала](nis/event-log-format.md) · [Воспроизведение замеров A10](nis/data/llama7b-a10-mixed/README.md)

## Запуск эксперимента КТ2

Из корня репозитория запустите на CPU с Python 3.10+:

```sh
python3 -m scripts.run_kt2 --output-dir /tmp/llumnix-kt2
```

Команда дважды запускает нагрузку из 17 запросов с одним правилом
назначения узлов. Во втором запуске включаются переносы. После проверки
журналов команда сохраняет `no_migration.jsonl` и `with_migration.jsonl`
в указанной папке и выводит время старта и ожидания `r16`, а также детали переноса.
