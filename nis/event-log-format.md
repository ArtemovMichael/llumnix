# Формат входных трасс и журнала событий симулятора

Контракт между генератором нагрузок (`workloads/`), движком симулятора и обработчиком метрик (`metrics/`). Оба формата — JSON Lines (UTF-8, один JSON-объект на строку), без внешних зависимостей Python.

## Входная трасса запросов (`trace.jsonl`)

Каждая строка описывает один запрос в порядке неубывания `arrival_time_s`:

```json
{"request_id": "r16", "arrival_time_s": 4.1, "input_tokens": 1920, "output_tokens": 64, "priority": "normal", "slo_s": 7.0}
```

| Поле | Тип | Обязательно | Описание |
| --- | --- | --- | --- |
| `request_id` | str | да | Уникальный идентификатор запроса |
| `arrival_time_s` | float | да | Время поступления, секунды (>= 0, неубывающее) |
| `input_tokens` | int | да | Длина входа в токенах (> 0) |
| `output_tokens` | int | да | Длина ответа в токенах (> 0, input + output <= 2048; известна только движку) |
| `priority` | normal / high | да | Класс приоритета |
| `slo_s` | float / null | нет | Порог полного времени обслуживания, с |

Рядом с трассой сохраняется `<stem>.meta.json` с параметрами генерации или отбора и контрольной суммой `sha256`.

## Журнал событий симулятора (`events.jsonl`)

### Заголовок запуска (строка 1, опционально)

```json
{
  "event_type": "run_meta",
  "schema_version": "1.0",
  "run_id": "kt2-with-migration",
  "policy": "llumnix",
  "migration_enabled": true,
  "instances": {"A": {"capacity_blocks": 963}, "B": {"capacity_blocks": 963}},
  "block_size_tokens": 16,
  "trace_path": "nis/data/kt2-paired-trace/trace.jsonl",
  "trace_sha256": "<sha256>",
  "profile_version": "llama7b-a10-kt1-fit"
}
```

Поле `instances.*.capacity_blocks` используется валидатором для проверки лимитов KV-памяти (`used_blocks + reserved_blocks <= capacity_blocks`).

### События симуляции

Каждая строка содержит `time` (модельное время, с), `seq` (строго возрастающий номер события) и `event_type`. Поле `memory` — словарь состояний затронутых экземпляров после события: `{"A": {"used_blocks": 108, "reserved_blocks": 0}}`. Виртуальный запас H в `memory` не включается.

| Тип события | Обязательные поля | Назначение |
| --- | --- | --- |
| `request_arrive` | `request_id`, `instance`, `priority` | Поступление запроса и начальное назначение на узел |
| `prefill_start` | `request_id`, `instance`, `memory` | Начало prefill с выделением блоков под известный контекст; начальное ожидание считается по первому `prefill_start` |
| `kv_update` | `memory` | Изменение занятых или зарезервированных блоков на шагах prefill/decode |
| `request_preempt` | `request_id`, `instance`, `memory` | Вытеснение активного запроса в очередь с освобождением KV-блоков |
| `migration_start` | `migration_id`, `request_id`, `src_instance`, `dst_instance`, `reserved_blocks`, `memory` | Начало копирования KV-кэша и резервирование блоков у получателя |
| `migration_pause_start` | `migration_id`, `request_id`, `src_instance`, `dst_instance` | Начало финальной паузы на источнике для докопирования остатка |
| `migration_complete` | `migration_id`, `request_id`, `src_instance`, `dst_instance`, `memory` (оба узла) | Атомарная смена владельца, освобождение памяти источника и перевод резерва в занятую память получателя |
| `migration_cancel` | `migration_id`, `request_id`, `src_instance`, `dst_instance`, `reason`, `memory` | Отмена переноса и освобождение резерва получателя |
| `request_finish` | `request_id`, `instance`, `memory` | Завершение запроса и освобождение его KV-блоков |
| `run_end` | `status` (`completed` / `incomplete`) | Завершение журнала (для `incomplete` указывается `stop_reason`) |

Для каждой успешной миграции обработчик выводит длительность копирования KV (`kv_copy_duration_s` из `copy_duration_s`, суммы `precopy_duration_s + final_copy_duration_s`, `precopy_duration_s + pause_duration_s` или `end_s - start_s`) и длительность паузы (`pause_duration_s` из поля или разницы меток `migration_complete` и `migration_pause_start`).

## Подключение в симуляторе

Движок может писать JSONL напрямую или использовать `EventLogger` с автонумерацией `seq` и `RunMeta.from_trace(...)` (вычисляет `trace_sha256`). Для сбора событий только в памяти используется `EventLogger(None, meta)`. Любому методу можно передать `extra={...}` для диагностических полей.

```python
from metrics.schema import EventLogger, RunMeta

meta = RunMeta.from_trace(
    "nis/data/kt2-paired-trace/trace.jsonl",
    run_id="kt2-with-migration",
    policy="llumnix",
    migration_enabled=True,
    instances={"A": {"capacity_blocks": 963}, "B": {"capacity_blocks": 963}},
    profile_version="llama7b-a10-kt1-fit",
    config={"migration_cost": 1.0, "mixed_step_factor": 1.0},
)

with EventLogger("runs/kt2_with_mig.jsonl", meta) as log:
    log.request_arrive(
        time=0.0, request_id="r00", instance="A", priority="normal",
        slo_s=15.0, input_tokens=1728, output_tokens=160,
    )
    log.prefill_start(time=0.0, request_id="r00", instance="A", memory={"A": (108, 0)})
    log.migration_start(
        time=6.1, migration_id="m1", request_id="r14",
        src_instance="A", dst_instance="B", reserved_blocks=112,
        memory={"B": (812, 112)},
    )
    log.migration_pause_start(
        time=6.48, migration_id="m1", request_id="r14",
        src_instance="A", dst_instance="B", precopy_duration_s=0.376,
    )
    log.migration_complete(
        time=6.505, migration_id="m1", request_id="r14",
        src_instance="A", dst_instance="B",
        copy_duration_s=0.401, pause_duration_s=0.025, copied_blocks=113,
        memory={"A": (764, 0), "B": (925, 0)},
    )
    log.run_end(time=11.3, status="completed")
```

## Команды проверки и обработки

Запускаются из корня репозитория:

```sh
python3 -m metrics verify-kt1
python3 -m metrics validate <path/to/events.jsonl>
python3 -m metrics analyze <path/to/events.jsonl> --format markdown
python3 -m metrics compare <no_mig.jsonl> <with_mig.jsonl> --waiting-request r16
python3 -m metrics aggregate --baseline <b0.jsonl> <b1.jsonl> --candidate <c0.jsonl> <c1.jsonl>
python3 -m workloads generate-kt2 --output nis/data/kt2-paired-trace/trace.jsonl
python3 -m workloads validate-trace nis/data/kt2-paired-trace/trace.jsonl --check-meta
python3 -m workloads generate-synthetic --count 1000 --rate 1.0 --cv 1.0 --p-long 0.2 --seed 0 --output /tmp/pilot.jsonl
python3 -m workloads calibrate-slo /tmp/pilot.jsonl --output /tmp/pilot_slo.json
python3 -m unittest discover -s tests -v
```
