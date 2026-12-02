# Замер группы с разной длиной контекста

Проверяем [модель времени шага](../../project.md#время-шага) на новом прогоне LLaMA-7B FP16 с двумя одновременно поданными запросами. Основная группа — 128 и 1024 токена. Контрольные группы — два запроса по 128 и по 1024 токена. Повторяем весь прогон на второй физической NVIDIA A10 того же хоста после завершения первого. Коэффициенты модели рассчитаны по данным КТ‑1.

## Результат

Все значения в мс. Для decode в этой таблице берём медиану средних по всем 127 шагам каждого повтора. В CSV длительности и ошибки даны по отдельным окнам.

| Длины входов | Prefill GPU 0 | Prefill GPU 1 | Prefill по формуле | Decode GPU 0 | Decode GPU 1 | Decode по формуле |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 + 128 | 63,95 | 63,01 | 66,44 | 31,23 | 31,17 | 30,88 |
| 128 + 1024 | 258,29 | 252,64 | 257,30 | 32,26 | 32,17 | 31,87 |
| 1024 + 1024 | 424,19 | 416,23 | 448,16 | 33,12 | 33,05 | 32,86 |

У группы 128 + 1024 среднее время decode в отдельных повторах составило 32,255–32,290 мс на GPU 0 и 32,157–32,197 мс на GPU 1. На обеих картах оно между двумя однородными контролями. Формула занижает среднее время decode в этой группе на 1,21% и 0,94% соответственно. Для отдельных окон ошибка составила от −1,46% до −1,08% на GPU 0 и от −1,20% до −0,80% на GPU 1. Для prefill прогноз ниже замера на 0,38% на GPU 0 и выше на 1,84% на GPU 1.

В [трассе GPU 0](runs.jsonl.gz) первый измеряемый повтор группы 128 + 1024 имеет `run_serial=6`. В `steps[1]` планировщик выделил по одному decode-токену запросам `measured-128-2-0-6-0` и `measured-1024-2-0-6-1` с предыдущими контекстами 128 и 1024. Оба запроса выдали свой второй токен в том же шаге. Его время — 32,94 мс, расчёт при `N=2` и `A=1154` даёт 31,73 мс. Проверка 127 общих шагов в каждом повторе и сравнение по окнам учитывают разброс времени отдельных шагов.

[Метаданные](metadata.json) фиксируют окружение, температуру, лимиты и контрольные суммы. Имена основных файлов одинаковы для [GPU 0](steps.csv) и [GPU 1](gpu1/steps.csv), трасса второй карты лежит в [gpu1/runs.jsonl.gz](gpu1/runs.jsonl.gz). Относительно КТ‑1 поменялся драйвер NVIDIA (615.71.10 вместо 570.144) и фактически выделенный размер пула KV (968 блоков вместо 963 без учёта служебного блока). CUDA в PyTorch 12.8 и основные настройки профиля совпадают. В посекундной телеметрии обеих карт флаги температурного троттлинга оставались неактивны.

## Методика

- Для каждой группы выполняем один прогрев и три измеряемых повтора. В измерениях циклически сдвигаем порядок групп. Перед прогревами скрипт проверяет загрузку модели, охлаждение GPU и границу между prefill и decode.
- Оба запроса добавляются до первого `LLMEngine.step()`. Каждому задаём 128 выходных токенов, greedy sampling, `ignore_eos=True`, без детокенизации. Входные ID создаёт `random.Random(20261103 + run_serial)` вызовами `randrange(1000, 30000)` в порядке подачи. В трассе сохранены `run_serial` и SHA‑256 от `json.dumps(prompts).encode()`.
- Используем синхронный in-process vLLM V1. `engine_step_wall_ms` измеряет `perf_counter` вокруг `LLMEngine.step()` и завершающего `torch.cuda.synchronize()`. CUDA-события вокруг `execute_model` дают дополнительное время `forward_executor_cuda_span_ms`. Коэффициенты КТ‑1 и сравнение основаны на `engine_step_wall_ms`. Prefill работает в eager, decode с CUDA Graphs, `torch.compile` выключен.
- Лимиты — 2048 новых токенов на шаг и 1024 на один запрос в prefill. Обе длины помещаются в один общий prefill. Этот шаг выдаёт первый токен каждого ответа, после него идут 127 общих шагов чистого decode. `--mixed-steps` проверяет ID обоих запросов, длины, предыдущие контексты и число запланированных токенов на каждом шаге. Для decode у каждого запроса `prompt_work=0`, `decode_work=1`. Гетерогенный по длине decode в этом опыте имеет `phase=decode`. Значение `phase=mixed` в трассе vLLM обозначает совместную обработку prompt- и decode-токенов. Симулятор разделяет эти фазы.
- Для decode берём окна с индексами 0–31, 32–63, 64–95 и 96–126. В каждом окне сначала усредняем времена шагов внутри повтора, затем берём медиану, минимум и максимум по трём повторам. Окно prefill содержит один шаг. Прогноз `a + bN + dA` вычисляем по той же геометрии, где `N` — число новых токенов и `A` — сумма пар внимания. Колонка `model_minus_measured_pct` показывает `100 × (прогноз − замер) / замер`.

## Воспроизведение

Команды выполняются из корня репозитория на Linux x86_64 с одной свободной NVIDIA A10, доступным `nvidia-smi` и драйвером, поддерживающим CUDA 12.8. Используется [vLLM 0.11.0](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html).

```bash
artifact=nis/data/llama7b-a10-mixed
revision=4782ad278652c7c71b72204d462d6d01eaaf7549
uv python install 3.11.17
uv venv --python 3.11.17 .venv-kt2
gzip -dc "$artifact/requirements-linux-x86_64.txt.gz" > .venv-kt2/requirements.txt
uv pip sync --python .venv-kt2/bin/python .venv-kt2/requirements.txt
uv pip check --python .venv-kt2/bin/python
uvx --from huggingface-hub==0.36.0 hf download huggyllama/llama-7b \
  --revision "$revision" --local-dir llama-7b \
  --include '*.safetensors' '*.json' '*.model'
(cd llama-7b && sha256sum --check "../$artifact/model.sha256")
TZ=UTC HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  .venv-kt2/bin/python scripts/profile_llama.py \
  --model llama-7b --output profile-kt2 --gpu 0 --mixed --repeats 3
gzip -n -c profile-kt2/runs.jsonl > profile-kt2/runs.jsonl.gz
python3 scripts/profile_llama.py --mixed-steps profile-kt2/runs.jsonl.gz \
  --output profile-kt2/steps.csv
```

Для второй карты после окончания первого прогона выполните те же команды с `--gpu 1` и новым выходным каталогом.

```bash
TZ=UTC HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  .venv-kt2/bin/python scripts/profile_llama.py \
  --model llama-7b --output profile-kt2-gpu1 --gpu 1 --mixed --repeats 3
gzip -n -c profile-kt2-gpu1/runs.jsonl > profile-kt2-gpu1/runs.jsonl.gz
python3 scripts/profile_llama.py --mixed-steps profile-kt2-gpu1/runs.jsonl.gz \
  --output profile-kt2-gpu1/steps.csv
```

Для проверки сохранённых трасс и воспроизведения CSV достаточно Python 3.
В `metadata.json` сохранены коэффициенты и хэш профайлера на момент замера.
При пересчёте CSV скрипт использует [текущую модель A10](../../../scripts/a10_profile.py).

```bash
artifact=nis/data/llama7b-a10-mixed
python3 scripts/profile_llama.py --self-check
for run in "$artifact" "$artifact/gpu1"; do
  python3 scripts/profile_llama.py --mixed-steps "$run/runs.jsonl.gz" \
    --output /tmp/llumnix-kt2-steps.csv
  cmp "$run/steps.csv" /tmp/llumnix-kt2-steps.csv
done
```

Числа для общей таблицы восстанавливаются напрямую из сохранённых повторов.

```bash
python3 - <<'PY'
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

root = Path("nis/data/llama7b-a10-mixed")
print("GPU  input lengths  prefill ms  decode ms/step")
for index, directory in enumerate((root, root / "gpu1")):
    groups = defaultdict(list)
    with gzip.open(directory / "runs.jsonl.gz", "rt") as source:
        for line in source:
            row = json.loads(line)
            if row["kind"] == "measured" and row["status"] == "ok":
                lengths = tuple(req["prompt_tokens"] for req in row["steps"][0]["scheduled"])
                groups[lengths].append((row["prefill_engine_ms"], row["decode_engine_step_mean_ms"]))
    for lengths, rows in sorted(groups.items()):
        prefill, decode = map(median, zip(*rows))
        print(f"{index}    {str(lengths):14} {prefill:10.3f}  {decode:14.3f}")
PY
```
