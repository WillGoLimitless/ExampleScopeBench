# ExampleScopeBench

This package contains the 10,000-instance English/Chinese benchmark, model
inference scripts, and archived model metrics.

```text
data/             Benchmark data: examplescope.jsonl
scripts/          Local and API inference
paper_metrics/    Archived model metrics
requirements.txt
README.md
```

Use Python 3.10+ and install the dependencies:

```bash
pip install -r requirements.txt
```

Run a local model:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_inference.py --backend local --model /path/to/model
```

Run an OpenAI-compatible API model (PowerShell):

```powershell
$env:OPENAI_API_KEY = 'YOUR_KEY'
python scripts/run_inference.py --backend api --model gpt-4o-mini
```

On Linux, use `export OPENAI_API_KEY='YOUR_KEY'`. For a custom endpoint, add
`--base-url https://your-endpoint/v1`. The endpoint must support chat completions
with temperature 0 and `max_tokens`.

Defaults: temperature 0 and a 256-token output limit. The script reports EM and
mean instance-level set F1 and saves `metrics.json` under
`../ExampleScopeBench_results/<model>_<run-id>/`. EM compares complete sets;
matching empty sets receive full credit and malformed outputs receive zero.
Run settings and aggregate progress are saved for resuming with the same command.
Use `--data` to select an input JSONL file, `--max-tokens` to change the output
limit, or `--output /path/to/results` to select an output directory outside this
package.
