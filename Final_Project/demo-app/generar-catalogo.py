import json
import re
from pathlib import Path


app = Path(__file__).resolve().parent
archive = app.parent / "results" / "runs"
runs = []

for log in sorted(archive.rglob("rounds.jsonl")):
    folder = log.parent
    summary_path = folder / "summary.json"
    config = json.loads(summary_path.read_text(encoding="utf-8"))["config"] if summary_path.is_file() else {}
    samples = []
    for image in sorted(folder.glob("samples_*.png")):
        match = re.fullmatch(r"samples_(\d+)\.png", image.name)
        if match:
            samples.append({"round": int(match[1]), "file": image.name})
    runs.append({
        "id": folder.relative_to(archive).as_posix(),
        "name": folder.name,
        "dataset": config.get("dataset"),
        "mode": config.get("mode"),
        "batchSize": config.get("batch_size"),
        "samples": sorted(samples, key=lambda entry: entry["round"]),
    })

(app / "catalogo.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
print(f"{len(runs)} runs catalogados")
