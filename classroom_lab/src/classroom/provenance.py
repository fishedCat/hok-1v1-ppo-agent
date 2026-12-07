import hashlib
import shutil
from pathlib import Path
from . import paths


def source_snapshot(out,entry):
    root=paths.ROOT
    # Follow the actually imported package (including a frozen demo bundle).
    files=list(Path(__file__).resolve().parent.glob('*.py'))+[Path(entry).resolve()]
    launcher=root/'scripts/run-strategy.sh'
    if launcher.exists():
        files.append(launcher)
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for p in files:
        destination=Path(out)/'source_snapshot'/p.relative_to(root)
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(str(p),str(destination))
    return hashes
