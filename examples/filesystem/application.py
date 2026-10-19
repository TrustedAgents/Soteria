from pathlib import Path

from soteria import Soteria
from soteria.adapters.execution import CallableExecutor

from .plans import FilePlans
from .policies import FilePolicies
from .task import TASK
from .tools import READ, WRITE, FileTools


def make_engine(directory, *, dafny=None):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def target(path):
        candidate = (root / path).resolve()
        candidate.relative_to(root)
        return candidate

    def write(path, text):
        target(path).write_text(text, encoding="utf-8")

    def read(path):
        return target(path).read_text(encoding="utf-8")

    return Soteria(
        tools=(FileTools(),),
        plans=(FilePlans(),),
        policies=(FilePolicies(),),
        task_types=(TASK,),
        executor=CallableExecutor(FileTools.tools, {WRITE.id: write, READ.id: read}),
        dafny=dafny,
    )
