"""Write the compiled LangGraph as a Mermaid diagram to docs/graph.mmd (no LLM or index needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.graph import build_graph  # noqa: E402
from app.config import ROOT, Settings  # noqa: E402


def main() -> None:
    graph = build_graph(service=None, llm=None, settings=Settings(_env_file=None))  # nodes are not executed
    mermaid = graph.get_graph().draw_mermaid()
    out = ROOT / "docs" / "graph.mmd"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(mermaid, encoding="utf-8")
    print(mermaid)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
