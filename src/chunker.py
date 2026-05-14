"""AST-aware code chunker using tree-sitter.

A chunk is a function, class, or module-level block - not an arbitrary character window.
Each chunk carries metadata so retrieval can produce `file:line` citations.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from tree_sitter_language_pack import get_parser

from .config import CHUNK_MAX_LINES


# Extension -> tree-sitter language name. Extend as needed.
LANG_BY_EXT = {
    ".py": "python",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".h": "cpp", ".hpp": "cpp",
    ".c": "c",
    ".ts": "typescript", ".tsx": "tsx",
    ".js": "javascript", ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
}

# Node kinds that constitute a "chunk" per language.
CHUNK_NODES = {
    "python":     {"function_definition", "class_definition"},
    "cpp":        {"function_definition", "class_specifier", "struct_specifier"},
    "c":          {"function_definition", "struct_specifier"},
    "typescript": {"function_declaration", "class_declaration", "method_definition"},
    "tsx":        {"function_declaration", "class_declaration", "method_definition"},
    "javascript": {"function_declaration", "class_declaration", "method_definition"},
    "go":         {"function_declaration", "method_declaration", "type_declaration"},
    "rust":       {"function_item", "impl_item", "struct_item", "enum_item"},
    "java":       {"method_declaration", "class_declaration", "interface_declaration"},
}


@dataclass
class Chunk:
    repo: str           # e.g. "PS1814/kvstore"
    path: str           # repo-relative file path
    language: str
    symbol: str         # function/class name, or "<module>"
    start_line: int     # 1-indexed, inclusive
    end_line: int       # 1-indexed, inclusive
    text: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}"


def _node_name(node) -> str:
    """Find the identifier child of a function/class node. Best-effort across languages."""
    for child in node.children:
        if child.type in ("identifier", "type_identifier", "name", "property_identifier"):
            return child.text.decode("utf-8", errors="replace")
    name_field = node.child_by_field_name("name")
    if name_field is not None:
        return name_field.text.decode("utf-8", errors="replace")
    return "<anonymous>"


def chunk_file(repo: str, path: Path, repo_root: Path) -> list[Chunk]:
    ext = path.suffix.lower()
    lang = LANG_BY_EXT.get(ext)
    if not lang:
        return []

    try:
        source = path.read_bytes()
    except (OSError, UnicodeDecodeError):
        return []

    try:
        parser = get_parser(lang)
        tree = parser.parse(source)
    except Exception:
        return []

    target_kinds = CHUNK_NODES.get(lang, set())
    chunks: list[Chunk] = []
    rel_path = str(path.relative_to(repo_root)).replace("\\", "/")

    def walk(node):
        if node.type in target_kinds:
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            if end_line - start_line + 1 <= CHUNK_MAX_LINES:
                text = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
                chunks.append(Chunk(
                    repo=repo,
                    path=rel_path,
                    language=lang,
                    symbol=_node_name(node),
                    start_line=start_line,
                    end_line=end_line,
                    text=text,
                ))
                return  # don't recurse into a chunked node
        for child in node.children:
            walk(child)

    walk(tree.root_node)

    # Fallback: if we found nothing, emit one chunk for the whole file.
    if not chunks and source:
        text = source.decode("utf-8", errors="replace")
        line_count = text.count("\n") + 1
        chunks.append(Chunk(
            repo=repo, path=rel_path, language=lang,
            symbol="<module>", start_line=1, end_line=line_count, text=text,
        ))

    return chunks


def chunk_repo(repo: str, repo_root: Path) -> list[Chunk]:
    """Walk a cloned repo and produce chunks for every supported source file."""
    chunks: list[Chunk] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        # Skip vendored / large dirs
        parts = set(path.parts)
        if parts & {".git", "node_modules", "build", "dist", "target", "vendor", ".venv"}:
            continue
        chunks.extend(chunk_file(repo, path, repo_root))
    return chunks
