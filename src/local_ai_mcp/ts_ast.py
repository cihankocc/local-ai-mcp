"""Multi-language Tree-sitter AST extractor for accurate call & inheritance graphs."""

from __future__ import annotations

import re
from typing import Any

try:
    from tree_sitter_language_pack import get_parser as _ts_get_parser

    TREE_SITTER_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime fallback
    _ts_get_parser = None
    TREE_SITTER_AVAILABLE = False

_EXT_TO_LANG: dict[str, str] = {
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cu": "cpp",
    ".cuh": "cpp",
    ".ino": "cpp",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".cs": "csharp",
    ".rs": "rust",
    ".go": "go",
    ".dart": "dart",
}

_PARSER_CACHE: dict[str, Any] = {}

_IGNORED_CALLS = {
    "if",
    "for",
    "while",
    "switch",
    "when",
    "return",
    "sizeof",
    "alignof",
    "decltype",
    "typeof",
    "catch",
    "throw",
    "new",
    "delete",
    "super",
    "this",
    "self",
    "assert",
    "print",
    "println",
}

_CLASS_NODE_TYPES = {
    "class_specifier",
    "struct_specifier",
    "class_declaration",
    "class_definition",
    "object_declaration",
    "interface_declaration",
    "struct_declaration",
    "record_declaration",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "type_spec",
}

_FUNC_NODE_TYPES = {
    "function_definition",
    "function_declaration",
    "method_declaration",
    "method_definition",
    "constructor_declaration",
    "secondary_constructor",
    "function_item",
}

_CALL_NODE_TYPES = {
    "call_expression",
    "method_invocation",
    "invocation_expression",
    "macro_invocation",
}

_COMMENT_AND_STRING_TYPES = {
    "comment",
    "line_comment",
    "block_comment",
    "multiline_comment",
    "string_literal",
    "string",
    "template_string",
    "raw_string_literal",
    "char_literal",
    "character_literal",
}

_BASE_CLAUSE_TYPES = {
    "base_class_clause",
    "class_heritage",
    "superclass",
    "superclasses",
    "super_interfaces",
    "interfaces",
    "base_list",
    "delegation_specifier",
    "delegation_specifiers",
}


def _get_cached_parser(ext: str) -> Any | None:
    if not TREE_SITTER_AVAILABLE or _ts_get_parser is None:
        return None
    lang = _EXT_TO_LANG.get(ext.lower())
    if not lang:
        return None
    if lang not in _PARSER_CACHE:
        try:
            _PARSER_CACHE[lang] = _ts_get_parser(lang)
        except Exception:
            _PARSER_CACHE[lang] = None
    return _PARSER_CACHE[lang]


def _node_text(node: Any, raw_bytes: bytes) -> str:
    return raw_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _first_ident(node: Any, raw_bytes: bytes, prefer_types: tuple[str, ...]) -> str | None:
    if node is None:
        return None
    for ptype in prefer_types:
        stack = [node]
        while stack:
            cur = stack.pop(0)
            if cur.type == ptype:
                txt = _node_text(cur, raw_bytes).strip()
                if txt:
                    return txt
            stack.extend(cur.children)
    return None


def _extract_class_name_and_bases(node: Any, raw_bytes: bytes, lang: str) -> tuple[str | None, list[str], bool]:
    """Return (class_name, base_names, has_body)."""
    # Skip forward declarations in C/C++ (no body node)
    if node.type in {"class_specifier", "struct_specifier"}:
        has_body = any(c.type in {"field_declaration_list", "declaration_list"} for c in node.children)
        if not has_body:
            return None, [], False

    if node.type == "type_spec":
        has_struct_or_iface = any(c.type in {"struct_type", "interface_type"} for c in node.children)
        if not has_struct_or_iface:
            return None, [], False

    name_node = node.child_by_field_name("name") or node.child_by_field_name("type")
    name: str | None = None
    if name_node is not None:
        name = _first_ident(
            name_node,
            raw_bytes,
            ("type_identifier", "simple_identifier", "identifier"),
        )
    if not name:
        for child in node.children:
            if child.type in _BASE_CLAUSE_TYPES or "body" in child.type or "list" in child.type:
                continue
            if child.type in {"type_identifier", "simple_identifier", "identifier"}:
                name = _node_text(child, raw_bytes).strip()
                break

    bases: list[str] = []
    for child in node.children:
        if child.type in _BASE_CLAUSE_TYPES:
            text_chunk = _node_text(child, raw_bytes)
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", text_chunk):
                cand = m.group(1)
                if cand not in {"public", "private", "protected", "virtual", "extends", "implements", "where"} and cand != name:
                    if cand not in bases:
                        bases.append(cand)
    return name, bases, True


def _extract_func_name_and_receiver(node: Any, raw_bytes: bytes, lang: str) -> tuple[str | None, str | None]:
    """Return (func_name, optional_go_receiver_type)."""
    receiver_type: str | None = None
    if lang == "go" and node.type == "method_declaration":
        recv = node.child_by_field_name("receiver")
        if recv is not None:
            receiver_type = _first_ident(recv, raw_bytes, ("type_identifier",))

    name_node = node.child_by_field_name("name") or node.child_by_field_name("declarator")
    if name_node is not None:
        # In C/C++, declarator can contain parameters too; find innermost function declarator identifier
        if name_node.type == "function_declarator":
            inner = name_node.child_by_field_name("declarator") or name_node
            fn_name = _first_ident(
                inner,
                raw_bytes,
                ("field_identifier", "identifier", "destructor_name", "operator_name"),
            )
            # Handle Out-of-line C++ Class::method -> keep tail name as func_name
            if fn_name and "::" in fn_name:
                fn_name = fn_name.rsplit("::", 1)[-1]
            return fn_name, receiver_type
        fn_name = _first_ident(
            name_node,
            raw_bytes,
            ("field_identifier", "property_identifier", "simple_identifier", "identifier"),
        )
        return fn_name, receiver_type

    for child in node.children:
        if child.type == "function_declarator":
            inner = child.child_by_field_name("declarator") or child
            fn_name = _first_ident(inner, raw_bytes, ("field_identifier", "identifier"))
            if fn_name:
                return fn_name, receiver_type
        if child.type in {"simple_identifier", "field_identifier", "property_identifier", "identifier"}:
            return _node_text(child, raw_bytes).strip(), receiver_type
    return None, receiver_type


def _extract_callee_name(call_node: Any, raw_bytes: bytes, caller_name: str) -> str | None:
    """Extract qualified or bare callee name (e.g. `obj.method`, `Ns.fn`, `helper`) from AST node."""
    target = (
        call_node.child_by_field_name("function")
        or call_node.child_by_field_name("name")
        or call_node.child_by_field_name("macro")
    )
    if target is None:
        for child in call_node.children:
            if child.type not in {"arguments", "argument_list", "call_suffix", "value_arguments"}:
                target = child
                break
    if target is None:
        return None

    txt = _node_text(target, raw_bytes).strip()
    if not txt:
        return None
    # Strip trailing generic/template args or call arguments before extracting identifier chain
    txt = txt.split("<", 1)[0].split("(", 1)[0].strip()
    parts = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", txt)
    if not parts:
        return None
    tail = parts[-1]
    if tail in _IGNORED_CALLS or len(tail) < 2:
        return None
    if len(parts) == 1:
        if tail == caller_name:
            return None
        return tail
    qual = parts[-2]
    return f"{qual}.{tail}"


def _collect_calls_in_subtree(root: Any, raw_bytes: bytes, caller_name: str, lang: str) -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()
    stack = [root]
    while stack:
        cur = stack.pop(0)
        if cur.type in _COMMENT_AND_STRING_TYPES:
            continue
        # Do not descend into nested function declarations inside the outer body (they get their own scope)
        if cur is not root and cur.type in _FUNC_NODE_TYPES:
            continue
        if cur.type in _CALL_NODE_TYPES:
            callee = _extract_callee_name(cur, raw_bytes, caller_name)
            if callee and callee not in seen:
                seen.add(callee)
                calls.append(callee)
        elif lang == "dart" and cur.type == "identifier" and cur.next_sibling is not None:
            if cur.next_sibling.type == "selector" and "(" in _node_text(cur.next_sibling, raw_bytes):
                cand = _node_text(cur, raw_bytes).strip()
                if cand and cand not in _IGNORED_CALLS and cand != caller_name and cand not in seen:
                    seen.add(cand)
                    calls.append(cand)
        stack.extend(cur.children)
    return calls


def _leading_doc_comment(node: Any, raw_bytes: bytes) -> str:
    prev = node.prev_sibling
    if prev is not None and "comment" in prev.type:
        txt = _node_text(prev, raw_bytes).strip()
        txt = re.sub(r"^[/\*\s]+|[\*/\s]+$", "", txt)
        return " ".join(txt.split())[:240]
    return ""


def _build_header(node: Any, raw_bytes: bytes) -> str:
    snippet = _node_text(node, raw_bytes)
    brace_pos = snippet.find("{")
    head = snippet[:brace_pos] if brace_pos != -1 else snippet.splitlines()[0]
    return " ".join(head.split())[:160]


def extract_tree_sitter_symbols(
    text: str,
    rel_path: str,
    abs_path: str,
    ext: str,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, float]]] | None:
    """Parse non-Python source file using real Tree-sitter grammar; return None if unsupported."""
    parser = _get_cached_parser(ext)
    if parser is None:
        return None

    lang = _EXT_TO_LANG[ext.lower()]
    raw_bytes = text.encode("utf-8", errors="replace")
    tree = parser.parse(raw_bytes)
    prefix = rel_path.replace("/", ".").rsplit(".", 1)[0]

    symbols: list[dict[str, Any]] = []
    raw_edges: list[tuple[str, str, str, float]] = []
    seen_qual: set[str] = set()

    def add_symbol(
        qual: str,
        name: str,
        kind: str,
        start_line: int,
        end_line: int,
        sig: str,
        doc: str,
    ) -> str:
        uq = qual
        if uq in seen_qual:
            uq = f"{qual}@{start_line}"
        seen_qual.add(uq)
        symbols.append(
            {
                "qualname": uq,
                "name": name,
                "kind": kind,
                "rel_path": rel_path,
                "abs_path": abs_path,
                "start_line": start_line,
                "end_line": end_line,
                "signature": sig,
                "docstring": doc,
            }
        )
        return uq

    def visit(node: Any, scope_stack: list[str], in_class: bool = False) -> None:
        if node.type in _COMMENT_AND_STRING_TYPES:
            return

        # Track C++ namespaces as scope prefixes without classifying top-level functions as methods
        if node.type == "namespace_definition":
            ns_node = node.child_by_field_name("name")
            ns_name = _first_ident(ns_node, raw_bytes, ("namespace_identifier", "identifier")) if ns_node else None
            next_scope = scope_stack + [ns_name] if ns_name else scope_stack
            for child in node.children:
                visit(child, next_scope, in_class)
            return

        # Handle Dart sibling (method_signature/function_signature + function_body)
        if lang == "dart" and node.type in {"class_body", "program"}:
            in_cls_body = in_class or node.type == "class_body"
            children = node.children
            i = 0
            while i < len(children):
                ch = children[i]
                if ch.type in {"method_signature", "function_signature"}:
                    fn_name = _first_ident(ch, raw_bytes, ("identifier",))
                    body_node = children[i + 1] if i + 1 < len(children) and children[i + 1].type == "function_body" else None
                    if fn_name and fn_name not in _IGNORED_CALLS:
                        start_line = ch.start_point[0] + 1
                        end_line = (body_node.end_point[0] + 1) if body_node is not None else (ch.end_point[0] + 1)
                        qual = f"{prefix}.{'.'.join(scope_stack + [fn_name])}"
                        uq = add_symbol(
                            qual,
                            fn_name,
                            "method" if in_cls_body else "function",
                            start_line,
                            end_line,
                            " ".join(_node_text(ch, raw_bytes).split())[:160],
                            _leading_doc_comment(ch, raw_bytes),
                        )
                        if body_node is not None:
                            for callee in _collect_calls_in_subtree(body_node, raw_bytes, fn_name, lang):
                                raw_edges.append((uq, callee, "calls", 1.0))
                        i += 2 if body_node is not None else 1
                        continue
                visit(ch, scope_stack, in_cls_body)
                i += 1
            return

        if node.type in _CLASS_NODE_TYPES:
            cls_name, bases, ok_cls = _extract_class_name_and_bases(node, raw_bytes, lang)
            if ok_cls and cls_name:
                cls_scope = scope_stack + [cls_name]
                cls_qual = f"{prefix}.{'.'.join(cls_scope)}"
                uq = add_symbol(
                    cls_qual,
                    cls_name,
                    "class",
                    node.start_point[0] + 1,
                    node.end_point[0] + 1,
                    _build_header(node, raw_bytes),
                    _leading_doc_comment(node, raw_bytes),
                )
                for b in bases:
                    raw_edges.append((uq, b, "inherits", 0.8))
                for child in node.children:
                    visit(child, cls_scope, True)
                return

        if node.type in _FUNC_NODE_TYPES:
            fn_name, recv_type = _extract_func_name_and_receiver(node, raw_bytes, lang)
            if fn_name and fn_name not in _IGNORED_CALLS:
                eff_scope = (scope_stack + [recv_type]) if (recv_type and recv_type not in scope_stack) else list(scope_stack)
                fn_qual = f"{prefix}.{'.'.join(eff_scope + [fn_name])}"
                fn_kind = "method" if (in_class or bool(recv_type)) else "function"
                uq = add_symbol(
                    fn_qual,
                    fn_name,
                    fn_kind,
                    node.start_point[0] + 1,
                    node.end_point[0] + 1,
                    _build_header(node, raw_bytes),
                    _leading_doc_comment(node, raw_bytes),
                )
                for callee in _collect_calls_in_subtree(node, raw_bytes, fn_name, lang):
                    raw_edges.append((uq, callee, "calls", 1.0))
                return

        # Handle JS/TS arrow function assigned to variable (`const foo = (...) => ...`)
        if node.type == "variable_declarator":
            fn_node = node.child_by_field_name("value")
            name_node = node.child_by_field_name("name")
            if fn_node is not None and fn_node.type == "arrow_function" and name_node is not None:
                fn_name = _first_ident(name_node, raw_bytes, ("identifier",))
                if fn_name and fn_name not in _IGNORED_CALLS:
                    fn_qual = f"{prefix}.{'.'.join(scope_stack + [fn_name])}"
                    uq = add_symbol(
                        fn_qual,
                        fn_name,
                        "method" if in_class else "function",
                        node.start_point[0] + 1,
                        node.end_point[0] + 1,
                        _build_header(node, raw_bytes),
                        _leading_doc_comment(node, raw_bytes),
                    )
                    for callee in _collect_calls_in_subtree(fn_node, raw_bytes, fn_name, lang):
                        raw_edges.append((uq, callee, "calls", 1.0))
                    return

        for child in node.children:
            visit(child, scope_stack, in_class)

    visit(tree.root_node, [], False)
    return symbols, raw_edges
