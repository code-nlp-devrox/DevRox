import ast
import os

class ASTParser(ast.NodeVisitor):
    """
    Gathers imports, classes, top-level functions, and methods (functions inside classes).
    Also captures docstrings and optional code snippets.

    We'll store:
      - imports
      - classes: { name, inheritance, methods, notes, code }
      - methods: inside classes
      - functions: top-level
      - globals
      - calls (optional, partial example)
    """

    def __init__(self, file_path, source_code):
        super().__init__()
        self.file_path = file_path
        self.source_code = source_code.splitlines(keepends=True)
        self.module_name = None

        # We'll store top-level data here
        self.imports = []
        self.classes = []
        self.functions = []    # top-level functions
        self.globals = []
        self.notes = []

        # We'll store a partial call graph in calls_map for demonstration
        # e.g. calls_map[ "func_or_method_name" ] = [ list_of_called_func_or_method_names ]
        self.calls_map = {}

    def get_code_snippet(self, node):
        """
        Attempt to fetch code snippet by line numbers (Python 3.8+).
        """
        start_line = getattr(node, 'lineno', None)
        end_line = getattr(node, 'end_lineno', None)
        if start_line is None or end_line is None:
            return ""
        snippet_lines = self.source_code[start_line - 1:end_line]
        return "".join(snippet_lines)

    # ---------- Visitors ----------

    def visit_Import(self, node):
        # import x, y as z
        for alias in node.names:
            name = alias.name
            asname = alias.asname
            self.imports.append({
                "name": name,          # e.g. "x"
                "type": "direct",
                "symbol": None,
                "is_from": False,
                "alias": asname
            })

    def visit_ImportFrom(self, node):
        # from x import y, z as something
        if node.module is None:
            module_name = ""
        else:
            module_name = node.module

        # If node.level > 0 => relative import
        if node.level and node.level > 0:
            dots = "." * node.level
            module_name = dots + module_name

        for alias in node.names:
            name = alias.name
            asname = alias.asname
            self.imports.append({
                "name": module_name,
                "type": "from",
                "symbol": name,
                "is_from": True,
                "alias": asname
            })

    def visit_FunctionDef(self, node):
        code_snippet = self.get_code_snippet(node)
        docstring = ast.get_docstring(node) or None

        called_names = []
        for subnode in ast.walk(node):
            # Old logic:
            #   if subnode.func:  # or subnode.func.id
            #       called_names.append(subnode.func.id)

            # New logic:
            if isinstance(subnode, ast.Call):
                # check if subnode.func is a simple ast.Name
                if isinstance(subnode.func, ast.Name):
                    called_names.append(subnode.func.id)  # e.g. 'some_function'
                elif isinstance(subnode.func, ast.Attribute):
                    # maybe subnode.func.value => "object", subnode.func.attr => "method"
                    # you can parse further or skip
                    pass

        name = node.name

        if hasattr(node, "parent") and isinstance(node.parent, ast.ClassDef):
            # => method
            parent_class = node.parent.name  # e.g. "MyClass"
            self._add_method(parent_class, name, code_snippet, docstring, called_names)
        else:
            # => top-level function
            func_data = {
                "name": name,
                "code": code_snippet,
                "notes": [] if not docstring else [{"text": docstring, "kind": "docstring"}],
                "calls": called_names,
                "uses": [],
                "signature": f"{name}(...)"
            }
            self.functions.append(func_data)
            if called_names:
                # store calls info
                self.calls_map[name] = called_names

        self.generic_visit(node)

    def _add_method(self, class_name, method_name, code_snippet, docstring, called_names):
        """
        Adds a method to the relevant class in self.classes.
        If that class doesn't exist yet, we create a new entry.
        """
        # find or create the relevant class in self.classes
        for cls in self.classes:
            if cls["name"] == class_name:
                # add method to that class
                if "methods" not in cls:
                    cls["methods"] = []
                method_info = {
                    "name": method_name,
                    "code": code_snippet,
                    "notes": [] if not docstring else [{"text": docstring, "kind": "docstring"}],
                    "calls": called_names,
                    "uses": [],
                    "signature": f"{method_name}(...)"
                }
                cls["methods"].append(method_info)
                return
        # if class not found yet, create one on the fly
        # (or you can skip it if you want an error)
        new_cls = {
            "name": class_name,
            "inheritance": [],
            "methods": [{
                "name": method_name,
                "code": code_snippet,
                "notes": [] if not docstring else [{"text": docstring, "kind": "docstring"}],
                "calls": called_names,
                "uses": [],
                "signature": f"{method_name}(...)"
            }],
            "notes": [],
            "code": "",
        }
        self.classes.append(new_cls)

    def visit_ClassDef(self, node):
        # class Foo(Parent):
        code_snippet = self.get_code_snippet(node)
        docstring = ast.get_docstring(node) or None

        base_list = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                base_list.append(base.id)
            elif isinstance(base, ast.Attribute):
                parts = []
                cur = base
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                base_list.append(".".join(reversed(parts)))

        class_data = {
            "name": node.name,
            "inheritance": base_list,
            "methods": [],
            "notes": [] if not docstring else [{"text": docstring, "kind": "docstring"}],
            "code": code_snippet
        }
        self.classes.append(class_data)
        self.generic_visit(node)

    def visit_Assign(self, node):
        # x = 42 => treat as global if top-level
        if hasattr(node, "parent") and isinstance(node.parent, ast.Module):
            code_snippet = self.get_code_snippet(node)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    var_name = target.id
                    self.globals.append({
                        "name": var_name,
                        "code": code_snippet
                    })
        self.generic_visit(node)

    def get_symbols(self):
        """
        Return the final dictionary, plus calls_map if you want to store calls or uses
        for the deep pass or in shallow pass.
        """
        return {
            "module": self.module_name,
            "imports": self.imports,
            "classes": self.classes,
            "functions": self.functions,
            "globals": self.globals,
            "notes": self.notes,
            "calls_map": self.calls_map   # optional
        }


def parse_file_ast(file_path):
    """
    Parse with Python's built-in `ast`, storing top-level functions vs. methods, etc.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, file_path)

    # attach .parent to each node for top-level detection
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node

    parser = ASTParser(file_path, source)
    base_file = os.path.basename(file_path)
    parser.module_name = os.path.splitext(base_file)[0]

    parser.visit(tree)
    return parser.get_symbols()
