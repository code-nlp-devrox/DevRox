import ast
import os
from ..utils.code_storage import CodeStorage

class PythonASTParser:
    """
    Parses Python code using AST and extracts:
    - Modules, Classes, Functions, Fields, Globals
    - Docstrings for each entity as notes
    - Potential inline comments (if integrated with a comment extraction technique)
    - Call relationships (who calls whom) within functions
    """

    def __init__(self, code_storage: CodeStorage):
        self.code_storage = code_storage

    def parse_file(self, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            source = f.read()

        tree = ast.parse(source)
        module_name = os.path.splitext(os.path.basename(filepath))[0]

        symbols = {
            "module": module_name,
            "classes": [],
            "functions": [],
            "globals": [],
            "notes": []  # For module-level docstrings/comments
        }

        # Extract module-level docstring
        mod_docstring = ast.get_docstring(tree, clean=True)
        if mod_docstring:
            symbols["notes"].append({
                "kind": "DOCSTRING",
                "text": mod_docstring
            })

        # (Optional) Extract inline comments at the module level using another tool
        # comments = extract_comments(filepath) # Pseudocode
        # for c in comments.get('module', []):
        #     symbols["notes"].append({"kind": "COMMENT", "text": c.text})

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_info = self._parse_class(node, filepath)
                symbols["classes"].append(class_info)
            elif isinstance(node, ast.FunctionDef):
                func_info = self._parse_function(node, filepath)
                symbols["functions"].append(func_info)
            elif isinstance(node, ast.Assign):
                globals_list = self._parse_global_vars(node)
                symbols["globals"].extend(globals_list)

        return symbols

    def _parse_class(self, node, filepath):
        class_docstring = ast.get_docstring(node, clean=True)
        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        methods = []
        fields = []
        notes = []

        if class_docstring:
            notes.append({"kind": "DOCSTRING", "text": class_docstring})

        for cnode in node.body:
            if isinstance(cnode, ast.FunctionDef):
                methods.append(self._parse_method(cnode, filepath))
            elif isinstance(cnode, ast.Assign):
                fields.extend(self._parse_fields(cnode))
            # Optional: Extract inline comments related to this class
            # class_comments = extract_comments_in_node(cnode) # Pseudocode
            # for cc in class_comments:
            #     notes.append({"kind": "COMMENT", "text": cc.text})

        return {
            "name": node.name,
            "methods": methods,
            "fields": fields,
            "inheritance": [base.id for base in node.bases if isinstance(base, ast.Name)],
            "code_ref": code_ref,
            "notes": notes
        }

    def _parse_method(self, node, filepath):
        method_docstring = ast.get_docstring(node, clean=True)
        signature = f"{node.name}({', '.join(arg.arg for arg in node.args.args)})"
        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        notes = []
        if method_docstring:
            notes.append({"kind": "DOCSTRING", "text": method_docstring})

        calls = self._parse_function_calls(node)

        return {
            "name": node.name,
            "signature": signature,
            "code_ref": code_ref,
            "notes": notes,
            "calls": calls
        }

    def _parse_function(self, node, filepath):
        func_docstring = ast.get_docstring(node, clean=True)
        signature = f"{node.name}({', '.join(arg.arg for arg in node.args.args)})"
        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        notes = []
        if func_docstring:
            notes.append({"kind": "DOCSTRING", "text": func_docstring})

        calls = self._parse_function_calls(node)

        return {
            "name": node.name,
            "signature": signature,
            "code_ref": code_ref,
            "notes": notes,
            "calls": calls
        }

    def _parse_fields(self, assign_node):
        fields = []
        for t in assign_node.targets:
            if isinstance(t, ast.Name):
                fields.append(t.id)
        return fields

    def _parse_global_vars(self, assign_node):
        globals_list = []
        for t in assign_node.targets:
            if isinstance(t, ast.Name):
                globals_list.append({"name": t.id})
        return globals_list

    def _parse_function_calls(self, func_node):
        """
        Traverse the function body to find function calls.
        Returns a list of function names called by this function/method.
        """
        called_functions = []
        for inner_node in ast.walk(func_node):
            if isinstance(inner_node, ast.Call) and isinstance(inner_node.func, ast.Name):
                called_functions.append(inner_node.func.id)
        return called_functions
