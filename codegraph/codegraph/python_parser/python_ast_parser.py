import ast
import os
from ..utils.logger import logger

class PythonASTParser:
    """Parses Python code using the AST module and extracts symbols."""

    def __init__(self, code_storage):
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
            "globals": []
        }

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_info = self._parse_class(node, filepath)
                symbols["classes"].append(class_info)
            elif isinstance(node, ast.FunctionDef):
                func_info = self._parse_function(node, filepath)
                symbols["functions"].append(func_info)
            elif isinstance(node, ast.Assign):
                globals_info = self._parse_global_vars(node)
                symbols["globals"].extend(globals_info)

        logger.debug(f"Parsed {filepath}: {symbols}")
        return symbols

    def _parse_class(self, node, filepath):
        inheritance = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                inheritance.append(base.id)

        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        methods = []
        fields = []

        for cnode in node.body:
            if isinstance(cnode, ast.FunctionDef):
                methods.append(self._parse_method(cnode, filepath))
            elif isinstance(cnode, ast.Assign):
                fields.extend(self._parse_fields(cnode))

        return {
            "name": node.name,
            "methods": methods,
            "fields": fields,
            "inheritance": inheritance,
            "code_ref": code_ref
        }

    def _parse_method(self, node, filepath):
        signature = f"{node.name}({', '.join(arg.arg for arg in node.args.args)})"
        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        return {"name": node.name, "signature": signature, "code_ref": code_ref}

    def _parse_function(self, node, filepath):
        signature = f"{node.name}({', '.join(arg.arg for arg in node.args.args)})"
        code_ref = self.code_storage.store_code_snippet(filepath, node.lineno, node.end_lineno)
        return {"name": node.name, "signature": signature, "code_ref": code_ref}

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
