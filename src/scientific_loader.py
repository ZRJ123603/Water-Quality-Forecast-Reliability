"""Load preserved scientific definitions without executing historical top-level jobs."""
from __future__ import annotations
import ast, os, pathlib, sys, types
ROOT=pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runs/.matplotlib'))
sys.dont_write_bytecode=True
_CACHE={}
_PURE={'list','tuple','set','dict','len','range','enumerate','zip','sorted','int','float','str','bool','min','max','sum','np.array','np.asarray','np.arange','np.timedelta64','torch.device'}
def load(filename):
    if filename in _CACHE:return _CACHE[filename]
    path=ROOT/'src/scientific'/filename
    tree=ast.parse(path.read_text('utf-8-sig'),filename=str(path))
    name='ems_scientific_'+filename.replace('.','_')
    module=types.ModuleType(name);module.__file__=str(path);sys.modules[name]=module
    namespace=module.__dict__
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if isinstance(node,ast.ImportFrom) and node.module=='ems_paths':continue
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            value=node.value
            if value is None:continue
            calls=[n for n in ast.walk(value) if isinstance(n,ast.Call)]
            if any(ast.unparse(n.func) not in _PURE for n in calls):continue
            if any(isinstance(n,ast.Name) and n.id.startswith('_ems_') for n in ast.walk(value)):continue
            try:exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
            except (NameError,KeyError,TypeError,AttributeError):pass
        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    _CACHE[filename]=module
    return module
