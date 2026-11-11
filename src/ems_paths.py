"""Explicit legacy-source routes. No original computer/drive fallback."""
import os,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
def _mapping():return json.loads((ROOT/'configs/paper_protocol/legacy_routes.json').read_text('utf-8'))
class LogicalPath(os.PathLike):
    def __init__(self,value=''):self.value=str(value).replace('\\','/').strip('/')
    def __truediv__(self,other):return LogicalPath((self.value+'/' if self.value else '')+str(other))
    @property
    def actual(self):
        key=pathlib.PurePosixPath(self.value).as_posix()
        mapped=_mapping().get(key)
        if mapped:return ROOT/mapped
        external=os.environ.get('EMS_FULL_PROJECT_ROOT')
        return (pathlib.Path(external).expanduser().resolve() if external else ROOT/'external_assets_required')/self.value
    def __fspath__(self):return str(self.actual)
    def __str__(self):return str(self.actual)
    def __getattr__(self,name):return getattr(self.actual,name)
    @property
    def parent(self):return LogicalPath(pathlib.PurePosixPath(self.value).parent)
def work_root():return LogicalPath()
def code_root():return LogicalPath()
