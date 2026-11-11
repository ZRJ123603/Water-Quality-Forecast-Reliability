import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from core_reproduction import run
if __name__=='__main__':run(['--dataset','usgs']+sys.argv[1:])
