from dotenv import load_dotenv
load_dotenv()
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from storage.db import get_connection

with get_connection() as conn:
    conn.execute("SELECT 1")
print("走 .env 的连接成功（连接池路径，批次十四统一 with 用法）")
